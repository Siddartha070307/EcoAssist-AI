import json
import os
import re
from dataclasses import dataclass
from typing import Any, Literal
from urllib.parse import urlparse

import httpx
from pydantic import BaseModel, ValidationError

from prompt_schema import (
    CLASSIFY_REWRITE_PROMPT,
    DEFAULT_SUGGESTED_QUESTIONS,
    DETECT_TRANSLATE_PROMPT,
    SDG_NAMES_BY_LANG,
    SYSTEM_PROMPT,
    TRANSLATE_RESPONSE_PROMPT,
    TRANSLATE_TURN_PROMPT,
    ChatResponse,
    ConcernType,
    HistoryTurn,
    KnowledgeEntry,
    LanguageType,
    LLMChatOutput,
    LLMClassifyOutput,
    LLMDetectTranslateOutput,
    LLMTranslatedResponse,
    LLMTranslatedTurn,
    PrimarySDGItem,
    SourceItem,
    build_chat_prompt,
)
from retrieval import (
    build_primary_sdg,
    calculate_sdg_breakdown,
    detect_question_topics,
    get_sdg_info,
    is_sustainability_question,
    retriever,
)


class LLMError(Exception):
    """Raised when both primary (with retry) and fallback LLM calls fail."""


@dataclass(frozen=True)
class ProviderConfig:
    api_url: str
    api_key: str
    model: str


def _is_mock_mode() -> bool:
    return os.getenv("MOCK_MODE", "false").strip().lower() in {"1", "true", "yes"}


def _get_timeout() -> float:
    raw = os.getenv("LLM_TIMEOUT_SECONDS", "15").strip()
    try:
        timeout = float(raw)
        return timeout if timeout > 0 else 15.0
    except ValueError:
        return 15.0


def _load_provider(prefix: str) -> ProviderConfig:
    return ProviderConfig(
        api_url=os.getenv(f"{prefix}_API_URL", "").strip(),
        api_key=os.getenv(f"{prefix}_API_KEY", "").strip(),
        model=os.getenv(f"{prefix}_MODEL", "").strip(),
    )


def _strip_code_fences(raw_text: str) -> str:
    text = raw_text.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if len(lines) >= 3 and lines[-1].strip().startswith("```"):
            return "\n".join(lines[1:-1]).strip()
    return text


async def _call_provider(
    provider: ProviderConfig,
    user_content: str,
    timeout: float,
    valid_ids: set[str] | None,
    system_prompt: str = SYSTEM_PROMPT,
    response_model: type[BaseModel] = LLMChatOutput,
) -> Any:
    if not provider.api_url or not provider.api_key or not provider.model:
        raise LLMError("Provider URL, API key, or model is not configured")

    parsed_url = urlparse(provider.api_url)
    if parsed_url.scheme not in {"http", "https"} or not parsed_url.netloc:
        raise LLMError("Malformed provider API URL")

    headers = {
        "Authorization": f"Bearer {provider.api_key}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": provider.model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ],
        "response_format": {"type": "json_object"},
        "temperature": 0.2,
    }

    try:
        async with httpx.AsyncClient(timeout=timeout) as client:
            response = await client.post(provider.api_url, headers=headers, json=payload)
            response.raise_for_status()
            body = response.json()
    except httpx.TimeoutException as exc:
        raise LLMError(f"Timed out after {timeout}s") from exc
    except httpx.HTTPStatusError as exc:
        raise LLMError(f"HTTP {exc.response.status_code}") from exc
    except (httpx.RequestError, httpx.InvalidURL, ValueError) as exc:
        raise LLMError(f"Request failed: {exc}") from exc

    try:
        if not isinstance(body, dict):
            raise LLMError("Empty or invalid LLM response body")
        content = body["choices"][0]["message"]["content"]
        if not isinstance(content, str) or not content.strip():
            raise LLMError("Empty LLM response")
        parsed = json.loads(_strip_code_fences(content))
        validated = response_model.model_validate(parsed)
    except LLMError:
        raise
    except (KeyError, IndexError, TypeError, AttributeError, json.JSONDecodeError, ValidationError) as exc:
        raise LLMError(f"Invalid LLM JSON output: {exc}") from exc

    if valid_ids is not None and isinstance(validated, LLMChatOutput):
        unknown_ids = [eid for eid in validated.used_ids if eid not in valid_ids]
        if unknown_ids:
            raise LLMError(f"Unknown entry IDs returned: {unknown_ids}")

    return validated


async def _run_with_fallback(
    user_content: str,
    valid_ids: set[str] | None,
    system_prompt: str = SYSTEM_PROMPT,
    response_model: type[BaseModel] = LLMChatOutput,
) -> tuple[Any, Literal["primary", "fallback"]]:
    timeout = _get_timeout()
    primary = _load_provider("PRIMARY")
    fallback = _load_provider("FALLBACK")

    primary_error: LLMError | None = None
    for _ in range(2):  # Initial attempt + 1 retry
        try:
            if system_prompt == SYSTEM_PROMPT and response_model is LLMChatOutput:
                result = await _call_provider(primary, user_content, timeout, valid_ids)
            else:
                result = await _call_provider(
                    primary,
                    user_content,
                    timeout,
                    valid_ids,
                    system_prompt=system_prompt,
                    response_model=response_model,
                )
            if valid_ids is not None and isinstance(result, LLMChatOutput):
                unknown_ids = [eid for eid in result.used_ids if eid not in valid_ids]
                if unknown_ids:
                    raise LLMError(f"Unknown entry IDs returned: {unknown_ids}")
            return result, "primary"
        except LLMError as exc:
            primary_error = exc

    try:
        if system_prompt == SYSTEM_PROMPT and response_model is LLMChatOutput:
            result = await _call_provider(fallback, user_content, timeout, valid_ids)
        else:
            result = await _call_provider(
                fallback,
                user_content,
                timeout,
                valid_ids,
                system_prompt=system_prompt,
                response_model=response_model,
            )
        if valid_ids is not None and isinstance(result, LLMChatOutput):
            unknown_ids = [eid for eid in result.used_ids if eid not in valid_ids]
            if unknown_ids:
                raise LLMError(f"Unknown entry IDs returned: {unknown_ids}")
        return result, "fallback"
    except LLMError as fallback_error:
        raise LLMError(
            f"Primary provider failed after 1 retry ({primary_error}); "
            f"fallback provider failed ({fallback_error})"
        ) from fallback_error


def _recommendations_from_entries(entries: list[KnowledgeEntry]) -> list[str]:
    """Extract up to 3 concise recommendations strictly from the used entries."""
    items: list[str] = []
    for entry in entries:
        sentences = [s.strip().rstrip(".") for s in entry.text.split(".") if s.strip()]
        for sentence in sentences:
            if sentence and sentence not in items:
                items.append(f"{sentence}.")
            if len(items) == 3:
                return items
    if len(items) < 3:
        for entry in entries:
            clauses = [
                c.strip().rstrip(".")
                for c in re.split(r";\s*|,\s+(?:and\s+)?|\band\s+", entry.text)
                if len(c.strip()) > 12
            ]
            if len(clauses) > 1:
                items = [f"{c[:1].upper()}{c[1:]}." for c in clauses[:3]]
                break
    return items[:3]


def _build_mock_response(
    concern: ConcernType,
    entries: list[KnowledgeEntry],
    is_wasteful: bool = False,
    scores_by_id: dict[str, float] | None = None,
) -> ChatResponse:
    used = entries[:1]
    top = used[0]
    recs = _recommendations_from_entries(used)
    if is_wasteful:
        fix = recs[0] if recs else top.text
        answer = (
            f"Wasting {top.topic} strains shared resources and increases environmental impact.\n"
            f"- Everyday wasteful habits: leaving things running or unused unnecessarily -> Fix: {fix}"
        )
    else:
        answer = (
            f"Based on {top.title}, here is simple guidance for your {concern} question. "
            f"{top.text}"
        )
    breakdown = calculate_sdg_breakdown(used, scores_by_id)
    primary_sdg = build_primary_sdg(
        breakdown,
        used,
        entries[0] if entries else None,
        language="en",
    )
    return ChatResponse(
        type="answer",
        answer=answer,
        recommendations=recs,
        sdgs=sorted({sdg for entry in used for sdg in entry.sdgs}),
        sdg_breakdown=breakdown,
        primary_sdg=primary_sdg,
        sources=[SourceItem(id=entry.id, title=entry.title, url=entry.url) for entry in used],
        suggested_questions=DEFAULT_SUGGESTED_QUESTIONS,
        source="mock",
    )


MOCK_WORD_MAP = {
    "ela": "how",
    "cheyali": "do",
    "cheyyali": "do",
    "neellu": "water",
    "ni": "",
    "vidyut": "electricity",
    "vyartha": "waste",
    "kaise": "how",
    "bachaye": "save",
    "bachayen": "save",
    "bachaen": "save",
    "paani": "water",
    "pani": "water",
    "bijli": "electricity",
    "kachra": "waste",
    "kam": "reduce",
    "kare": "do",
    "karen": "do",
    "karna": "do",
    "hai": "",
    "ko": "",
    "ka": "",
    "ki": "",
    "ise": "it",
    "isko": "it",
    "usko": "that",
    "use": "it",
    "namaste": "hello",
    "namaskaram": "hello",
    "dhanyavaad": "thanks",
    "dhanyawad": "thanks",
}

MOCK_PHRASE_TRANSLATIONS: list[tuple[str, LanguageType, str]] = [
    ("నీటిని", "te", "How can I save water at home?"),
    ("నీరు", "te", "How can I save water at home?"),
    ("విద్యుత్", "te", "How can I save electricity and lower my electricity bill?"),
    ("రీసైక్లింగ్", "te", "How should I prepare items for recycling?"),
    ("చెత్త", "te", "How can I cut down household waste?"),
    ("దాన్ని ఎలా ఆదా చేయాలి", "te", "How can I save it?"),
    ("ఎలా ఆదా చేయాలి", "te", "How can I save?"),
    ("నమస్కారం", "te", "hello"),
    ("पानी", "hi", "How can I save water at home?"),
    ("बिजली", "hi", "How can I save electricity and lower my electricity bill?"),
    ("रीसाइक्लिंग", "hi", "How should I prepare items for recycling?"),
    ("कचरा", "hi", "How can I cut down household waste?"),
    ("इसे कैसे बचाएं", "hi", "How can I save it?"),
    ("कैसे बचाएं", "hi", "How can I save?"),
    ("नमस्ते", "hi", "hello"),
]

TOPIC_SUGGESTION_TEMPLATES: dict[ConcernType, str] = {
    "water": "How can I save water?",
    "electricity": "How can I save electricity?",
    "waste": "How can I reduce waste?",
    "recycling": "How should I prepare items for recycling?",
    "climate": "How can I lower my climate footprint?",
    "general": "How can I live sustainably at home?",
}

_FOLLOWUP_PRONOUN_RE = re.compile(r"\b(?:it|that|this|those|these|them|one)\b", re.IGNORECASE)
_INCOMPLETE_ACTION_RE = re.compile(
    r"\b(?:save|conserve|reduce|cut|lower|waste|recycl|compost|fix|repair|poison|contaminate|more|details|else)\b",
    re.IGNORECASE,
)
_GREETING_ONLY_RE = re.compile(
    r"^(?:hi|hello|hey|good morning|good afternoon|good evening|thanks|thank you|ty|bye|goodbye)$"
)


def _extract_turn_topics(turn: HistoryTurn) -> list[ConcernType]:
    topics: list[ConcernType] = []
    source_ids = {src.id for src in turn.response.sources}
    for entry in retriever.entries:
        if entry.id in source_ids and entry.topic not in topics:
            topics.append(entry.topic)
    q_topics = detect_question_topics(turn.question)
    for topic in q_topics:
        if topic not in topics:
            topics.append(topic)
    if not topics and turn.concern != "general":
        topics.append(turn.concern)
    return topics


def _looks_like_followup(question_raw: str, english_raw: str) -> bool:
    if _FOLLOWUP_PRONOUN_RE.search(english_raw):
        return True
    lowered = english_raw.lower()
    if _INCOMPLETE_ACTION_RE.search(lowered):
        return True
    if question_raw.strip() != english_raw.strip() and "how" in lowered:
        return True
    return False


def _is_ambiguous_reference(english_raw: str) -> bool:
    lowered = english_raw.lower()
    if any(w in lowered for w in ("both", "each of them", "all of them")):
        return False
    return bool(_FOLLOWUP_PRONOUN_RE.search(lowered)) or not detect_question_topics(
        english_raw, "general"
    )


def _rewrite_with_topic(
    english_raw: str,
    topic: ConcernType,
    last_turn: HistoryTurn | None = None,
) -> str:
    lowered = english_raw.lower().strip().rstrip("?.!")
    tokens = set(re.findall(r"[a-z0-9]+", lowered))

    if "poison" in tokens:
        return f"How can I poison {topic}?"
    if "contaminate" in tokens:
        return f"How can I contaminate {topic}?"
    if "waste" in tokens:
        return f"How can I waste {topic}?"
    if "save" in tokens or "conserve" in tokens:
        return f"How can I save {topic}?"
    if "reduce" in tokens or "cut" in tokens or "lower" in tokens:
        return f"How can I reduce {topic}?"
    if "fix" in tokens or "repair" in tokens:
        return f"How can I fix {topic} issues?"
    if "why" in tokens:
        return f"Why is saving {topic} important?"
    if last_turn is not None and last_turn.question.isascii():
        clean_prev = last_turn.question.strip().rstrip("?.!")
        stripped_prev = re.sub(
            r"^(?:how\s+(?:can|do|should)\s+(?:i|we)\s+|what\s+is\s+|why\s+)",
            "",
            clean_prev,
            flags=re.IGNORECASE,
        )
        if stripped_prev and stripped_prev != clean_prev:
            return f"How do I {stripped_prev[0].lower()}{stripped_prev[1:]}?"
    if _FOLLOWUP_PRONOUN_RE.search(lowered):
        replaced = _FOLLOWUP_PRONOUN_RE.sub(topic, english_raw.strip())
        if not replaced.endswith("?"):
            replaced = f"{replaced.rstrip('.!')}?"
        return replaced[:1].upper() + replaced[1:]
    return f"{english_raw.strip().rstrip('?.!')} about {topic}?"


def _mock_detect_and_translate(
    question: str,
    selected_language: LanguageType,
) -> tuple[LanguageType, str]:
    if re.search(r"[\u0c00-\u0c7f]", question):
        for marker, lang, eng in MOCK_PHRASE_TRANSLATIONS:
            if lang == "te" and marker in question:
                return "te", eng
        return "te", question

    if re.search(r"[\u0900-\u097f]", question):
        for marker, lang, eng in MOCK_PHRASE_TRANSLATIONS:
            if lang == "hi" and marker in question:
                return "hi", eng
        return "hi", question

    tokens = re.findall(r"[a-zA-Z0-9]+", question.lower())
    te_cues = {"ela", "cheyali", "cheyyali", "neellu", "ni", "vidyut", "namaskaram"}
    hi_cues = {"kaise", "bachaye", "bachayen", "bachaen", "paani", "pani", "bijli", "kachra", "ise", "isko", "usko", "namaste", "dhanyavaad"}

    if any(t in te_cues for t in tokens):
        translated = " ".join(MOCK_WORD_MAP.get(t, t) for t in tokens if MOCK_WORD_MAP.get(t, t)).strip()
        return "te", translated or question
    if any(t in hi_cues for t in tokens):
        translated = " ".join(MOCK_WORD_MAP.get(t, t) for t in tokens if MOCK_WORD_MAP.get(t, t)).strip()
        return "hi", translated or question

    if not tokens or all(
        (not re.search(r"[aeiouy]", t) and len(t) >= 4)
        or bool(re.search(r"[bcdfghjklmnpqrstvwxz]{6,}", t))
        for t in tokens
    ):
        return selected_language, question

    return "en", question


def _mock_detect_translate_and_rewrite(
    question: str,
    selected_language: LanguageType,
    history_turns: list[HistoryTurn],
) -> tuple[LanguageType, str, str, bool, str, list[str]]:
    reply_lang, english_raw = _mock_detect_and_translate(question, selected_language)
    cleaned_norm = re.sub(r"[^a-z\s]", "", english_raw.lower()).strip()
    if _GREETING_ONLY_RE.match(cleaned_norm):
        return reply_lang, english_raw, english_raw, False, "", []

    explicit_topics = detect_question_topics(english_raw, "general")
    if explicit_topics:
        if reply_lang != "en" and any(w in english_raw.lower() for w in ("how", "save", "reduce")):
            rewritten = _rewrite_with_topic(english_raw, explicit_topics[0])
            return reply_lang, english_raw, rewritten, False, "", []
        return reply_lang, english_raw, english_raw, False, "", []

    if not _looks_like_followup(question, english_raw):
        return reply_lang, english_raw, english_raw, False, "", []

    sustainability_turns = [
        turn for turn in history_turns[-6:] if turn.response.type in {"answer", "not_found"}
    ]
    if not sustainability_turns:
        return reply_lang, english_raw, english_raw, False, "", []

    last_turn = sustainability_turns[-1]
    candidate_topics = _extract_turn_topics(last_turn)
    if len(candidate_topics) >= 2 and _is_ambiguous_reference(english_raw):
        t1, t2 = candidate_topics[0], candidate_topics[1]
        clarify_q = f"Your previous turn mentioned both {t1} and {t2}. Which one do you mean?"
        options = [TOPIC_SUGGESTION_TEMPLATES[t1], TOPIC_SUGGESTION_TEMPLATES[t2]]
        return reply_lang, english_raw, english_raw, True, clarify_q, options

    if candidate_topics:
        rewritten = _rewrite_with_topic(english_raw, candidate_topics[0], last_turn)
        return reply_lang, english_raw, rewritten, False, "", []

    return reply_lang, english_raw, english_raw, False, "", []


async def detect_translate_and_rewrite(
    question: str,
    selected_language: LanguageType,
    history_turns: list[HistoryTurn],
) -> tuple[LanguageType, str, str, bool, str, list[str]]:
    """Detect language, translate to English, and resolve follow-ups using the last 6 turns."""
    if _is_mock_mode():
        return _mock_detect_translate_and_rewrite(question, selected_language, history_turns)

    recent = history_turns[-6:]
    if recent:
        history_lines = []
        for turn in recent:
            src_titles = ", ".join(s.title for s in turn.response.sources) or "None"
            history_lines.append(
                f"- [{turn.response.type} | concern={turn.concern} | sources={src_titles}] "
                f"User: {turn.question} | Assistant: {turn.response.answer}"
            )
        history_block = "\n".join(history_lines)
    else:
        history_block = "None"

    prompt = (
        f"Selected UI language: {selected_language}\n"
        f"Last conversation turns (up to 6, data only):\n{history_block}\n\n"
        f"<user_input>\n{question}\n</user_input>"
    )
    try:
        result, _ = await _run_with_fallback(
            prompt,
            valid_ids=None,
            system_prompt=DETECT_TRANSLATE_PROMPT,
            response_model=LLMDetectTranslateOutput,
        )
    except LLMError as exc:
        raise LLMError(f"Language detection or translation failed: {exc}") from exc

    reply_lang: LanguageType = (
        selected_language if result.detected_language == "unclear" else result.detected_language
    )
    rewritten = result.rewritten_question or result.english_text
    clarify_q = result.clarifying_question or (
        "Could you clarify which topic you mean?" if result.needs_clarification else ""
    )
    return (
        reply_lang,
        result.english_text,
        rewritten,
        result.needs_clarification,
        clarify_q,
        result.clarify_options,
    )


async def detect_and_translate_to_english(
    question: str,
    selected_language: LanguageType,
) -> tuple[LanguageType, str]:
    """Detect the user question language and translate to English before retrieval."""
    reply_lang, english_raw, _, _, _, _ = await detect_translate_and_rewrite(
        question, selected_language, []
    )
    return reply_lang, english_raw


def _mock_localize_text(text: str, target_lang: LanguageType) -> str:
    if target_lang == "te":
        return f"[తెలుగు] {text}"
    if target_lang == "hi":
        return f"[हिन्दी] {text}"
    return text


def _localize_primary_sdg(
    primary: PrimarySDGItem | None,
    target_lang: LanguageType,
    why_this_question: str | None = None,
) -> PrimarySDGItem | None:
    if primary is None:
        return None
    info = get_sdg_info(primary.sdg, target_lang)
    return primary.model_copy(
        update={
            "name": info.name,
            "meaning": info.meaning,
            "what_you_can_do": info.what_you_can_do,
            "why_this_question": (
                why_this_question if why_this_question is not None else primary.why_this_question
            ),
        }
    )


async def translate_chat_response(
    response: ChatResponse,
    target_lang: LanguageType,
) -> ChatResponse:
    """Translate response text fields into target_lang while keeping ids, urls, and titles unchanged."""
    localized_breakdown = [
        item.model_copy(
            update={"name": SDG_NAMES_BY_LANG[target_lang].get(item.sdg, f"SDG {item.sdg}")}
        )
        for item in response.sdg_breakdown
    ]

    if target_lang == "en":
        return response.model_copy(
            update={
                "language": "en",
                "sdg_breakdown": localized_breakdown,
                "primary_sdg": _localize_primary_sdg(response.primary_sdg, "en"),
            }
        )

    if _is_mock_mode():
        localized_primary = (
            _localize_primary_sdg(
                response.primary_sdg,
                target_lang,
                _mock_localize_text(response.primary_sdg.why_this_question, target_lang),
            )
            if response.primary_sdg is not None
            else None
        )
        return response.model_copy(
            update={
                "language": target_lang,
                "answer": _mock_localize_text(response.answer, target_lang),
                "recommendations": [
                    _mock_localize_text(rec, target_lang) for rec in response.recommendations
                ],
                "suggested_questions": [
                    _mock_localize_text(sq, target_lang) for sq in response.suggested_questions
                ],
                "sdg_breakdown": [
                    item.model_copy(
                        update={"reason": _mock_localize_text(item.reason, target_lang)}
                    )
                    for item in localized_breakdown
                ],
                "primary_sdg": localized_primary,
            }
        )

    payload = json.dumps(
        {
            "target_language": target_lang,
            "answer": response.answer,
            "recommendations": response.recommendations,
            "suggested_questions": response.suggested_questions,
            "sdg_reasons": [item.reason for item in localized_breakdown],
            "why_this_question": (
                response.primary_sdg.why_this_question if response.primary_sdg else ""
            ),
        },
        ensure_ascii=False,
    )
    try:
        translated, _ = await _run_with_fallback(
            payload,
            valid_ids=None,
            system_prompt=TRANSLATE_RESPONSE_PROMPT,
            response_model=LLMTranslatedResponse,
        )
    except LLMError as exc:
        raise LLMError(f"Failed to translate reply into {target_lang}: {exc}") from exc

    if (
        len(translated.recommendations) != len(response.recommendations)
        or len(translated.suggested_questions) != len(response.suggested_questions)
        or len(translated.sdg_reasons) != len(localized_breakdown)
        or (response.primary_sdg is not None and not translated.why_this_question)
    ):
        raise LLMError(
            f"Translation returned mismatched field counts for {target_lang}; please try again."
        )

    localized_primary = (
        _localize_primary_sdg(response.primary_sdg, target_lang, translated.why_this_question)
        if response.primary_sdg is not None
        else None
    )

    return response.model_copy(
        update={
            "language": target_lang,
            "answer": translated.answer,
            "recommendations": translated.recommendations,
            "suggested_questions": translated.suggested_questions,
            "sdg_breakdown": [
                item.model_copy(update={"reason": reason})
                for item, reason in zip(localized_breakdown, translated.sdg_reasons)
            ],
            "primary_sdg": localized_primary,
        }
    )


def _mock_translate_turn_text(text: str, target_lang: LanguageType) -> str:
    stripped = text
    for prefix in ("[తెలుగు] ", "[हिन्दी] ", "[English] "):
        if stripped.startswith(prefix):
            stripped = stripped[len(prefix) :]
            break
    if target_lang == "te":
        return f"[తెలుగు] {stripped}"
    if target_lang == "hi":
        return f"[हिन्दी] {stripped}"
    if stripped != text:
        return stripped
    return f"[English] {stripped}"


async def translate_history_turn(
    turn: HistoryTurn,
    target_lang: LanguageType,
) -> HistoryTurn:
    """Translate a stored turn's text fields without retrieving or generating a new answer."""
    localized_breakdown = [
        item.model_copy(
            update={"name": SDG_NAMES_BY_LANG[target_lang].get(item.sdg, f"SDG {item.sdg}")}
        )
        for item in turn.response.sdg_breakdown
    ]

    if turn.language == target_lang:
        return turn.model_copy(
            update={
                "response": turn.response.model_copy(
                    update={
                        "language": target_lang,
                        "sdg_breakdown": localized_breakdown,
                        "primary_sdg": _localize_primary_sdg(
                            turn.response.primary_sdg, target_lang
                        ),
                    }
                ),
                "translation_failed": False,
            }
        )

    if _is_mock_mode():
        localized_primary = (
            _localize_primary_sdg(
                turn.response.primary_sdg,
                target_lang,
                _mock_translate_turn_text(
                    turn.response.primary_sdg.why_this_question, target_lang
                ),
            )
            if turn.response.primary_sdg is not None
            else None
        )
        updated_response = turn.response.model_copy(
            update={
                "language": target_lang,
                "answer": _mock_translate_turn_text(turn.response.answer, target_lang),
                "recommendations": [
                    _mock_translate_turn_text(rec, target_lang)
                    for rec in turn.response.recommendations
                ],
                "suggested_questions": [
                    _mock_translate_turn_text(sq, target_lang)
                    for sq in turn.response.suggested_questions
                ],
                "sdg_breakdown": [
                    item.model_copy(
                        update={"reason": _mock_translate_turn_text(item.reason, target_lang)}
                    )
                    for item in localized_breakdown
                ],
                "primary_sdg": localized_primary,
            }
        )
        return turn.model_copy(
            update={
                "question": _mock_translate_turn_text(turn.question, target_lang),
                "language": target_lang,
                "response": updated_response,
                "translation_failed": False,
            }
        )

    payload = json.dumps(
        {
            "target_language": target_lang,
            "question": turn.question,
            "answer": turn.response.answer,
            "recommendations": turn.response.recommendations,
            "suggested_questions": turn.response.suggested_questions,
            "sdg_reasons": [item.reason for item in localized_breakdown],
            "why_this_question": (
                turn.response.primary_sdg.why_this_question
                if turn.response.primary_sdg
                else ""
            ),
        },
        ensure_ascii=False,
    )
    try:
        translated, _ = await _run_with_fallback(
            payload,
            valid_ids=None,
            system_prompt=TRANSLATE_TURN_PROMPT,
            response_model=LLMTranslatedTurn,
        )
    except LLMError as exc:
        raise LLMError(f"Failed to translate turn into {target_lang}: {exc}") from exc

    if (
        len(translated.recommendations) != len(turn.response.recommendations)
        or len(translated.suggested_questions) != len(turn.response.suggested_questions)
        or len(translated.sdg_reasons) != len(localized_breakdown)
        or (turn.response.primary_sdg is not None and not translated.why_this_question)
    ):
        raise LLMError(
            f"Turn translation returned mismatched field counts for {target_lang}."
        )

    localized_primary = (
        _localize_primary_sdg(
            turn.response.primary_sdg,
            target_lang,
            translated.why_this_question,
        )
        if turn.response.primary_sdg is not None
        else None
    )

    updated_response = turn.response.model_copy(
        update={
            "language": target_lang,
            "answer": translated.answer,
            "recommendations": translated.recommendations,
            "suggested_questions": translated.suggested_questions,
            "sdg_breakdown": [
                item.model_copy(update={"reason": reason})
                for item, reason in zip(localized_breakdown, translated.sdg_reasons)
            ],
            "primary_sdg": localized_primary,
        }
    )
    return turn.model_copy(
        update={
            "question": translated.question,
            "language": target_lang,
            "response": updated_response,
            "translation_failed": False,
        }
    )


async def classify_and_rewrite(
    question: str,
    concern: ConcernType,
    previous_question: str | None = None,
) -> tuple[bool, str]:
    """Classify if a question is sustainability-related and rewrite it with keywords/synonyms."""
    if _is_mock_mode():
        is_sust = is_sustainability_question(question, previous_question)
        return is_sust, question if is_sust else ""

    context = f"Previous question: {previous_question}\n" if previous_question else ""
    prompt = (
        f"Selected concern: {concern}\n"
        f"{context}"
        f"<user_question>\n{question}\n</user_question>"
    )
    result, _ = await _run_with_fallback(
        prompt,
        valid_ids=None,
        system_prompt=CLASSIFY_REWRITE_PROMPT,
        response_model=LLMClassifyOutput,
    )
    return result.is_sustainability, result.rewritten_query


async def generate_chat_answer(
    question: str,
    concern: ConcernType,
    entries: list[KnowledgeEntry],
    history_turns: list[HistoryTurn],
    is_wasteful: bool = False,
    scores_by_id: dict[str, float] | None = None,
) -> ChatResponse:
    """Generate a grounded sustainability answer via mock mode or primary/fallback LLM."""
    if _is_mock_mode():
        return _build_mock_response(
            concern,
            entries,
            is_wasteful=is_wasteful,
            scores_by_id=scores_by_id,
        )

    entry_by_id = {entry.id: entry for entry in entries}
    prompt = build_chat_prompt(question, concern, entries, history_turns[-6:])
    if is_wasteful:
        prompt += (
            "\n\nImportant: The user asked how to waste resources. Do NOT explain how to waste and do NOT use a canned opening. "
            "Briefly state why wasting it is harmful, then list common habits that waste it, each paired with its fix, "
            "using ONLY the provided entries. Keep recommendations strictly to actions in the used entries with no new products or outside advice."
        )
    llm_output, provider_source = await _run_with_fallback(prompt, set(entry_by_id.keys()))

    suggestions = llm_output.suggested_questions[:3] or DEFAULT_SUGGESTED_QUESTIONS
    if not llm_output.found:
        return ChatResponse(
            type="not_found",
            answer=llm_output.answer,
            recommendations=[],
            sdgs=[],
            sdg_breakdown=[],
            sources=[],
            suggested_questions=suggestions,
            source=provider_source,
        )

    deduped_ids = list(dict.fromkeys(llm_output.used_ids))
    used_entries = [entry_by_id[eid] for eid in deduped_ids]
    breakdown = calculate_sdg_breakdown(used_entries, scores_by_id)
    primary_sdg = build_primary_sdg(
        breakdown,
        used_entries,
        entries[0] if entries else None,
        language="en",
        why_sdgs=llm_output.why_sdgs,
    )
    return ChatResponse(
        type="answer",
        answer=llm_output.answer,
        recommendations=llm_output.recommendations[:3],
        sdgs=sorted({sdg for entry in used_entries for sdg in entry.sdgs}),
        sdg_breakdown=breakdown,
        primary_sdg=primary_sdg,
        sources=[
            SourceItem(id=entry.id, title=entry.title, url=entry.url)
            for entry in used_entries
        ],
        suggested_questions=suggestions,
        source=provider_source,
    )

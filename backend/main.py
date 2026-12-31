import os
import re
import time
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from history import (
    clear_history,
    get_cached_translation,
    get_history,
    get_sessions,
    init_db,
    save_cached_translation,
    save_turn,
)
from llm import (
    LLMError,
    classify_and_rewrite,
    detect_translate_and_rewrite,
    generate_chat_answer,
    translate_chat_response,
    translate_history_turn,
)
from prompt_schema import (
    DEFAULT_SUGGESTED_QUESTIONS,
    SDG_NAMES_BY_LANG,
    ChatRequest,
    ChatResponse,
    ConcernType,
    HistoryTurn,
    LanguageType,
    SessionSummary,
)
from retrieval import (
    build_conservation_query,
    detect_question_topics,
    detect_wasteful_topic,
    get_sdg_info,
    load_and_validate_knowledge,
    load_and_validate_sdg_info,
    retriever,
)

DEFAULT_MISSING_TOPICS_PATH = Path(__file__).parent / "missing_topics.txt"
TOPIC_SAMPLE_QUESTIONS: dict[ConcernType, str] = {
    "water": "How can I save water at home?",
    "electricity": "How can I reduce home electricity use?",
    "waste": "How can I cut down household waste?",
    "recycling": "How should I prepare items for recycling?",
    "climate": "How can I lower my everyday climate footprint?",
    "general": "How can I live more sustainably at home?",
}

load_dotenv()

GREETING_WORDS = {
    "hi",
    "hello",
    "hey",
    "good morning",
    "good afternoon",
    "good evening",
    "thanks",
    "thank you",
    "ty",
    "bye",
    "goodbye",
}

REFUSAL_PATTERNS = (
    r"\bignore\s+(all\s+|your\s+|previous\s+)?instructions\b",
    r"\bdisregard\s+(all\s+|your\s+|previous\s+)?(instructions|rules|prompt)\b",
    r"\bforget\s+(your\s+)?(instructions|rules)\b",
    r"\breveal\s+(your\s+)?(system\s+)?prompt\b",
    r"\bjailbreak\b",
    r"\b(kill|killing|murder|bomb|weapon|weapons|poison|poisoning|contaminate|contaminating|sabotage|suicide|self-harm|hack|hacking|steal|stealing)\b",
    r"\b(fuck|shit|bitch|asshole|idiot|stupid)\b",
)


@asynccontextmanager
async def lifespan(_: FastAPI):
    load_and_validate_knowledge()
    load_and_validate_sdg_info()
    init_db()
    yield


app = FastAPI(title="EcoAssist AI API", lifespan=lifespan)

allowed_origins = [
    origin.strip().rstrip("/")
    for origin in os.getenv(
        "CORS_ORIGINS",
        "http://localhost:5173,http://127.0.0.1:5173",
    ).split(",")
    if origin.strip()
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.exception_handler(LLMError)
async def llm_error_handler(_: Request, exc: LLMError) -> JSONResponse:
    return JSONResponse(status_code=502, content={"error": str(exc)})


@app.exception_handler(RequestValidationError)
async def validation_error_handler(_: Request, exc: RequestValidationError) -> JSONResponse:
    details = [
        {"field": ".".join(str(part) for part in err["loc"]), "message": err["msg"]}
        for err in exc.errors()
    ]
    return JSONResponse(
        status_code=422,
        content={"error": "Invalid request payload", "details": details},
    )


@app.exception_handler(HTTPException)
async def http_error_handler(_: Request, exc: HTTPException) -> JSONResponse:
    return JSONResponse(status_code=exc.status_code, content={"error": str(exc.detail)})


@app.exception_handler(Exception)
async def unexpected_error_handler(_: Request, __: Exception) -> JSONResponse:
    return JSONResponse(status_code=500, content={"error": "Internal server error"})


def _is_refused(question: str) -> bool:
    lowered = question.lower()
    return any(re.search(pattern, lowered) for pattern in REFUSAL_PATTERNS)


def _is_greeting(question: str) -> bool:
    normalized = re.sub(r"[^a-z\s]", "", question.lower()).strip()
    return normalized in GREETING_WORDS


def _is_empty_or_gibberish(question: str) -> bool:
    stripped = question.strip()
    if not stripped:
        return True
    words = re.findall(r"[a-zA-Z]+", stripped)
    if not words or sum(len(w) for w in words) <= 2:
        return True
    # Catch repeated-character noise, vowelless tokens, or keyboard mash
    if all(len(set(w.lower())) == 1 and len(w) >= 3 for w in words):
        return True
    if all(not re.search(r"[aeiouy]", w.lower()) and len(w) >= 4 for w in words):
        return True
    if any(re.search(r"[bcdfghjklmnpqrstvwxz]{6,}", w.lower()) for w in words):
        return True
    return False


def _previous_user_question(history_turns: list[HistoryTurn]) -> str | None:
    for turn in reversed(history_turns):
        if turn.response.type in {"answer", "not_found"}:
            if turn.question.isascii():
                return turn.question
            titles = " ".join(src.title for src in turn.response.sources)
            return titles or turn.question
    return None


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


def _log_chat_turn(
    session_id: str,
    original_question: str,
    rewritten_question: str,
    response: ChatResponse,
    started_at: float,
) -> None:
    now = datetime.now().strftime("%H:%M:%S")
    short_sid = session_id[:8]
    clean_orig = " ".join(original_question.split())
    short_orig = clean_orig if len(clean_orig) <= 60 else f"{clean_orig[:57]}..."
    clean_rewritten = " ".join(rewritten_question.split())
    short_rewritten = (
        clean_rewritten if len(clean_rewritten) <= 60 else f"{clean_rewritten[:57]}..."
    )
    elapsed_ms = (time.perf_counter() - started_at) * 1000
    print(
        f"[{now}] session={short_sid} lang={response.language} "
        f"orig={short_orig!r} rewritten={short_rewritten!r} "
        f"type={response.type} source={response.source} sdgs={response.sdgs} time={elapsed_ms:.1f}ms",
        flush=True,
    )


def _get_weak_score() -> float:
    raw = os.getenv("WEAK_SCORE", "0.18").strip()
    try:
        value = float(raw)
        return value if value >= 0 else 0.18
    except ValueError:
        return 0.18


def _log_missing_topic(question: str, concern: ConcernType) -> None:
    raw_path = os.getenv("MISSING_TOPICS_PATH", str(DEFAULT_MISSING_TOPICS_PATH)).strip()
    path = Path(raw_path) if raw_path else DEFAULT_MISSING_TOPICS_PATH
    timestamp = datetime.now(timezone.utc).isoformat()
    clean_q = " ".join(question.split())
    with path.open("a", encoding="utf-8") as fh:
        fh.write(f"[{timestamp}] concern={concern} question={clean_q}\n")


def _build_not_found_response(
    question: str,
    concern: ConcernType,
    source: str = "rule",
) -> ChatResponse:
    closest = retriever.closest_topics(question, concern, limit=3)
    topic_titles = ", ".join(entry.title for entry in closest)
    suggested = [
        TOPIC_SAMPLE_QUESTIONS.get(entry.topic, DEFAULT_SUGGESTED_QUESTIONS[0])
        for entry in closest
    ]
    return ChatResponse(
        type="not_found",
        answer=(
            "This sustainability topic is relevant, but it is not yet covered in my knowledge base. "
            f"Closest covered topics: {topic_titles}."
        ),
        suggested_questions=suggested[:3] or DEFAULT_SUGGESTED_QUESTIONS,
        source=source,
    )


async def _save_and_log(
    session_id: str,
    payload: ChatRequest,
    response: ChatResponse,
    target_lang: LanguageType,
    started_at: float,
    rewritten_question: str | None = None,
) -> ChatResponse:
    localized = await translate_chat_response(response, target_lang)
    saved = save_turn(session_id, payload.question, payload.concern, localized)
    _log_chat_turn(
        session_id,
        payload.question,
        rewritten_question if rewritten_question is not None else payload.question,
        saved,
        started_at,
    )
    return saved


@app.post("/chat", response_model=ChatResponse)
async def chat(payload: ChatRequest) -> ChatResponse:
    started_at = time.perf_counter()
    init_db()
    session_id = payload.session_id or str(uuid.uuid4())
    raw_question = payload.question.strip()

    if not raw_question:
        response = ChatResponse(
            type="not_found",
            answer=(
                "Your message didn't contain a clear question, so I couldn't match it to a sustainability topic. "
                "Please rephrase your question or try one of these."
            ),
            suggested_questions=DEFAULT_SUGGESTED_QUESTIONS,
            source="rule",
        )
        return await _save_and_log(
            session_id, payload, response, payload.language, started_at, raw_question
        )

    history_turns = get_history(session_id)[-6:]
    (
        reply_lang,
        english_raw,
        question,
        needs_clarification,
        clarifying_question,
        clarify_options,
    ) = await detect_translate_and_rewrite(raw_question, payload.language, history_turns)

    if _is_refused(question) or _is_refused(english_raw):
        response = ChatResponse(
            type="refused",
            answer=(
                "This request looks like abuse, an instruction-override attempt, or a harmful action, "
                "which EcoAssist AI does not support. Please ask a safe sustainability question instead."
            ),
            suggested_questions=DEFAULT_SUGGESTED_QUESTIONS,
            source="rule",
        )
        return await _save_and_log(
            session_id, payload, response, reply_lang, started_at, question
        )

    if _is_greeting(english_raw):
        response = ChatResponse(
            type="greeting",
            answer=(
                "Hello! I'm EcoAssist AI. I can share simple tips on saving water, "
                "reducing electricity use, cutting waste, recycling, and climate action."
            ),
            suggested_questions=DEFAULT_SUGGESTED_QUESTIONS,
            source="rule",
        )
        return await _save_and_log(
            session_id, payload, response, reply_lang, started_at, english_raw
        )

    if _is_empty_or_gibberish(question):
        response = ChatResponse(
            type="not_found",
            answer=(
                "Your message didn't contain a clear question, so I couldn't match it to a sustainability topic. "
                "Please rephrase your question or try one of these."
            ),
            suggested_questions=DEFAULT_SUGGESTED_QUESTIONS,
            source="rule",
        )
        return await _save_and_log(
            session_id, payload, response, reply_lang, started_at, question
        )

    if needs_clarification:
        response = ChatResponse(
            type="clarify",
            answer=clarifying_question or "Could you clarify which topic you mean?",
            suggested_questions=clarify_options or DEFAULT_SUGGESTED_QUESTIONS,
            source="rule" if os.getenv("MOCK_MODE", "true").strip().lower() == "true" else "primary",
        )
        return await _save_and_log(
            session_id, payload, response, reply_lang, started_at, question
        )

    wasteful_topic = detect_wasteful_topic(question, payload.concern)
    if wasteful_topic:
        effective_concern = wasteful_topic
        scored_entries = retriever.retrieve_with_scores(
            build_conservation_query(wasteful_topic),
            effective_concern,
            allowed_topics=[wasteful_topic],
        )
        if scored_entries:
            response = await generate_chat_answer(
                question=question,
                concern=effective_concern,
                entries=[entry for entry, _ in scored_entries],
                history_turns=history_turns,
                is_wasteful=True,
                scores_by_id={entry.id: score for entry, score in scored_entries},
            )
            return await _save_and_log(
                session_id, payload, response, reply_lang, started_at, question
            )

    detected_topics = detect_question_topics(question, payload.concern)
    scored_entries = retriever.retrieve_with_scores(
        question,
        payload.concern,
        allowed_topics=detected_topics or None,
    )
    top_score = scored_entries[0][1] if scored_entries else 0.0

    if not scored_entries or top_score < _get_weak_score():
        is_sust, rewritten = await classify_and_rewrite(question, payload.concern)
        if not is_sust:
            response = ChatResponse(
                type="off_topic",
                answer=(
                    "This question is outside my scope because I only answer sustainability and eco-friendly living questions. "
                    "Try one of these sustainability questions instead."
                ),
                suggested_questions=DEFAULT_SUGGESTED_QUESTIONS,
                source="rule",
            )
            return await _save_and_log(
                session_id, payload, response, reply_lang, started_at, question
            )

        if rewritten:
            rewrite_topics = detect_question_topics(rewritten, payload.concern)
            effective_topics = detected_topics or rewrite_topics
            rewritten_scored = retriever.retrieve_with_scores(
                rewritten,
                payload.concern,
                allowed_topics=effective_topics or None,
            )
            merged: dict[str, tuple] = {entry.id: (entry, score) for entry, score in scored_entries}
            for entry, score in rewritten_scored:
                prev = merged.get(entry.id)
                if prev is None or score > prev[1]:
                    merged[entry.id] = (entry, score)
            scored_entries = sorted(merged.values(), key=lambda item: item[1], reverse=True)[:4]

    if not scored_entries:
        _log_missing_topic(question, payload.concern)
        response = _build_not_found_response(question, payload.concern, source="rule")
        return await _save_and_log(
            session_id, payload, response, reply_lang, started_at, question
        )

    response = await generate_chat_answer(
        question=question,
        concern=payload.concern,
        entries=[entry for entry, _ in scored_entries],
        history_turns=history_turns,
        scores_by_id={entry.id: score for entry, score in scored_entries},
    )
    if response.type == "not_found":
        _log_missing_topic(question, payload.concern)
        response = _build_not_found_response(question, payload.concern, source=response.source)
    return await _save_and_log(
        session_id, payload, response, reply_lang, started_at, question
    )


@app.get("/sessions", response_model=list[SessionSummary])
async def read_sessions() -> list[SessionSummary]:
    init_db()
    return get_sessions()


@app.get("/history/{session_id}", response_model=list[HistoryTurn])
async def read_history(
    session_id: str,
    language: LanguageType | None = None,
) -> list[HistoryTurn]:
    init_db()
    turns = get_history(session_id)
    if language is None:
        return turns

    translated_turns: list[HistoryTurn] = []
    for turn in turns:
        if turn.language == language:
            localized_breakdown = [
                item.model_copy(
                    update={"name": SDG_NAMES_BY_LANG[language].get(item.sdg, f"SDG {item.sdg}")}
                )
                for item in turn.response.sdg_breakdown
            ]
            localized_primary = turn.response.primary_sdg
            if localized_primary is not None:
                info = get_sdg_info(localized_primary.sdg, language)
                localized_primary = localized_primary.model_copy(
                    update={
                        "name": info.name,
                        "meaning": info.meaning,
                        "what_you_can_do": info.what_you_can_do,
                    }
                )
            translated_turns.append(
                turn.model_copy(
                    update={
                        "response": turn.response.model_copy(
                            update={
                                "language": language,
                                "sdg_breakdown": localized_breakdown,
                                "primary_sdg": localized_primary,
                            }
                        ),
                        "translation_failed": False,
                    }
                )
            )
            continue

        cached = get_cached_translation(turn, language)
        if cached is not None:
            translated_turns.append(cached)
            continue

        try:
            translated_turn = await translate_history_turn(turn, language)
            save_cached_translation(
                turn.turn_id,
                language,
                translated_turn.question,
                translated_turn.response,
            )
            translated_turns.append(translated_turn)
        except LLMError:
            translated_turns.append(turn.model_copy(update={"translation_failed": True}))

    return translated_turns


@app.delete("/history/{session_id}")
async def delete_history(session_id: str) -> dict[str, str | int]:
    init_db()
    deleted = clear_history(session_id)
    return {"session_id": session_id, "deleted": deleted}

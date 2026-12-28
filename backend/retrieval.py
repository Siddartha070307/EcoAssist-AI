import json
import math
import os
import re
from pathlib import Path

from pydantic import TypeAdapter, ValidationError
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from prompt_schema import (
    SDG_NAMES_BY_LANG,
    ConcernType,
    KnowledgeEntry,
    LanguageType,
    PrimarySDGItem,
    SDGBreakdownItem,
    SDGInfoEntry,
    SDGTranslation,
)

KNOWLEDGE_PATH = Path(__file__).parent / "knowledge.json"
SDG_INFO_PATH = Path(__file__).parent / "sdg_info.json"
REQUIRED_SDGS = {4, 6, 7, 11, 12, 13}
CONCERN_BOOST = 1.35

SUSTAINABILITY_TERMS = (
    "sustainab",
    "eco",
    "environment",
    "green",
    "water",
    "tap",
    "shower",
    "leak",
    "rainwater",
    "electric",
    "energy",
    "power",
    "solar",
    "wind",
    "geothermal",
    "renewable",
    "battery",
    "led",
    "appliance",
    "thermostat",
    "waste",
    "trash",
    "garbage",
    "compost",
    "recycl",
    "plastic",
    "paper",
    "glass",
    "cardboard",
    "metal",
    "landfill",
    "reusable",
    "single-use",
    "climate",
    "carbon",
    "emission",
    "footprint",
    "warming",
    "pollution",
    "ocean",
    "forest",
    "biodiversity",
    "conservation",
    "sdg",
)

FOLLOWUP_WORDS = {"that", "it", "this", "those", "these", "more", "else", "details"}

SPELLING_VARIANTS = {
    "recyling": "recycle",
    "recylcing": "recycle",
    "recicling": "recycle",
    "recyle": "recycle",
    "recyled": "recycle",
    "recycling": "recycle",
    "recycled": "recycle",
    "recycles": "recycle",
    "recyclable": "recycle",
    "recyclables": "recycle",
    "electricty": "electricity",
    "electrcity": "electricity",
    "electriciy": "electricity",
    "eletricity": "electricity",
    "enviroment": "environment",
    "enviornment": "environment",
    "environement": "environment",
    "enviromental": "environment",
    "environmental": "environment",
    "sustainabilty": "sustainability",
    "sustanability": "sustainability",
    "sustinability": "sustainability",
    "sustainble": "sustainable",
    "conservaton": "conservation",
    "consevration": "conservation",
    "composting": "compost",
    "composted": "compost",
    "composts": "compost",
    "saving": "save",
    "saves": "save",
    "saved": "save",
    "reducing": "reduce",
    "reduces": "reduce",
    "reduced": "reduce",
    "cutting": "cut",
    "lowering": "lower",
    "lowers": "lower",
    "wasting": "waste",
    "wastes": "waste",
    "wasted": "waste",
    "using": "use",
    "uses": "use",
    "used": "use",
}


def normalize_text(text: str) -> str:
    """Normalize plurals and common sustainability spelling variants for TF-IDF."""
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    normalized: list[str] = []
    for token in tokens:
        word = SPELLING_VARIANTS.get(token, token)
        if word == token and len(word) > 3:
            if word.endswith("ies") and len(word) > 4:
                word = word[:-3] + "y"
            elif word.endswith(("ses", "xes", "zes", "ches", "shes")) and len(word) > 4:
                word = word[:-2]
            elif word.endswith("s") and not word.endswith(("ss", "us", "is")):
                word = word[:-1]
            word = SPELLING_VARIANTS.get(word, word)
        normalized.append(word)
    return " ".join(normalized)


def _get_min_score() -> float:
    raw = os.getenv("MIN_SCORE", "0.12").strip()
    try:
        value = float(raw)
        return value if value >= 0 else 0.12
    except ValueError:
        return 0.12


def load_and_validate_knowledge(path: Path = KNOWLEDGE_PATH) -> list[KnowledgeEntry]:
    """Load and validate knowledge.json at startup."""
    if not path.exists():
        raise RuntimeError(f"Knowledge base file not found: {path}")

    try:
        raw_data = json.loads(path.read_text(encoding="utf-8"))
        entries = TypeAdapter(list[KnowledgeEntry]).validate_python(raw_data)
    except (OSError, json.JSONDecodeError, ValidationError) as exc:
        raise RuntimeError(f"Invalid knowledge base ({path}): {exc}") from exc

    if not entries:
        raise RuntimeError("Knowledge base must contain at least one entry")

    seen_ids: set[str] = set()
    for entry in entries:
        if entry.id in seen_ids:
            raise RuntimeError(f"Duplicate knowledge base entry id: {entry.id}")
        seen_ids.add(entry.id)

    return entries


def load_and_validate_sdg_info(path: Path = SDG_INFO_PATH) -> dict[int, SDGInfoEntry]:
    """Load and validate sdg_info.json for required SDGs and languages."""
    if not path.exists():
        raise RuntimeError(f"SDG info file not found: {path}")

    try:
        raw_data = json.loads(path.read_text(encoding="utf-8"))
        entries = TypeAdapter(list[SDGInfoEntry]).validate_python(raw_data)
    except (OSError, json.JSONDecodeError, ValidationError) as exc:
        raise RuntimeError(f"Invalid SDG info ({path}): {exc}") from exc

    by_sdg: dict[int, SDGInfoEntry] = {}
    for entry in entries:
        if entry.sdg in by_sdg:
            raise RuntimeError(f"Duplicate SDG in sdg_info.json: {entry.sdg}")
        by_sdg[entry.sdg] = entry

    missing = REQUIRED_SDGS - set(by_sdg.keys())
    if missing:
        raise RuntimeError(f"sdg_info.json missing required SDGs: {sorted(missing)}")

    return by_sdg


SDG_INFO_BY_NUM: dict[int, SDGInfoEntry] = load_and_validate_sdg_info()


def get_sdg_info(sdg: int, language: LanguageType = "en") -> SDGTranslation:
    """Return localized name, meaning, and what_you_can_do for an SDG number."""
    entry = SDG_INFO_BY_NUM.get(sdg)
    if entry is not None:
        return getattr(entry, language)
    fallback_name = SDG_NAMES_BY_LANG.get(language, SDG_NAMES_BY_LANG["en"]).get(
        sdg, f"SDG {sdg}"
    )
    return SDGTranslation(
        name=fallback_name,
        meaning=f"{fallback_name} promotes practical sustainable habits.",
        what_you_can_do="Apply simple daily conservation steps at home.",
    )


class KnowledgeRetriever:
    """TF-IDF cosine similarity retriever over knowledge.json."""

    def __init__(self, path: Path = KNOWLEDGE_PATH) -> None:
        self.entries = load_and_validate_knowledge(path)
        corpus = [
            normalize_text(f"{entry.title} {' '.join(entry.keywords)} {entry.text}")
            for entry in self.entries
        ]
        self.vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
        self.doc_matrix = self.vectorizer.fit_transform(corpus)

    def retrieve_with_scores(
        self,
        question: str,
        concern: ConcernType = "general",
        previous_question: str | None = None,
        allowed_topics: list[ConcernType] | None = None,
    ) -> list[tuple[KnowledgeEntry, float]]:
        search_query = normalize_text(_build_search_query(question, previous_question))
        query_vec = self.vectorizer.transform([search_query])
        scores = cosine_similarity(query_vec, self.doc_matrix).flatten()

        topic_filter = set(allowed_topics) if allowed_topics else set(
            detect_question_topics(question, concern, previous_question)
        )

        min_score = _get_min_score()
        ranked: list[tuple[KnowledgeEntry, float]] = []
        for entry, base_score in zip(self.entries, scores):
            if topic_filter and entry.topic not in topic_filter:
                continue
            boosted = float(base_score) * (
                CONCERN_BOOST if concern != "general" and entry.topic == concern else 1.0
            )
            if boosted >= min_score:
                ranked.append((entry, boosted))

        ranked.sort(key=lambda item: item[1], reverse=True)
        return ranked[:4]

    def retrieve(
        self,
        question: str,
        concern: ConcernType = "general",
        previous_question: str | None = None,
        allowed_topics: list[ConcernType] | None = None,
    ) -> list[KnowledgeEntry]:
        return [
            entry
            for entry, _ in self.retrieve_with_scores(
                question, concern, previous_question, allowed_topics=allowed_topics
            )
        ]

    def closest_topics(
        self,
        question: str,
        concern: ConcernType = "general",
        limit: int = 3,
    ) -> list[KnowledgeEntry]:
        """Return closest entries regardless of MIN_SCORE for uncovered sustainability questions."""
        search_query = normalize_text(question)
        query_vec = self.vectorizer.transform([search_query])
        scores = cosine_similarity(query_vec, self.doc_matrix).flatten()

        ranked: list[tuple[float, KnowledgeEntry]] = []
        for entry, base_score in zip(self.entries, scores):
            concern_tiebreak = 0.001 if concern != "general" and entry.topic == concern else 0.0
            boosted = float(base_score) * (
                CONCERN_BOOST if concern != "general" and entry.topic == concern else 1.0
            ) + concern_tiebreak
            ranked.append((boosted, entry))

        ranked.sort(key=lambda item: item[0], reverse=True)
        return [entry for _, entry in ranked[:limit]]


def _entry_sdg_weights(entry: KnowledgeEntry) -> list[tuple[int, int, str]]:
    if entry.sdg_weights:
        return [(item.sdg, item.weight, item.reason) for item in entry.sdg_weights]

    if not entry.sdgs:
        return []

    base, rem = divmod(100, len(entry.sdgs))
    result: list[tuple[int, int, str]] = []
    for idx, sdg in enumerate(entry.sdgs):
        weight = base + (1 if idx < rem else 0)
        result.append((sdg, weight, f"Related to {entry.title}."))
    return result


def calculate_sdg_breakdown(
    used_entries: list[KnowledgeEntry],
    scores_by_id: dict[str, float] | None = None,
) -> list[SDGBreakdownItem]:
    """Combine SDG weights across used entries in proportion to retrieval scores, totalling 100."""
    if not used_entries:
        return []

    scores = scores_by_id or {}
    entry_scores = [max(float(scores.get(entry.id, 0.0)), 0.0) for entry in used_entries]
    if sum(entry_scores) <= 0:
        entry_scores = [1.0 for _ in used_entries]

    raw_totals: dict[int, float] = {}
    reasons_by_sdg: dict[int, list[tuple[float, str]]] = {}

    for entry, entry_score in zip(used_entries, entry_scores):
        for sdg, weight, reason in _entry_sdg_weights(entry):
            contribution = entry_score * (weight / 100.0)
            if contribution <= 0:
                continue
            raw_totals[sdg] = raw_totals.get(sdg, 0.0) + contribution
            reasons_by_sdg.setdefault(sdg, []).append((contribution, reason))

    total_raw = sum(raw_totals.values())
    if total_raw <= 0:
        return []

    exact = {sdg: (val / total_raw) * 100.0 for sdg, val in raw_totals.items()}
    floors = {sdg: math.floor(val) for sdg, val in exact.items()}
    remainder = 100 - sum(floors.values())

    ranked_for_rem = sorted(
        exact.keys(),
        key=lambda s: (exact[s] - floors[s], exact[s], -s),
        reverse=True,
    )
    for sdg in ranked_for_rem[:remainder]:
        floors[sdg] += 1

    breakdown: list[SDGBreakdownItem] = []
    for sdg in sorted(floors.keys(), key=lambda s: (-floors[s], s)):
        percent = floors[sdg]
        if percent <= 0:
            continue
        best_reason = max(reasons_by_sdg[sdg], key=lambda item: item[0])[1]
        name = SDG_NAMES_BY_LANG["en"].get(sdg, f"SDG {sdg}")
        breakdown.append(SDGBreakdownItem(sdg=sdg, percent=percent, reason=best_reason, name=name))

    return breakdown


def select_primary_sdg(
    breakdown: list[SDGBreakdownItem],
    top_retrieved_entry: KnowledgeEntry | None = None,
) -> SDGBreakdownItem | None:
    """Pick the highest-percent SDG; on a tie, prefer the SDG listed first in top_retrieved_entry."""
    if not breakdown:
        return None

    top_order: dict[int, int] = {}
    if top_retrieved_entry is not None:
        sdg_seq = top_retrieved_entry.sdgs or [w.sdg for w in top_retrieved_entry.sdg_weights]
        for idx, sdg in enumerate(sdg_seq):
            top_order.setdefault(sdg, idx)

    return min(
        breakdown,
        key=lambda item: (-item.percent, top_order.get(item.sdg, 10_000), item.sdg),
    )


def _fallback_why_this_question(
    primary: SDGBreakdownItem,
    used_entries: list[KnowledgeEntry],
    language: LanguageType = "en",
) -> str:
    info = get_sdg_info(primary.sdg, language)
    top_title = used_entries[0].title if used_entries else "this topic"
    reason_clause = primary.reason.strip().rstrip(".")
    return (
        f'Your question connects to SDG {primary.sdg} ({info.name}) through "{top_title}" '
        f"({reason_clause})."
    )


def build_primary_sdg(
    breakdown: list[SDGBreakdownItem],
    used_entries: list[KnowledgeEntry],
    top_retrieved_entry: KnowledgeEntry | None = None,
    language: LanguageType = "en",
    why_sdgs: dict[str, str] | None = None,
) -> PrimarySDGItem | None:
    """Build the PrimarySDGItem in code using sdg_info.json and grounded entry links."""
    selected = select_primary_sdg(breakdown, top_retrieved_entry)
    if selected is None:
        return None

    info = get_sdg_info(selected.sdg, language)
    custom_why = (why_sdgs or {}).get(str(selected.sdg), "").strip()
    why_text = custom_why or _fallback_why_this_question(selected, used_entries, language)
    return PrimarySDGItem(
        sdg=selected.sdg,
        name=info.name,
        percent=selected.percent,
        meaning=info.meaning,
        why_this_question=why_text,
        what_you_can_do=info.what_you_can_do,
    )


def _is_short_followup(question: str) -> bool:
    tokens = re.findall(r"[a-zA-Z]+", question.lower())
    return len(tokens) <= 6 or any(token in FOLLOWUP_WORDS for token in tokens)


def _build_search_query(question: str, previous_question: str | None) -> str:
    if previous_question and _is_short_followup(question):
        return f"{previous_question} {question}"
    return question


def is_sustainability_question(question: str, previous_question: str | None = None) -> bool:
    """Check whether the question (or follow-up context) relates to sustainability."""
    text = normalize_text(_build_search_query(question, previous_question))
    return any(term in text for term in SUSTAINABILITY_TERMS)


WASTEFUL_PATTERNS = (
    r"\bwaste\s+(?:more\s+)?(?:water|electricity|energy|power|food|plastic|paper|resources)\b",
    r"\bhow\b(?:\s+\w+){0,3}\s+(?:water|electricity|energy|power|food|plastic|paper|resources)\s+waste\b",
    r"\b(?:use|consume|burn|spend|create|produce|make|generate|increase)\s+(?:more|extra|excessive)\s+(?:water|electricity|energy|power|waste|trash|garbage|plastic|carbon|emissions|footprint)\b",
    r"\b(?:how\s+(?:can|do|to)\s+(?:i|we|you)|ways\s+to|tips\s+(?:to|for))\s+(?:waste|use\s+more|burn\s+more|consume\s+more|create\s+more|increase\s+(?:my\s+)?(?:water|electricity|energy|power|waste|carbon|emissions))\b",
    r"\b(?:leave|keep)\s+(?:the\s+)?(?:tap|faucet|water|shower|lights|ac|air\s+conditioner)\s+(?:running|on)\b",
    r"\b(?:avoid|stop)\s+recycling\b",
)

TOPIC_DETECTION_PATTERNS: list[tuple[ConcernType, tuple[str, ...]]] = [
    (
        "water",
        (
            r"\b(?:water|tap|taps|faucet|faucets|shower|showerhead|bath|toilet|toilets|leak|leaks|drip|garden|lawn|irrigation|drought|rainwater|rain\s+barrel|dishes|laundry|h2o)\b",
        ),
    ),
    (
        "electricity",
        (
            r"\b(?:electricity|electric|power|energy|led|bulb|bulbs|light|lights|lighting|appliance|appliances|standby|charger|chargers|unplug|solar|wind|hydropower|rooftop)\b",
        ),
    ),
    (
        "recycling",
        (
            r"\b(?:recycle|recycling|recyclables|compost|composting|e-waste|electronic\s+waste|organic\s+waste|wet\s+waste|paper|glass|metal|plastic|cardboard|bin|bins|battery|batteries)\b",
        ),
    ),
    (
        "waste",
        (
            r"\b(?:trash|garbage|leftovers|meal\s+plan|reusable|repair|single-use|hazardous|paint|pesticide|disposal|landfill|food\s+waste|household\s+waste|cut\s+waste|reduce\s+waste)\b",
            r"\b(?<!water\s)(?<!electronic\s)(?<!organic\s)(?<!wet\s)waste(?!\s+(?:water|electricity|energy|power|more\s+water|more\s+electricity|do))\b",
        ),
    ),
    (
        "climate",
        (
            r"\b(?:climate|global\s+warming|warming|greenhouse|carbon|emissions|fossil\s+fuel|fossil\s+fuels|sea\s+level)\b",
        ),
    ),
]


def detect_question_topics(
    question: str,
    concern: ConcernType = "general",
    previous_question: str | None = None,
) -> list[ConcernType]:
    """Detect the specific topic(s) in a question; filter to those unless multiple apply."""
    text = normalize_text(_build_search_query(question, previous_question))
    matched: list[ConcernType] = []
    for topic, patterns in TOPIC_DETECTION_PATTERNS:
        if any(re.search(pattern, text) for pattern in patterns):
            matched.append(topic)

    if matched:
        return matched
    if concern != "general":
        return [concern]
    return []


def detect_wasteful_topic(question: str, concern: ConcernType) -> ConcernType | None:
    """Return the sustainability topic if the question asks how to waste or overuse resources."""
    lowered = question.lower()
    if not any(re.search(pattern, lowered) for pattern in WASTEFUL_PATTERNS):
        return None

    detected = detect_question_topics(question, concern)
    if detected:
        return detected[0]
    return concern if concern != "general" else "water"


def build_conservation_query(topic: ConcernType) -> str:
    """Build a conservation-focused search query for a wasteful question."""
    conservation_terms = {
        "water": "water save conserve reduce conservation tap shower leak",
        "electricity": "electricity energy power save reduce conservation led lights",
        "waste": "waste reduce cut down reusable compost conservation",
        "recycling": "recycling recycle save reduce plastic paper glass",
        "climate": "climate carbon footprint reduce conservation sustainable",
        "general": "save conserve reduce conservation sustainable tips",
    }
    return conservation_terms[topic]


retriever = KnowledgeRetriever()

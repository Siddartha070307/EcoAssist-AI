import json
import os
import re
from pathlib import Path

from pydantic import TypeAdapter, ValidationError
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from prompt_schema import ConcernType, KnowledgeEntry

KNOWLEDGE_PATH = Path(__file__).parent / "knowledge.json"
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


class KnowledgeRetriever:
    """TF-IDF cosine similarity retriever over knowledge.json."""

    def __init__(self, path: Path = KNOWLEDGE_PATH) -> None:
        self.entries = load_and_validate_knowledge(path)
        corpus = [
            f"{entry.title} {entry.text} {' '.join(entry.keywords)}"
            for entry in self.entries
        ]
        self.vectorizer = TfidfVectorizer(stop_words="english")
        self.doc_matrix = self.vectorizer.fit_transform(corpus)

    def retrieve(
        self,
        question: str,
        concern: ConcernType = "general",
        previous_question: str | None = None,
    ) -> list[KnowledgeEntry]:
        search_query = _build_search_query(question, previous_question)
        query_vec = self.vectorizer.transform([search_query])
        scores = cosine_similarity(query_vec, self.doc_matrix).flatten()

        min_score = _get_min_score()
        ranked: list[tuple[float, KnowledgeEntry]] = []
        for entry, base_score in zip(self.entries, scores):
            boosted = float(base_score) * (
                CONCERN_BOOST if concern != "general" and entry.topic == concern else 1.0
            )
            if boosted >= min_score:
                ranked.append((boosted, entry))

        ranked.sort(key=lambda item: item[0], reverse=True)
        return [entry for _, entry in ranked[:3]]


def _is_short_followup(question: str) -> bool:
    tokens = re.findall(r"[a-zA-Z]+", question.lower())
    return len(tokens) <= 6 or any(token in FOLLOWUP_WORDS for token in tokens)


def _build_search_query(question: str, previous_question: str | None) -> str:
    if previous_question and _is_short_followup(question):
        return f"{previous_question} {question}"
    return question


def is_sustainability_question(question: str, previous_question: str | None = None) -> bool:
    """Check whether the question (or follow-up context) relates to sustainability."""
    text = _build_search_query(question, previous_question).lower()
    return any(term in text for term in SUSTAINABILITY_TERMS)


retriever = KnowledgeRetriever()

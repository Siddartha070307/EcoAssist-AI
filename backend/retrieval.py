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

    def retrieve(
        self,
        question: str,
        concern: ConcernType = "general",
        previous_question: str | None = None,
    ) -> list[KnowledgeEntry]:
        search_query = normalize_text(_build_search_query(question, previous_question))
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
        return [entry for _, entry in ranked[:4]]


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
    r"\b(?:use|consume|burn|spend|create|produce|make|generate|increase)\s+(?:more|extra|excessive)\s+(?:water|electricity|energy|power|waste|trash|garbage|plastic|carbon|emissions|footprint)\b",
    r"\b(?:how\s+(?:can|do|to)\s+(?:i|we|you)|ways\s+to|tips\s+(?:to|for))\s+(?:waste|use\s+more|burn\s+more|consume\s+more|create\s+more|increase\s+(?:my\s+)?(?:water|electricity|energy|power|waste|carbon|emissions))\b",
    r"\b(?:leave|keep)\s+(?:the\s+)?(?:tap|faucet|water|shower|lights|ac|air\s+conditioner)\s+(?:running|on)\b",
    r"\b(?:avoid|stop)\s+recycling\b",
)

TOPIC_KEYWORDS: list[tuple[ConcernType, tuple[str, ...]]] = [
    ("water", ("water", "tap", "faucet", "shower", "leak", "rainwater")),
    ("electricity", ("electricity", "electric", "power", "energy", "light", "lights", "ac", "appliance")),
    ("recycling", ("recycling", "recycle", "recyclables", "plastic", "cardboard", "paper", "glass")),
    ("waste", ("waste", "trash", "garbage", "food", "compost", "resources")),
    ("climate", ("climate", "carbon", "emissions", "footprint")),
]


def detect_wasteful_topic(question: str, concern: ConcernType) -> ConcernType | None:
    """Return the sustainability topic if the question asks how to waste or overuse resources."""
    lowered = question.lower()
    if not any(re.search(pattern, lowered) for pattern in WASTEFUL_PATTERNS):
        return None

    for topic, words in TOPIC_KEYWORDS:
        if any(re.search(rf"\b{re.escape(word)}\b", lowered) for word in words):
            return topic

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

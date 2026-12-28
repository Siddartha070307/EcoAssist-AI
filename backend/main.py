import re
import time
import uuid
from contextlib import asynccontextmanager
from datetime import datetime

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from history import clear_history, get_history, init_db, save_turn
from llm import LLMError, generate_chat_answer
from prompt_schema import (
    DEFAULT_SUGGESTED_QUESTIONS,
    ChatRequest,
    ChatResponse,
    HistoryTurn,
)
from retrieval import (
    build_conservation_query,
    detect_wasteful_topic,
    is_sustainability_question,
    load_and_validate_knowledge,
    retriever,
)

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
    init_db()
    yield


app = FastAPI(title="EcoAssist AI API", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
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
            return turn.question
    return None


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


def _log_chat_turn(
    session_id: str,
    question: str,
    response: ChatResponse,
    started_at: float,
) -> None:
    now = datetime.now().strftime("%H:%M:%S")
    short_sid = session_id[:8]
    clean_q = " ".join(question.split())
    short_q = clean_q if len(clean_q) <= 60 else f"{clean_q[:57]}..."
    elapsed_ms = (time.perf_counter() - started_at) * 1000
    print(
        f"[{now}] session={short_sid} q={short_q!r} type={response.type} "
        f"source={response.source} sdgs={response.sdgs} time={elapsed_ms:.1f}ms",
        flush=True,
    )


def _save_and_log(
    session_id: str,
    payload: ChatRequest,
    response: ChatResponse,
    started_at: float,
) -> ChatResponse:
    saved = save_turn(session_id, payload.question, payload.concern, response)
    _log_chat_turn(session_id, payload.question, saved, started_at)
    return saved


@app.post("/chat", response_model=ChatResponse)
async def chat(payload: ChatRequest) -> ChatResponse:
    started_at = time.perf_counter()
    init_db()
    session_id = payload.session_id or str(uuid.uuid4())
    question = payload.question.strip()

    if _is_refused(question):
        response = ChatResponse(
            type="refused",
            answer=(
                "This request looks like abuse, an instruction-override attempt, or a harmful action, "
                "which EcoAssist AI does not support. Please ask a safe sustainability question instead."
            ),
            suggested_questions=DEFAULT_SUGGESTED_QUESTIONS,
            source="rule",
        )
        return _save_and_log(session_id, payload, response, started_at)

    if _is_greeting(question):
        response = ChatResponse(
            type="greeting",
            answer=(
                "Hello! I'm EcoAssist AI. I can share simple tips on saving water, "
                "reducing electricity use, cutting waste, recycling, and climate action."
            ),
            suggested_questions=DEFAULT_SUGGESTED_QUESTIONS,
            source="rule",
        )
        return _save_and_log(session_id, payload, response, started_at)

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
        return _save_and_log(session_id, payload, response, started_at)

    history_turns = get_history(session_id)
    prev_question = _previous_user_question(history_turns)

    wasteful_topic = detect_wasteful_topic(question, payload.concern)
    if wasteful_topic:
        effective_concern = wasteful_topic
        entries = retriever.retrieve(
            build_conservation_query(wasteful_topic),
            effective_concern,
        )
        if entries:
            label = "resources" if wasteful_topic == "waste" else wasteful_topic
            redirect_prefix = f"Here's how to avoid wasting {label} instead"
            response = await generate_chat_answer(
                question=question,
                concern=effective_concern,
                entries=entries,
                history_turns=history_turns[-4:],
                redirect_prefix=redirect_prefix,
            )
            return _save_and_log(session_id, payload, response, started_at)

    entries = retriever.retrieve(question, payload.concern, previous_question=prev_question)

    if not entries:
        if is_sustainability_question(question, prev_question):
            response = ChatResponse(
                type="not_found",
                answer=(
                    "That sustainability topic isn't covered in my current knowledge base yet. "
                    "Please try one of these related questions."
                ),
                suggested_questions=DEFAULT_SUGGESTED_QUESTIONS,
                source="rule",
            )
        else:
            response = ChatResponse(
                type="off_topic",
                answer=(
                    "This question is outside my scope because I only answer sustainability and eco-friendly living questions. "
                    "Try one of these sustainability questions instead."
                ),
                suggested_questions=DEFAULT_SUGGESTED_QUESTIONS,
                source="rule",
            )
        return _save_and_log(session_id, payload, response, started_at)

    response = await generate_chat_answer(
        question=question,
        concern=payload.concern,
        entries=entries,
        history_turns=history_turns[-4:],
    )
    return _save_and_log(session_id, payload, response, started_at)


@app.get("/history/{session_id}", response_model=list[HistoryTurn])
async def read_history(session_id: str) -> list[HistoryTurn]:
    init_db()
    return get_history(session_id)


@app.delete("/history/{session_id}")
async def delete_history(session_id: str) -> dict[str, str | int]:
    init_db()
    deleted = clear_history(session_id)
    return {"session_id": session_id, "deleted": deleted}

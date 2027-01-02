# EcoAssist AI

EcoAssist AI is a retrieval-grounded sustainability assistant built with FastAPI, React, and OpenAI-compatible LLM APIs. It combines TF-IDF cosine retrieval (retrieval.py), Pydantic schema enforcement (prompt_schema.py), and automatic model fallback (llm.py) to deliver structured, cited recommendations without hallucinations.

## Structure

```text
backend/
  main.py           FastAPI app, rules, CORS, JSON errors, endpoints
  llm.py            LLM wrapper (timeout, 1 retry, fallback, MOCK_MODE)
  retrieval.py      Startup validation + TF-IDF cosine retrieval
  history.py        SQLite conversation persistence (parameterized queries)
  prompt_schema.py  Pydantic schemas and prompt builder
  knowledge.json    5 SAMPLE sustainability entries (empty URLs)
  watch.py          Read-only SQLite live turn watcher
  test_chat.py      Pytest suite covering all response types & history (mock mode)
frontend/           Single-page React + Vite UI
```

## Run Locally (Windows PowerShell)

### Terminal 1 — Backend (`http://localhost:8000`)

```powershell
cd backend
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
python -m uvicorn main:app --reload --port 8000
```

*(If `backend/.env` already exists, you can skip `Copy-Item .env.example .env`.)*

Verify the backend:

```powershell
curl http://localhost:8000/health
# {"status":"ok"}
```

By default, `MOCK_MODE=true` in `backend/.env` returns grounded mock responses (`"source": "mock"`) without calling an external LLM. Set `MOCK_MODE=false` and configure `PRIMARY_*` and `FALLBACK_*` values in `backend/.env` to call live OpenAI-compatible endpoints. Adjust `MIN_SCORE` (default `0.12`) to tune TF-IDF retrieval sensitivity.

### Terminal 2 — Database Watcher

```powershell
cd backend
.\venv\Scripts\Activate.ps1
python watch.py
```

### Terminal 3 — Frontend (`http://localhost:5173`)

```powershell
cd frontend
npm install
Copy-Item .env.example .env
npm run dev
```

*(If `frontend/.env` already exists, you can skip `Copy-Item .env.example .env`.)*

Open `http://localhost:5173` in your browser.

## Run Tests (Mock Mode)

```powershell
cd backend
.\venv\Scripts\Activate.ps1
pytest
```

## API Endpoints

- `GET /health` -> `{"status": "ok"}`
- `POST /chat` -> `{"session_id" (optional), "question", "concern"}` returning `{session_id, turn_id, type, answer, recommendations, sdgs, sources, suggested_questions, source}`
- `GET /history/{session_id}` -> all stored turns, oldest first
- `DELETE /history/{session_id}` -> clears stored turns for the session

## Troubleshooting

- **Missing `.env`:** Copy `.env.example` to `.env` in both `backend/` and `frontend/`. Without `backend/.env`, `MOCK_MODE` defaults to `false` and live LLM calls fail unless provider variables are set.
- **CORS errors:** Open the frontend at `http://localhost:5173` or `http://127.0.0.1:5173`. Other origins are blocked by `CORSMiddleware` in `backend/main.py`.
- **Invalid API keys:** If `MOCK_MODE=false` and a provider returns `401`/`403`, verify `PRIMARY_API_KEY` and `FALLBACK_API_KEY` in `backend/.env` (and ensure `PRIMARY_API_URL` / `FALLBACK_API_URL` match your provider). Restart `uvicorn` after editing `.env`.

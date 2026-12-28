# EcoAssist AI

Minimal FastAPI + React hackathon starter for **EcoAssist AI**, a sustainability awareness chatbot backed by TF-IDF retrieval over `knowledge.json`, SQLite session history, and an LLM wrapper with timeout, retry, fallback, and mock mode.

## Structure

```text
backend/
  main.py           FastAPI app, rules, CORS, JSON errors, endpoints
  llm.py            LLM wrapper (timeout, 1 retry, fallback, MOCK_MODE)
  retrieval.py      Startup validation + TF-IDF cosine retrieval
  history.py        SQLite conversation persistence (parameterized queries)
  prompt_schema.py  Pydantic schemas and prompt builder
  knowledge.json    5 SAMPLE sustainability entries (empty URLs)
  test_chat.py      Pytest suite covering all response types & history (mock mode)
frontend/           Single-page React + Vite UI
```

## 1. Run Backend

### macOS / Linux

```bash
cd backend
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
uvicorn main:app --reload --port 8000
```

### Windows (PowerShell)

```powershell
cd backend
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
uvicorn main:app --reload --port 8000
```

Verify the backend:

```bash
curl http://localhost:8000/health
# {"status":"ok"}
```

By default, `MOCK_MODE=true` in `backend/.env` returns grounded mock responses (`"source": "mock"`) without calling an external LLM. Set `MOCK_MODE=false` and configure `PRIMARY_*` and `FALLBACK_*` values in `backend/.env` to call live OpenAI-compatible endpoints. Adjust `MIN_SCORE` (default `0.12`) to tune TF-IDF retrieval sensitivity.

## 2. Run Tests (Mock Mode)

```powershell
cd backend
.\venv\Scripts\Activate.ps1
pytest
```

## 3. API Endpoints

- `GET /health` -> `{"status": "ok"}`
- `POST /chat` -> `{"session_id", "question", "concern"}` returning `{type, answer, recommendations, sdgs, sources, suggested_questions, source}`
- `GET /history/{session_id}` -> all stored turns, oldest first
- `DELETE /history/{session_id}` -> clears stored turns for the session

## 4. Run Frontend

Open a second terminal:

### macOS / Linux

```bash
cd frontend
npm install
cp .env.example .env
npm run dev
```

### Windows (PowerShell)

```powershell
cd frontend
npm install
Copy-Item .env.example .env
npm run dev
```

Open `http://localhost:5173` in your browser.

## Troubleshooting

- **Missing `.env`:** Copy `.env.example` to `.env` in both `backend/` and `frontend/`. Without `backend/.env`, `MOCK_MODE` defaults to `false` and live LLM calls fail unless provider variables are set.
- **CORS errors:** Open the frontend at `http://localhost:5173` or `http://127.0.0.1:5173`. Other origins are blocked by `CORSMiddleware` in `backend/main.py`.
- **Invalid API keys:** If `MOCK_MODE=false` and a provider returns `401`/`403`, verify `PRIMARY_API_KEY` and `FALLBACK_API_KEY` in `backend/.env` (and ensure `PRIMARY_API_URL` / `FALLBACK_API_URL` match your provider). Restart `uvicorn` after editing `.env`.

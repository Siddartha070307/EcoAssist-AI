# EcoAssist AI deployment: Render + Vercel

This project is deployed as two independent services:

- **Backend:** Render Web Service (FastAPI, free plan).
- **Frontend:** Vercel project (Vite static build).
- **Database:** SQLite at `/tmp/ecoassist.db` on Render Free. This is intentionally temporary and is suitable only for a demo.

## Important SQLite limitation on the free plan

Render Free web services have an ephemeral filesystem. SQLite works, but its database file is lost when the service spins down, restarts, or redeploys. Render Free services also spin down after 15 minutes without inbound traffic and can take about a minute to wake. A persistent disk requires paid compute. Do not use this free SQLite setup for important or production conversation history.

## 1. Deploy the backend on Render

1. Push/merge this deployment branch to the repository's `main` branch.
2. In Render, choose **New → Blueprint** and connect `Siddartha070307/EcoAssist-AI`.
3. Render reads the root `render.yaml` and creates the `ecoassist-backend` web service.
4. Wait for the first deploy. The health endpoint should return `{"status":"ok"}` at `https://YOUR-RENDER-SERVICE.onrender.com/health`.

The Blueprint sets:

- `MOCK_MODE=true` for the first smoke test.
- `DB_PATH=/tmp/ecoassist.db` for temporary SQLite storage.
- `CORS_ORIGINS` to localhost until the Vercel URL is known.

After the first smoke test, add provider settings in Render → Environment. Set `MOCK_MODE=false` and configure the provider variables you intend to use:

- `PRIMARY_API_URL`, `PRIMARY_API_KEY`, `PRIMARY_MODEL`
- `FALLBACK_API_URL`, `FALLBACK_API_KEY`, `FALLBACK_MODEL`

Keep API keys only in Render's environment settings. Never commit them or expose them through a `VITE_*` variable.

## 2. Deploy the frontend on Vercel

1. Import the same GitHub repository into Vercel.
2. Set **Root Directory** to `frontend`.
3. Keep the detected Vite framework and default build settings (`npm run build`, output `dist`).
4. Add this environment variable in Vercel:

   `VITE_API_URL=https://YOUR-RENDER-SERVICE.onrender.com`

5. Deploy the frontend and copy its production domain, e.g. `https://YOUR-PROJECT.vercel.app`.

Vite environment variables are embedded at build time. If you change `VITE_API_URL`, trigger a new Vercel deployment.

## 3. Allow the Vercel domain through CORS

In Render → `ecoassist-backend` → Environment, set:

```text
CORS_ORIGINS=https://YOUR-PROJECT.vercel.app
```

If you use both a Vercel production domain and a custom domain, separate them with commas. Do not add a trailing slash. Save changes and let Render redeploy/restart.

## 4. Smoke-test the full application

1. Open the Render `/health` URL and confirm `{"status":"ok"}`.
2. Open the Vercel frontend.
3. Send a sustainability question and confirm a response is returned.
4. Refresh the page and test the history drawer. It should work while the current Render instance and its temporary SQLite file remain alive.
5. Test Telugu and Hindi responses and voice features in a supported browser.

## Free-tier behavior to expect

- Render may take about a minute to wake after 15 minutes of inactivity.
- Chat history can disappear after spin-down, restart, or redeploy because `/tmp` is not persistent.
- The frontend is static on Vercel; the API remains on Render.
- No Vercel multi-service configuration or internal service binding is needed.

For durable SQLite history, upgrade the Render backend to a paid plan and attach a persistent disk mounted at `/var/data`, then set `DB_PATH=/var/data/ecoassist.db`. Alternatively, migrate to a durable hosted database.

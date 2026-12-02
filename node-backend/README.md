# Node API proxy

This TypeScript/Express service proxies the existing Python API; it does not
provide mock data or replace the Python model and data pipeline.

1. Copy `.env.example` to `.env` and set `PYTHON_API_URL` and `CORS_ORIGIN`.
2. Start the Python API on the configured URL.
3. Run `npm install`, `npm run build`, then `npm start`.

The Node server listens on `http://127.0.0.1:3000` by default. `/api/health`
is public; data endpoints require the Python-issued `dashboard_session` cookie.
`POST /api/login` and `POST /api/logout` proxy session creation and revocation,
including the upstream `Set-Cookie` header. The proxy also validates history
limits and the 12-row prediction/forecast request format before forwarding.

Available API endpoints: `/api/dashboard`, `/api/observations`,
`/api/forecast` (GET and POST), `/api/history`, `/api/evaluations`,
`/api/predictions`, `/api/model-comparison`, `/api/multi-step`,
`/api/health`, and `/api/predict`.

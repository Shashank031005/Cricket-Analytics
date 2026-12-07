# Frontend

React 18 + Vite + JavaScript + Plotly. `cd frontend && npm install && npm run dev` (needs the API on port 8000; Vite proxies `/api`).

Pages (`src/pages`): Overview, Analytics, Comparison, Prediction Studio, Chase Success (7 sub-tabs), Algorithm Lab (7 sections), Data & Methodology.
Shared: `components/Chart.jsx` (Plotly), `components/ui.jsx`, `services/api.js`, `hooks/useApi.js`.

Status: not executed in the build environment (no npm network). Every file parses with esbuild and `tests/test_frontend_contract.py` verifies that all keys the pages read exist in real backend output.
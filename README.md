# Cricket Analytics and Data Mining

Multi-format cricket analytics platform (Test, IPL, ODI, ODI World Cup, T20I, T20 World Cup) with a dedicated Chase Success module, Prediction Studio, FastAPI backend, React frontend, and a PySpark-backed mining pipeline.

## Setup (Windows PowerShell)

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
# Java 17 is required by the pinned Spark 3.5.3 dependency.
# Raw datasets are included under datasets/.
python scripts/run_pipeline.py
python -m unittest discover -s tests -t . -v
uvicorn backend.main:app --port 8000
# In another terminal:
cd frontend
npm install
npm run dev
```

For Linux/macOS, use `source .venv/bin/activate`, `cp .env.example .env`, and the same Python commands.

## Pipeline

`python scripts/run_pipeline.py` executes steps in dependency order:

1. Raw ingestion and integrity verification
2. Cleaning and integration
3. Analytics tables and feature generation
4. Exploratory analysis
5. Chase-state and transaction construction
6. **PySpark mining:** Spark MLlib FP-Growth and match-wise grouped Spark ML classification
7. Classification, regression, and clustering experiment modules

Optional extended research runners:

```bash
python scripts/run_pipeline.py --extended
python scripts/run_pipeline.py --python-fim  # optional legacy/custom Python FIM benchmark
python scripts/run_pipeline.py clustering    # run only the matching step
```

The backend does not start expensive jobs during import or server startup. Trigger a run explicitly through `POST /api/pipeline/run`; check `GET /api/pipeline/status`. Logs are written to `outputs/logs/pipeline_api.log`.

The run generates data artifacts, models, statistics, visualizations, and experiment results under the project's generated directories. These are not prepopulated in this cleaned source package; generate them locally by running the pipeline. The report template intentionally contains no fabricated results.

## Frontend and API

- Backend: `uvicorn backend.main:app --port 8000` (API docs at `/docs`)
- Frontend: `cd frontend && npm install && npm run dev` (usually `http://localhost:5173`)
- PySpark API-backed FPGrowth is the default option in the Algorithm Lab; the course implementations remain selectable for comparisons.

## Repository layout

`config/` registries and settings · `datasets/` raw sources · `src/` ingestion, preprocessing, analytics, mining, chase-success, prediction, and Spark components · `scripts/` runnable steps · `backend/` API · `frontend/` UI · `tests/` checks · `documentation/` methodology/setup notes.

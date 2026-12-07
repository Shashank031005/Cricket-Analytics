# Architecture

```
datasets/ (raw, read-only)  ->  src/ingestion (explicit registry, loaders)  ->  src/preprocessing + src/validation (cleaning, entity resolution, integration)
   -> data/processed, data/mappings -> src/analytics (EDA) + src/feature_engineering -> data/features, data/transactions
   -> src/mining (frequent_itemsets, classification, regression, clustering, evolutionary, lcs) -> experiments/
   -> src/chase_success (states, statistics, models, similarity, predictor) -> models/chase_success
   -> src/prediction (Prediction Studio) -> models/prediction
   -> backend/services (thin, reads saved outputs; a few live runs) -> backend/routes (FastAPI) -> frontend (React)
   src/big_data: PySpark versions of ingestion/cleaning/features/analysis (not executed in the build environment)
```
Heavy analytics live in `src/`; the backend only reads saved results and runs small live demonstrations (itemset mining, clustering, GA).
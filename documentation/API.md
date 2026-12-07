# API (FastAPI, prefix /api)

| Group | Endpoints |
|---|---|
| /datasets | GET `` inventory, `/quality`, `/overview`, `/mappings`, `/methodology` |
| /analytics | GET `/formats`, `/{format}/{section}?season_from&season_to` |
| /players | GET `/search`, GET `/trend`, POST `/compare` |
| /teams | GET `/list`, GET `/formats`, POST `/compare` |
| /venues | GET ``, POST `/compare` |
| /mining | GET `/sets`, `/results`; POST `/run` |
| /classification, /regression, /clustering | GET ``, GET `/{task}`; POST `/clustering/run` |
| /optimization | GET `/results`; POST `/run` |
| /lcs | GET `/results` |
| /prediction | GET `/catalogue`; POST `/predict` |
| /chase | GET `/formats`, `/{fmt}/stats`, `/{fmt}/impact`, `/{fmt}/comparison`, `/{fmt}/model`, `/{fmt}/examples`, `/{fmt}/trajectory/{id}`; POST `/predict`, `/situation`, `/similar` |
| /experiments | GET `` |

Errors: 400 bad request, 404 result not generated, 422 invalid chase state (list of reasons).
Interactive docs at `/docs` once the server runs.
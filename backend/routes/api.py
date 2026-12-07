from functools import wraps

from fastapi import APIRouter, HTTPException, Query

from backend.schemas import models as M
from config.experiment_registry import FIXED, INDEX
from backend.services import analytics_service as A
from backend.services import chase_service as CH
from backend.services import compare_service as C
from backend.services import datasets_service as D
from backend.services import lab_service as L
from backend.services import prediction_service as PS
from backend.services import pipeline_service as PIPE
from backend.services.common import BadRequest, NotFound, S
from src.chase_success.predictor import InvalidState


def guarded(fn):
    @wraps(fn)
    def inner(*a, **kw):
        try:
            return fn(*a, **kw)
        except NotFound as exc:
            raise HTTPException(404, str(exc))
        except BadRequest as exc:
            raise HTTPException(400, str(exc))
        except InvalidState as exc:
            raise HTTPException(422, {"errors": exc.errors})
        except FileNotFoundError as exc:
            raise HTTPException(404, str(exc))
    return inner


def router(prefix):
    return APIRouter(prefix=prefix)


datasets = router("/datasets")
datasets.get("")(guarded(D.inventory))
datasets.get("/quality")(guarded(D.quality))
datasets.get("/overview")(guarded(D.overview))
datasets.get("/mappings")(guarded(D.mappings))
datasets.get("/methodology")(guarded(D.methodology))

analytics = router("/analytics")
analytics.get("/formats")(guarded(A.formats))


@analytics.get("/{fmt}/{name}")
@guarded
def analytics_section(fmt: str, name: str, season_from: int = None, season_to: int = None):
    return A.section(fmt, name, season_from, season_to)


players = router("/players")


@players.get("/search")
@guarded
def players_search(format: str, q: str = Query(min_length=2)):
    return C.search_players(format, q)


@players.post("/compare")
@guarded
def players_compare(req: M.CompareRequest):
    return C.compare_players(req.names, req.format)


@players.get("/trend")
@guarded
def players_trend(format: str, name: str):
    return C.player_trend(name, format)


teams = router("/teams")


@teams.get("/list")
@guarded
def teams_list(format: str):
    return C.team_list(format)


@teams.post("/compare")
@guarded
def teams_compare(req: M.CompareRequest):
    return C.compare_teams(req.names, req.format)


@teams.get("/formats")
@guarded
def formats_compare():
    return C.format_comparison()


venues = router("/venues")


@venues.get("")
@guarded
def venues_list(format: str = None):
    return C.venue_list(format)


@venues.post("/compare")
@guarded
def venues_compare(ids: list[str], format: str = None):
    return C.venue_compare(ids, format)


mining = router("/mining")
mining.get("/sets")(guarded(L.fim_sets))
mining.get("/results")(guarded(L.fim_results))
mining.get("/spark")(guarded(L.spark_results))


@mining.post("/run")
@guarded
def mining_run(req: M.FimRequest):
    return L.fim_run(req.transaction_set, req.algorithm, req.min_support, req.min_confidence)


def saved_router(prefix, kind):
    r = router(prefix)

    @r.get("")
    @guarded
    def listing():
        return L.saved(kind)

    @r.get("/{name}")
    @guarded
    def item(name: str):
        return L.saved(kind, name)

    return r


classification = saved_router("/classification", "classification")
regression = saved_router("/regression", "regression")
clustering = saved_router("/clustering", "clustering")


@clustering.post("/run")
@guarded
def clustering_run(req: M.ClusterRequest):
    return L.cluster_run(req.entity, req.algorithm, req.k)


optimization = router("/optimization")
optimization.get("/results")(guarded(L.ga_results))


@optimization.post("/run")
@guarded
def ga_run(req: M.GaRequest):
    return L.ga_run(req.generations, req.population, req.crossover, req.mutation, req.seed)


lcs = router("/lcs")
lcs.get("/results")(guarded(L.lcs_results))

prediction = router("/prediction")
prediction.get("/catalogue")(guarded(PS.catalogue))


@prediction.post("/predict")
@guarded
def prediction_predict(req: M.PredictRequest):
    return PS.predict(req.task, req.dataset, req.model, req.inputs)


chase = router("/chase")
chase.get("/formats")(guarded(CH.formats))


@chase.get("/{fmt}/stats")
@guarded
def chase_stats(fmt: str):
    return CH.stats(fmt)


@chase.get("/{fmt}/impact")
@guarded
def chase_impact(fmt: str):
    return CH.impact(fmt)


@chase.get("/{fmt}/comparison")
@guarded
def chase_comparison(fmt: str):
    return CH.comparison(fmt)


@chase.get("/{fmt}/model")
@guarded
def chase_model(fmt: str):
    return CH.model_info(fmt)


@chase.post("/predict")
@guarded
def chase_predict(req: M.ChaseRequest):
    return CH.predict(req.format, target=req.target, runs_scored=req.runs_scored, wickets_lost=req.wickets_lost, overs=req.overs,
                      balls=req.balls, chasing_team=req.chasing_team, bowling_team=req.bowling_team, venue=req.venue)


@chase.post("/situation")
@guarded
def chase_situation(req: M.SituationRequest):
    return CH.situation(req.format, req.target, req.runs_scored, req.wickets_lost, req.balls_elapsed)


@chase.get("/{fmt}/examples")
@guarded
def chase_examples(fmt: str, team: str = None, outcome: str = None):
    return CH.examples(fmt, team, outcome)


@chase.get("/{fmt}/trajectory/{match_id}")
@guarded
def chase_trajectory(fmt: str, match_id: str):
    return CH.trajectory(fmt, match_id)


@chase.post("/similar")
@guarded
def chase_similar(req: M.ChaseRequest):
    return CH.similar_states(req.format, req.target, req.runs_scored, req.wickets_lost, req.overs, req.balls)


pipeline = router("/pipeline")

@pipeline.get("/status")
@guarded
def pipeline_status():
    return PIPE.status()

@pipeline.post("/run")
@guarded
def pipeline_start(extended: bool = False, python_fim: bool = False):
    return PIPE.start(extended=extended, python_fim=python_fim)

experiments = router("/experiments")


@experiments.get("")
@guarded
def experiments_index():
    names = [f"{kind}/{n}.json" for kind, items in INDEX.items() for n in items] + FIXED
    return [{"path": n, "bytes": (S.experiments_dir / n).stat().st_size} for n in names if (S.experiments_dir / n).is_file()]


ALL = [datasets, analytics, players, teams, venues, mining, classification, regression, clustering, optimization, lcs, prediction, chase, pipeline, experiments]

from typing import Optional

from pydantic import BaseModel, Field


class ChaseRequest(BaseModel):
    format: str
    target: int = Field(ge=1)
    runs_scored: int
    wickets_lost: int
    overs: Optional[float] = None
    balls: Optional[int] = None
    chasing_team: Optional[str] = None
    bowling_team: Optional[str] = None
    venue: Optional[str] = None


class SituationRequest(BaseModel):
    format: str
    target: int
    runs_scored: int
    wickets_lost: int
    balls_elapsed: int


class FimRequest(BaseModel):
    transaction_set: str
    algorithm: str
    min_support: float = 0.05
    min_confidence: float = 0.6


class ClusterRequest(BaseModel):
    entity: str
    algorithm: str = "kmeans"
    k: int = 3


class GaRequest(BaseModel):
    generations: int = 40
    population: int = 60
    crossover: float = 0.9
    mutation: Optional[float] = None
    seed: int = 1


class PredictRequest(BaseModel):
    task: str
    dataset: str
    model: str
    inputs: dict


class CompareRequest(BaseModel):
    names: list[str]
    format: str

"""Request / response contracts. Validation rejects malformed or physically impossible inputs with a 422
before they reach the model; *plausible but shifted* inputs are accepted and watched by the drift monitor."""
from typing import List

from pydantic import BaseModel, ConfigDict, Field


class HouseFeatures(BaseModel):
    model_config = ConfigDict(extra="forbid")  # a misspelled field is an error, not a silent default

    MedInc: float = Field(..., ge=0, le=50, allow_inf_nan=False, description="Median income in block group, $10k")
    HouseAge: float = Field(..., ge=0, le=120, allow_inf_nan=False, description="Median house age, years")
    AveRooms: float = Field(..., ge=0, le=500, allow_inf_nan=False, description="Average rooms per household")
    AveBedrms: float = Field(..., ge=0, le=100, allow_inf_nan=False, description="Average bedrooms per household")
    Population: float = Field(..., ge=0, le=200_000, allow_inf_nan=False, description="Block group population")
    AveOccup: float = Field(..., ge=0, le=2000, allow_inf_nan=False, description="Average household members")
    Latitude: float = Field(..., ge=30, le=45, allow_inf_nan=False)
    Longitude: float = Field(..., ge=-128, le=-110, allow_inf_nan=False)


class PredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    instances: List[HouseFeatures] = Field(..., min_length=1)


class PredictResponse(BaseModel):
    model_version: str
    predictions: List[float] = Field(..., description="Median house value, units of $100k")
    request_id: str
    latency_ms: float


class DriftFeatureReport(BaseModel):
    psi: float
    ks_statistic: float
    ks_pvalue: float
    drifted: bool


class DriftReport(BaseModel):
    status: str  # "insufficient_data" | "ok" | "drift"
    window_size: int
    psi_threshold: float
    drifted_features: List[str]
    features: dict
    prediction: dict

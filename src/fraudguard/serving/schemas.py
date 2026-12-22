"""Pydantic request/response models for the scoring API."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

TxnType = Literal["PAYMENT", "TRANSFER", "CASH_OUT", "DEBIT", "CASH_IN"]


class Transaction(BaseModel):
    step: int = Field(ge=1, description="Hour-like time step in the simulation")
    type: TxnType
    amount: float = Field(ge=0)
    nameOrig: str
    oldbalanceOrg: float = Field(ge=0)
    newbalanceOrig: float = Field(ge=0)
    nameDest: str
    oldbalanceDest: float = Field(ge=0)
    newbalanceDest: float = Field(ge=0)

    model_config = {
        "json_schema_extra": {
            "example": {
                "step": 120,
                "type": "TRANSFER",
                "amount": 4500.0,
                "nameOrig": "C0001234",
                "oldbalanceOrg": 4600.0,
                "newbalanceOrig": 0.0,
                "nameDest": "M0000123",
                "oldbalanceDest": 200.0,
                "newbalanceDest": 4700.0,
            }
        }
    }


class Reason(BaseModel):
    feature: str
    attribution: float
    method: str


class ScoreResponse(BaseModel):
    score: float
    decision: Literal["fraud", "legit"]
    threshold: float
    model_trained_at: str | None = None
    model_kind: str | None = None
    reasons: list[Reason] | None = None
    prediction_id: str | None = None


class LabelRequest(BaseModel):
    prediction_id: str
    actual: Literal[0, 1]


class LabelResponse(BaseModel):
    prediction_id: str
    actual: Literal[0, 1]
    labeled_at: str


class BatchScoreRequest(BaseModel):
    transactions: list[Transaction]


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_path: str

"""
FastAPI REST Service for SurvivorshipTwin.

Provides:
  - POST /predict          — single patient inference
  - POST /predict/batch    — cohort batch inference
  - POST /explain          — explainability report
  - GET  /health           — readiness probe
  - GET  /model/info       — model metadata

Request and response models use Pydantic for full validation.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any, Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════════
# Request / Response Schemas
# ═══════════════════════════════════════════════════════════════════

class DiseaseRequest(BaseModel):
    stage_numeric: Optional[int] = None
    grade: Optional[int] = None
    tumor_size_mm: Optional[float] = None
    nodes_positive: Optional[int] = None
    nodes_examined: Optional[int] = None
    ki67_percent: Optional[float] = None
    er_status: Optional[str] = None
    pr_status: Optional[str] = None
    her2_status: Optional[str] = None
    subtype: Optional[str] = None
    genomic_risk_score: Optional[float] = None

class TreatmentRequest(BaseModel):
    had_surgery: Optional[bool] = None
    had_chemotherapy: Optional[bool] = None
    had_radiation: Optional[bool] = None
    had_endocrine_therapy: Optional[bool] = None
    had_targeted_therapy: Optional[bool] = None
    had_immunotherapy: Optional[bool] = None
    total_treatment_days: Optional[int] = None
    chemo_cycles: Optional[int] = None
    radiation_fractions: Optional[int] = None
    radiation_dose_gy: Optional[float] = None
    anthracycline_cumulative_mg_m2: Optional[float] = None
    taxane_exposure: Optional[bool] = None
    trastuzumab_exposure: Optional[bool] = None

class ExperienceRequest(BaseModel):
    adl_score: Optional[float] = None
    iadl_score: Optional[float] = None
    social_support_score: Optional[float] = None
    work_status_employed: Optional[bool] = None
    financial_toxicity_score: Optional[float] = None

class PatientRequest(BaseModel):
    patient_id: str
    cohort_source: str = "api"
    age_at_diagnosis: Optional[int] = None
    disease: Optional[DiseaseRequest] = None
    treatment: Optional[TreatmentRequest] = None
    experience: Optional[ExperienceRequest] = None

class BatchRequest(BaseModel):
    patients: list[PatientRequest]

class SurvivalResponse(BaseModel):
    horizons_days: list[int]
    composite_survival: list[float]
    subtype_survival: dict[str, list[float]]
    uncertainty: list[float]
    risk_tier: str

class LateEffectResponse(BaseModel):
    domain: str
    predicted_grade: int
    grade_probabilities: list[float]

class QoLResponse(BaseModel):
    domain: str
    values: list[float]
    uncertainty: list[float]
    slope_per_year: float

class FunctionalResponse(BaseModel):
    adl_capacity: float
    return_to_work_probability: float
    financial_toxicity: float
    predicted_employment: str

class CarePlanPriority(BaseModel):
    priority: str
    probability: float
    activated: bool

class PredictionResponse(BaseModel):
    patient_id: str
    model_version: str
    recurrence: SurvivalResponse
    late_effects: list[LateEffectResponse]
    qol_trajectories: list[QoLResponse]
    functional: FunctionalResponse
    care_plan_priorities: list[CarePlanPriority]
    subspace_norms: Optional[dict[str, float]] = None
    inference_ms: float = 0.0

class BatchResponse(BaseModel):
    predictions: list[PredictionResponse]
    total_ms: float

class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    device: str

class ModelInfoResponse(BaseModel):
    version: str
    num_parameters: int
    num_subspaces: int
    prediction_heads: list[str]
    device: str

class SubspaceContributionResponse(BaseModel):
    subspace_name: str
    norm: float
    contribution_to_recurrence: float
    contribution_to_qol: float
    contribution_to_functional: float

class ExplainResponse(BaseModel):
    patient_id: str
    subspace_contributions: list[SubspaceContributionResponse]
    sensitivity: Optional[dict[str, float]] = None


# ═══════════════════════════════════════════════════════════════════
# App Factory
# ═══════════════════════════════════════════════════════════════════

def create_api(
    checkpoint_path: str | Path | None = None,
    device: str | None = None,
) -> FastAPI:
    """
    Create a FastAPI application wrapping the TwinInferenceEngine.
    """
    app = FastAPI(
        title="SurvivorshipTwin API",
        version="0.1.0",
        description="Post-treatment cancer digital twin prediction service — 36 module endpoints + model inference",
    )

    # CORS — allow web app and Chrome extension
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # ── Mount comprehensive domain routes ──
    from survivorship_twin.api.routes import build_all_routes
    app.include_router(build_all_routes())

    # ── Mount static web app if available ──
    import os
    webapp_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "webapp", "static")
    if os.path.isdir(webapp_dir):
        app.mount("/app", StaticFiles(directory=webapp_dir, html=True), name="webapp")

    # State container
    state: dict[str, Any] = {"engine": None, "device": device or "cpu"}

    @app.on_event("startup")
    async def _load_model():
        if checkpoint_path is None:
            logger.warning("No checkpoint specified — running in demo mode")
            return
        from survivorship_twin.inference import TwinInferenceEngine
        state["engine"] = TwinInferenceEngine(
            checkpoint_path, device=state["device"]
        )
        logger.info("Model loaded for API serving")

    def _require_engine():
        if state["engine"] is None:
            raise HTTPException(503, "Model not loaded")
        return state["engine"]

    # ── Health ──
    @app.get("/health", response_model=HealthResponse)
    async def health():
        return HealthResponse(
            status="ok",
            model_loaded=state["engine"] is not None,
            device=state["device"],
        )

    # ── Model Info ──
    @app.get("/model/info", response_model=ModelInfoResponse)
    async def model_info():
        engine = _require_engine()
        m = engine.model
        return ModelInfoResponse(
            version=getattr(m, "version", "0.1.0"),
            num_parameters=sum(p.numel() for p in m.parameters()),
            num_subspaces=m.world_model.num_subspaces,
            prediction_heads=["recurrence", "late_effects", "qol", "functional", "care_plan"],
            device=str(engine.device),
        )

    # ── Single Predict ──
    @app.post("/predict", response_model=PredictionResponse)
    async def predict(req: PatientRequest):
        engine = _require_engine()
        t0 = time.perf_counter()
        result = engine.predict(req.model_dump())
        elapsed_ms = (time.perf_counter() - t0) * 1000

        return PredictionResponse(
            patient_id=result.patient_id,
            model_version=result.model_version,
            recurrence=SurvivalResponse(
                horizons_days=result.recurrence.horizons_days,
                composite_survival=result.recurrence.composite_survival,
                subtype_survival=result.recurrence.subtype_survival,
                uncertainty=result.recurrence.uncertainty,
                risk_tier=result.recurrence.risk_tier,
            ),
            late_effects=[
                LateEffectResponse(
                    domain=le.domain,
                    predicted_grade=le.predicted_grade,
                    grade_probabilities=le.grade_probabilities,
                ) for le in result.late_effects
            ],
            qol_trajectories=[
                QoLResponse(
                    domain=q.domain,
                    values=q.values,
                    uncertainty=q.uncertainty,
                    slope_per_year=q.slope_per_year,
                ) for q in result.qol_trajectories
            ],
            functional=FunctionalResponse(
                adl_capacity=result.functional.adl_capacity,
                return_to_work_probability=result.functional.return_to_work_probability,
                financial_toxicity=result.functional.financial_toxicity,
                predicted_employment=result.functional.predicted_employment,
            ),
            care_plan_priorities=[
                CarePlanPriority(**cp) for cp in result.care_plan_priorities
            ],
            subspace_norms=result.subspace_norms,
            inference_ms=round(elapsed_ms, 2),
        )

    # ── Batch Predict ──
    @app.post("/predict/batch", response_model=BatchResponse)
    async def predict_batch(req: BatchRequest):
        engine = _require_engine()
        t0 = time.perf_counter()
        records = [p.model_dump() for p in req.patients]
        results = engine.predict_batch(records)
        total_ms = (time.perf_counter() - t0) * 1000

        predictions = []
        for result in results:
            predictions.append(PredictionResponse(
                patient_id=result.patient_id,
                model_version=result.model_version,
                recurrence=SurvivalResponse(
                    horizons_days=result.recurrence.horizons_days,
                    composite_survival=result.recurrence.composite_survival,
                    subtype_survival=result.recurrence.subtype_survival,
                    uncertainty=result.recurrence.uncertainty,
                    risk_tier=result.recurrence.risk_tier,
                ),
                late_effects=[
                    LateEffectResponse(
                        domain=le.domain,
                        predicted_grade=le.predicted_grade,
                        grade_probabilities=le.grade_probabilities,
                    ) for le in result.late_effects
                ],
                qol_trajectories=[
                    QoLResponse(
                        domain=q.domain,
                        values=q.values,
                        uncertainty=q.uncertainty,
                        slope_per_year=q.slope_per_year,
                    ) for q in result.qol_trajectories
                ],
                functional=FunctionalResponse(
                    adl_capacity=result.functional.adl_capacity,
                    return_to_work_probability=result.functional.return_to_work_probability,
                    financial_toxicity=result.functional.financial_toxicity,
                    predicted_employment=result.functional.predicted_employment,
                ),
                care_plan_priorities=[
                    CarePlanPriority(**cp) for cp in result.care_plan_priorities
                ],
                subspace_norms=result.subspace_norms,
            ))

        return BatchResponse(predictions=predictions, total_ms=round(total_ms, 2))

    # ── Explainability ──
    @app.post("/explain", response_model=ExplainResponse)
    async def explain(req: PatientRequest):
        engine = _require_engine()
        from survivorship_twin.inference.pipeline import _record_to_tensors
        from survivorship_twin.explainability import (
            SubspaceAnalyser,
            SensitivityAnalyser,
        )

        tensors = _record_to_tensors(req.model_dump(), device=str(engine.device))
        sub_analyser = SubspaceAnalyser(engine.model)
        contribs = sub_analyser.compute_contributions(tensors)
        sens_analyser = SensitivityAnalyser(engine.model)
        sens = sens_analyser.analyse(tensors)

        return ExplainResponse(
            patient_id=req.patient_id,
            subspace_contributions=[
                SubspaceContributionResponse(
                    subspace_name=c.subspace_name,
                    norm=c.norm,
                    contribution_to_recurrence=c.contribution_to_recurrence,
                    contribution_to_qol=c.contribution_to_qol,
                    contribution_to_functional=c.contribution_to_functional,
                ) for c in contribs
            ],
            sensitivity=sens,
        )

    return app

"""
Patient Inference Pipeline.

End-to-end orchestrator for running a trained SurvivorshipTwin on a single
patient or a batch.  Handles:
  - Checkpoint loading and model reconstruction
  - SurvivorRecord → tensor conversion via the tensoriser
  - Forward pass through the full twin
  - Post-processing: survival curves, grade labels, QoL trajectories, care plan
  - Structured output for UI / API consumption
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch

from survivorship_twin.datasets.schema import SurvivorRecord
from survivorship_twin.models.twin import SurvivorshipTwinModel

logger = logging.getLogger(__name__)


# ─── Structured Output ─────────────────────────────────────────────

@dataclass
class SurvivalPrediction:
    """Recurrence risk prediction at discrete horizons."""
    horizons_days: list[int]
    composite_survival: list[float]
    subtype_survival: dict[str, list[float]]  # local/regional/distant → S(t)
    uncertainty: list[float]
    risk_tier: str  # low / intermediate / high

@dataclass
class LateEffectPrediction:
    domain: str
    predicted_grade: int
    grade_probabilities: list[float]

@dataclass
class QoLPrediction:
    domain: str
    values: list[float]           # T-scores at each horizon
    uncertainty: list[float]
    slope_per_year: float         # estimated annual change

@dataclass
class FunctionalPrediction:
    adl_capacity: float
    return_to_work_probability: float
    financial_toxicity: float
    predicted_employment: str

@dataclass
class TwinPredictionResult:
    """Complete structured output from one patient inference."""
    patient_id: str
    model_version: str

    recurrence: SurvivalPrediction
    late_effects: list[LateEffectPrediction]
    qol_trajectories: list[QoLPrediction]
    functional: FunctionalPrediction
    care_plan_priorities: list[dict[str, Any]]

    # Raw embeddings for downstream analysis
    z0_embedding: Optional[list[float]] = None
    z_final_embedding: Optional[list[float]] = None

    # Subspace decomposition
    subspace_norms: Optional[dict[str, float]] = None


# ─── Checkpoint Management ──────────────────────────────────────────

def load_twin_from_checkpoint(
    checkpoint_path: str | Path,
    device: str = "cpu",
    **model_kwargs,
) -> SurvivorshipTwinModel:
    """
    Reconstruct a SurvivorshipTwinModel from a training checkpoint.
    """
    ckpt = torch.load(str(checkpoint_path), map_location=device, weights_only=False)

    # If checkpoint contains model config, use it
    config = ckpt.get("model_config", {})
    config.update(model_kwargs)

    model = SurvivorshipTwinModel(**config)

    # Load state dict — handle EMA weights if present
    if "ema_state_dict" in ckpt:
        logger.info("Loading EMA weights for inference")
        model.load_state_dict(ckpt["ema_state_dict"], strict=False)
    elif "model_state_dict" in ckpt:
        model.load_state_dict(ckpt["model_state_dict"], strict=False)
    elif "state_dict" in ckpt:
        model.load_state_dict(ckpt["state_dict"], strict=False)
    else:
        # Assume checkpoint IS the state dict
        model.load_state_dict(ckpt, strict=False)

    model.to(device)
    model.eval()
    logger.info(f"Model loaded from {checkpoint_path} on {device}")
    return model


# ─── Tensoriser Bridge ──────────────────────────────────────────────

def _record_to_tensors(
    record: SurvivorRecord | dict,
    device: str = "cpu",
) -> dict[str, torch.Tensor]:
    """
    Convert a SurvivorRecord (or JSON dict) into model input tensors.
    Simplified single-patient version of SurvivorTensorizer.
    """
    if isinstance(record, dict):
        record = SurvivorRecord(**record)

    tensors: dict[str, torch.Tensor] = {}

    # Disease features
    disease_vec = _encode_disease(record)
    tensors["disease_features"] = torch.tensor(disease_vec, dtype=torch.float32, device=device).unsqueeze(0)

    # Treatment summary
    treatment_vec = _encode_treatment_summary(record)
    tensors["treatment_summary"] = torch.tensor(treatment_vec, dtype=torch.float32, device=device).unsqueeze(0)

    # Treatment timeline
    if record.treatment and record.treatment.events:
        tl = _encode_treatment_timeline(record)
        tensors["treatment_timeline"] = torch.tensor(tl, dtype=torch.float32, device=device).unsqueeze(0)

    # Experience summary
    if record.experience:
        exp_vec = _encode_experience_summary(record)
        tensors["experience_summary"] = torch.tensor(exp_vec, dtype=torch.float32, device=device).unsqueeze(0)

    # Experience timeline (PRO scores)
    if record.experience and record.experience.pro_measurements:
        pro_tl = _encode_pro_timeline(record)
        tensors["experience_timeline"] = torch.tensor(pro_tl, dtype=torch.float32, device=device).unsqueeze(0)

    return tensors


def _encode_disease(record: SurvivorRecord) -> list[float]:
    """Encode disease state into a fixed-length vector."""
    vec = [0.0] * 48
    ds = record.disease
    if ds is None:
        return vec

    vec[0] = float(ds.stage_numeric or 0) / 4.0
    vec[1] = float(ds.grade or 0) / 3.0
    vec[2] = float(ds.tumor_size_mm or 0) / 100.0
    vec[3] = float(ds.nodes_positive or 0) / 30.0
    vec[4] = float(ds.nodes_examined or 0) / 40.0
    vec[5] = float(ds.ki67_percent or 0) / 100.0

    # ER/PR/HER2 status
    er = ds.er_status
    vec[6] = 1.0 if er == "positive" else (0.0 if er == "negative" else 0.5)
    pr = ds.pr_status
    vec[7] = 1.0 if pr == "positive" else (0.0 if pr == "negative" else 0.5)
    her2 = ds.her2_status
    vec[8] = 1.0 if her2 == "positive" else (0.0 if her2 == "negative" else 0.5)

    # Subtype one-hot
    subtypes = ["luminal_a", "luminal_b", "her2_enriched", "triple_negative", "normal_like"]
    if ds.subtype and ds.subtype.value in subtypes:
        idx = subtypes.index(ds.subtype.value)
        vec[10 + idx] = 1.0

    # Age
    age = record.age_at_diagnosis
    vec[16] = float(age or 60) / 100.0

    # Genomic risk
    vec[17] = float(ds.genomic_risk_score or 0) / 100.0

    return vec


def _encode_treatment_summary(record: SurvivorRecord) -> list[float]:
    """Encode treatment exposure as a summary vector."""
    vec = [0.0] * 36
    te = record.treatment
    if te is None:
        return vec

    vec[0] = float(te.surgery_type is not None)
    vec[1] = float(te.chemotherapy_received)
    vec[2] = float(te.radiation_received)
    vec[3] = float(te.endocrine_therapy_received)
    vec[4] = float(te.anti_her2_received)
    vec[5] = float(te.immunotherapy_received)
    vec[6] = float(te.treatment_end_day or 0) / 730.0
    # Derive counts from events list
    chemo_events = [e for e in (te.events or []) if e.modality == "chemotherapy"]
    rad_events = [e for e in (te.events or []) if e.modality == "radiation"]
    vec[7] = float(len(chemo_events)) / 12.0
    vec[8] = float(len(rad_events)) / 40.0

    return vec


def _encode_treatment_timeline(record: SurvivorRecord) -> list[list[float]]:
    """Encode treatment events as a (T, event_dim) matrix."""
    events = record.treatment.events if record.treatment else []
    timeline = []
    for ev in events[:20]:  # cap at 20 events
        row = [0.0] * 8
        row[0] = float(ev.start_day or 0) / 1825.0
        row[1] = float(ev.end_day or ev.start_day or 0) / 1825.0
        modalities = ["surgery", "chemotherapy", "radiation", "endocrine", "targeted", "immunotherapy"]
        if ev.modality and ev.modality in modalities:
            row[2 + modalities.index(ev.modality)] = 1.0
        timeline.append(row)

    # Pad to minimum length
    while len(timeline) < 2:
        timeline.append([0.0] * 8)
    return timeline


def _encode_experience_summary(record: SurvivorRecord) -> list[float]:
    """Encode survivor experience as a summary vector."""
    vec = [0.0] * 80
    exp = record.experience
    if exp is None:
        return vec

    vec[0] = float(exp.adl_score or 0)
    vec[1] = float(exp.iadl_score or 0)
    vec[2] = float(exp.social_support_score or 0) / 100.0
    vec[3] = float(exp.returned_to_work or False)
    vec[4] = float(exp.financial_toxicity_score or 0) / 100.0
    vec[5] = float(exp.has_survivorship_care_plan or False)
    vec[6] = float(exp.care_satisfaction_score or 0) / 10.0
    return vec


def _encode_pro_timeline(record: SurvivorRecord) -> list[list[float]]:
    """Encode PRO measurement history as (T, pro_dim) matrix."""
    pros = record.experience.pro_measurements if record.experience else []
    timeline = []
    for pro in pros[:30]:  # cap at 30
        row = [0.0] * 16
        row[0] = float(pro.timepoint_day or 0) / 1825.0
        row[1] = float(pro.raw_score or 0) / 100.0
        row[2] = float(pro.t_score or 50.0) / 100.0
        timeline.append(row)

    while len(timeline) < 2:
        timeline.append([0.0] * 16)
    return timeline


# ─── Post-processing ────────────────────────────────────────────────

def _risk_tier(survival_values: list[float]) -> str:
    """Classify risk tier from 5-year survival probability."""
    s5y = survival_values[-1] if survival_values else 0.9
    prob = 1.0 - s5y
    if prob < 0.10:
        return "low"
    if prob < 0.25:
        return "intermediate"
    return "high"

EMPLOYMENT_LABELS = ["employed", "retired", "unemployed", "disabled"]


def _postprocess(
    raw_outputs: dict[str, Any],
    patient_id: str,
    model: SurvivorshipTwinModel,
) -> TwinPredictionResult:
    """Convert raw model tensors to structured TwinPredictionResult."""

    # Recurrence
    rec = raw_outputs["recurrence"]
    horizons = model.recurrence_head.horizons
    subtypes = model.recurrence_head.subtypes

    comp_surv = rec["survival_composite"][0].tolist()
    subtype_surv = {
        st: rec[f"survival_{st}"][0].tolist() for st in subtypes
    }
    unc_rec = rec["uncertainty"][0].mean(dim=0).tolist()

    recurrence_pred = SurvivalPrediction(
        horizons_days=horizons,
        composite_survival=comp_surv,
        subtype_survival=subtype_surv,
        uncertainty=unc_rec,
        risk_tier=_risk_tier(comp_surv),
    )

    # Late effects
    le_preds = []
    for domain, vals in raw_outputs["late_effects"].items():
        probs = vals["probs"][0].tolist()
        grade = int(vals["predicted_grade"][0].round().item())
        le_preds.append(LateEffectPrediction(
            domain=domain,
            predicted_grade=grade,
            grade_probabilities=probs,
        ))

    # QoL trajectories
    qol_preds = []
    for domain in ["physical", "mental", "social"]:
        if domain in raw_outputs["qol"]:
            values = raw_outputs["qol"][domain][0].tolist()
            unc = raw_outputs["qol"].get(f"{domain}_uncertainty", None)
            unc_list = unc[0].tolist() if unc is not None else [0.0] * len(values)
            slope = (values[-1] - values[0]) / max(len(values) - 1, 1) if len(values) > 1 else 0.0
            qol_preds.append(QoLPrediction(
                domain=domain,
                values=values,
                uncertainty=unc_list,
                slope_per_year=slope,
            ))

    # Functional
    func = raw_outputs["functional"]
    emp_probs = func["employment_probs"][0].tolist()
    emp_idx = int(np.argmax(emp_probs))

    functional_pred = FunctionalPrediction(
        adl_capacity=func["adl_capacity"][0].item(),
        return_to_work_probability=func["return_to_work_prob"][0].item(),
        financial_toxicity=func["financial_toxicity"][0].item(),
        predicted_employment=EMPLOYMENT_LABELS[emp_idx],
    )

    # Care plan
    cp = raw_outputs["care_plan"]
    priorities = []
    probs = cp["priority_probs"][0].tolist()
    names = cp["priority_names"]
    for name, prob in zip(names, probs):
        priorities.append({
            "priority": name,
            "probability": round(prob, 4),
            "activated": prob > 0.5,
        })

    # Embeddings
    z0 = raw_outputs["embeddings"]["z0"][0].tolist()
    zf = raw_outputs["embeddings"]["z_final"][0].tolist()

    # Subspace norms
    wm = model.world_model
    z_final_t = raw_outputs["embeddings"]["z_final"][0]
    sub_norms = {}
    for name in wm.SUBSPACE_NAMES[:wm.num_subspaces]:
        sub = wm.get_subspace(z_final_t, name)
        sub_norms[name] = float(sub.norm().item())

    return TwinPredictionResult(
        patient_id=patient_id,
        model_version=getattr(model, "version", "0.1.0"),
        recurrence=recurrence_pred,
        late_effects=le_preds,
        qol_trajectories=qol_preds,
        functional=functional_pred,
        care_plan_priorities=priorities,
        z0_embedding=z0,
        z_final_embedding=zf,
        subspace_norms=sub_norms,
    )


# ═══════════════════════════════════════════════════════════════════
# Main Inference API
# ═══════════════════════════════════════════════════════════════════

class TwinInferenceEngine:
    """
    High-level inference API for the SurvivorshipTwin.

    Usage:
        engine = TwinInferenceEngine("checkpoints/best.pt")
        result = engine.predict(patient_record)
        result = engine.predict_batch(records)
    """

    def __init__(
        self,
        checkpoint_path: str | Path,
        device: str | None = None,
        time_horizons_months: list[int] | None = None,
        **model_kwargs,
    ):
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device

        self.model = load_twin_from_checkpoint(
            checkpoint_path, device=self.device, **model_kwargs
        )

        # Time evaluation grid
        horizons = time_horizons_months or [0, 3, 6, 12, 24, 36, 48, 60]
        self.t_eval = torch.tensor(
            [m * 30.44 for m in horizons],  # months → days
            dtype=torch.float32,
            device=self.device,
        )

    @torch.no_grad()
    def predict(self, record: SurvivorRecord | dict) -> TwinPredictionResult:
        """Run inference for a single patient."""
        tensors = _record_to_tensors(record, device=self.device)
        raw = self.model(time_points=self.t_eval, **tensors)

        pid = record.patient_id if isinstance(record, SurvivorRecord) else record.get("patient_id", "unknown")
        return _postprocess(raw, pid, self.model)

    @torch.no_grad()
    def predict_batch(
        self,
        records: list[SurvivorRecord | dict],
        batch_size: int = 32,
    ) -> list[TwinPredictionResult]:
        """Run inference for a cohort of patients."""
        results = []
        for i in range(0, len(records), batch_size):
            batch = records[i : i + batch_size]
            for rec in batch:
                results.append(self.predict(rec))
            logger.info(f"Predicted {min(i + batch_size, len(records))}/{len(records)}")
        return results

    def predict_with_counterfactual(
        self,
        record: SurvivorRecord | dict,
        counterfactual_treatment: dict | None = None,
    ) -> dict[str, TwinPredictionResult]:
        """
        Run factual + counterfactual inference.

        Useful for "what if this patient hadn't received chemotherapy?"
        or "what if treatment were extended?"
        """
        factual = self.predict(record)

        if counterfactual_treatment is None:
            return {"factual": factual}

        # Modify treatment in record for counterfactual
        if isinstance(record, dict):
            cf_record = dict(record)
        else:
            cf_record = record.model_dump()

        if "treatment" in cf_record and cf_record["treatment"]:
            cf_record["treatment"].update(counterfactual_treatment)
        else:
            cf_record["treatment"] = counterfactual_treatment

        counterfactual = self.predict(cf_record)
        return {
            "factual": factual,
            "counterfactual": counterfactual,
        }

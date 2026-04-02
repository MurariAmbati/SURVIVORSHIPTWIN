"""
Inference pipeline for the SurvivorshipTwin.

Public API:
    from survivorship_twin.inference import TwinInferenceEngine
    engine = TwinInferenceEngine("checkpoints/best.pt")
    result = engine.predict(patient_record)
"""

from survivorship_twin.inference.pipeline import (
    TwinInferenceEngine,
    TwinPredictionResult,
    SurvivalPrediction,
    LateEffectPrediction,
    QoLPrediction,
    FunctionalPrediction,
    load_twin_from_checkpoint,
)

__all__ = [
    "TwinInferenceEngine",
    "TwinPredictionResult",
    "SurvivalPrediction",
    "LateEffectPrediction",
    "QoLPrediction",
    "FunctionalPrediction",
    "load_twin_from_checkpoint",
]

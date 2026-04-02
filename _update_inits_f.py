"""Update Domain F __init__.py files with proper re-exports."""
from pathlib import Path

BASE = Path(r"c:\Users\murar\OneDrive\Desktop\New folder\SURVIVORSHIPTWIN\survivorship_twin")

def write_init(rel: str, doc: str, imports: list[str]):
    path = BASE / rel / "__init__.py"
    lines = [f'"""{doc}"""', "", f"from .core import ({', '.join(imports)})", "",
             f"__all__ = {imports!r}", ""]
    path.write_text("\n".join(lines), encoding="utf-8")
    print(f"  Updated {rel}/__init__.py  ({len(imports)} exports)")

write_init("cost_effectiveness",
    "Cost-effectiveness analysis, QALY/DALY estimation, budget impact.",
    ["QALYEstimator", "DALYEstimator", "MarkovCostModel",
     "TwinMicrosimulator", "ICERCalculator", "BudgetImpactAnalyser",
     "ValueOfInformationEngine"])

write_init("survival_analysis",
    "Advanced survival analysis: competing risks, cure-rate, multi-state, joint models.",
    ["CompetingRisksModel", "CureRateModel", "MultiStateModel",
     "LandmarkPredictor", "RMSTEstimator", "AFTModel",
     "TimeVaryingCoxModel", "JointModel"])

write_init("natural_language",
    "Clinical NLP: note sectioning, NER, negation, temporal relation extraction.",
    ["ClinicalNoteSectioniser", "CancerNERModel", "ConceptGrounder",
     "NegationDetector", "TemporalRelationExtractor", "PathologyStructurer",
     "ClinicalSummariser", "TextDeidentifier"])

write_init("wearables",
    "Wearable device integration: vitals, activity, sleep, cardiac monitoring.",
    ["DeviceAdapter", "VitalsStreamer", "ActivityClassifier",
     "SleepStager", "CardiacMonitor", "SymptomWearableCorrelator",
     "WearableQualityScorer", "WearableFeatureVector"])

print("Done – all Domain F __init__.py updated.")

"""Helper to update Domain C __init__.py files."""
from pathlib import Path

BASE = Path(r"c:\Users\murar\OneDrive\Desktop\New folder\SURVIVORSHIPTWIN\survivorship_twin")


def write_init(rel: str, doc: str, imports: list[str]):
    p = BASE / rel / "__init__.py"
    imp_str = ", ".join(imports)
    lines = [
        f'"""{doc}"""',
        "",
        f"from .core import {imp_str}",
        "",
        f"__all__ = {imports!r}",
        "",
    ]
    p.write_text("\n".join(lines), encoding="utf-8")
    print("OK", p)


write_init("social_determinants",
           "Social determinants of health quantification and disparity tracking.",
           ["AHCHRSNScreener", "FinancialToxicityScorer", "SocialIsolationScale",
            "SDoHRiskCalculator", "SDoHFeatureVector"])

write_init("health_equity",
           "Health equity measurement, disparity algorithms, and bias-aware analytics.",
           ["DisparityCalculator", "FairnessAuditor", "EquityAdjustedCalculator",
            "RepresentationMonitor", "HealthEquityFeatureVector"])

write_init("language_access",
           "Language access: translation, health literacy, and readability assessment.",
           ["ReadabilityCalculator", "HealthLiteracyScreener", "PlainLanguageSimplifier",
            "LanguageAccessFeatureVector"])

write_init("cultural_adaptation",
           "Cultural adaptation: belief systems, traditional medicine, communication styles.",
           ["CulturalContextAssessor", "CommunicationAdapter", "TraditionalMedicineIntegrator",
            "DietaryRestrictionMapper", "CulturalAdaptationFeatureVector"])

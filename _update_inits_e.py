"""Helper to update Domain E __init__.py files."""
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


write_init("causal",
           "Causal inference: structural causal models, ATE/CATE, counterfactuals.",
           ["StructuralCausalModel", "DAGDiscoverer", "ATEEstimator", "CATEEstimator",
            "InstrumentalVariableEngine", "CounterfactualPredictor", "MediationAnalyser",
            "CausalSensitivityAnalyser"])

write_init("temporal",
           "Temporal modelling: Neural CDEs, change-points, Hawkes processes.",
           ["NeuralCDEModel", "ChangePointDetector", "TemporalAttentionLayer",
            "HawkesProcessModel", "TemporalInterpolator", "MultiResolutionFuser",
            "ContinuousTimeSurvival"])

write_init("reinforcement",
           "Reinforcement learning: DTR agents, off-policy evaluation, batch RL.",
           ["DTRAgent", "OffPolicyEvaluator", "ConstrainedPolicyOptimiser",
            "RewardDesigner", "BatchRLPipeline", "PolicyInterpreter", "TwinSimulationEnv"])

write_init("generative",
           "Generative models: VAE, tabular diffusion, private generation, synthetic QA.",
           ["ConditionalPatientVAE", "TabularDiffusionModel", "PrivateGenerator",
            "GenerativeImputer", "CohortBalancer", "CounterfactualSynthesiser",
            "SyntheticQualityAuditor"])

write_init("transfer_learning",
           "Transfer learning: domain adaptation, few-shot, progressive unfreezing.",
           ["DomainAdapter", "FewShotFinetuner", "ProgressiveUnfreezer",
            "SubspaceAligner", "MultiSourceTransfer", "NegativeTransferDetector",
            "CurriculumTransferEngine"])

write_init("graph",
           "Graph-based models: knowledge graphs, patient similarity, GNNs.",
           ["BiomedicalKnowledgeGraph", "PatientSimilarityNetwork", "ComorbidityGNN",
            "DDIGraph", "TreatmentPathwayGraph", "OntologyEmbedder", "GraphExplainer"])

write_init("multimodal_fusion",
           "Multimodal fusion: cross-modal attention, gated fusion, MoE routing.",
           ["CrossModalAttention", "GatedFusionController", "MissingModalityHandler",
            "FusionArchitecture", "ModalityContributionAnalyser", "ContrastiveAligner",
            "ModalityMoERouter"])

write_init("uncertainty",
           "Uncertainty quantification: MC dropout, ensembles, calibration, OOD detection.",
           ["MCDropoutEstimator", "DeepEnsembleTrainer", "EvidentialHead",
            "CalibrationMetrics", "PostHocCalibrator", "SelectivePredictor", "OODDetector"])

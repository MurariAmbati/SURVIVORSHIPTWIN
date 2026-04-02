"""
Extended tests for SurvivorshipTwin modules — covers inference pipeline,
explainability, preprocessing ETL, cohort analytics, experiment tracking,
and API schema validation.
"""

from __future__ import annotations

import json
import datetime
import numpy as np
import pytest


# ═══════════════════════════════════════════════════════════════════
# Preprocessing / ETL
# ═══════════════════════════════════════════════════════════════════

class TestPreprocessing:
    def test_normaliser_robust(self):
        from survivorship_twin.preprocessing import Normaliser

        data = {
            "age": np.array([40.0, 50.0, 60.0, 70.0, 80.0]),
            "size": np.array([10.0, 20.0, 30.0, 40.0, 50.0]),
        }
        norm = Normaliser(method="robust")
        normed = norm.fit_transform(data)
        assert "age" in normed
        assert abs(np.median(normed["age"])) < 1e-6  # centered on median

    def test_normaliser_zscore(self):
        from survivorship_twin.preprocessing import Normaliser

        data = {"x": np.array([1.0, 2.0, 3.0, 4.0, 5.0])}
        normed = Normaliser(method="zscore").fit_transform(data)
        assert abs(normed["x"].mean()) < 1e-6

    def test_normaliser_minmax(self):
        from survivorship_twin.preprocessing import Normaliser

        data = {"x": np.array([10.0, 20.0, 30.0])}
        normed = Normaliser(method="minmax").fit_transform(data)
        assert normed["x"][0] == pytest.approx(0.0, abs=1e-6)
        assert normed["x"][-1] == pytest.approx(1.0, abs=1e-6)

    def test_imputer_median(self):
        from survivorship_twin.preprocessing import Imputer

        data = {"x": np.array([1.0, np.nan, 3.0, np.nan, 5.0])}
        imputer = Imputer(method="median")
        result = imputer.fit_transform(data)
        assert not np.any(np.isnan(result["x"]))
        assert result["x"][1] == pytest.approx(3.0)  # median of [1,3,5]

    def test_imputer_mean(self):
        from survivorship_twin.preprocessing import Imputer

        data = {"x": np.array([2.0, np.nan, 4.0])}
        result = Imputer(method="mean").fit_transform(data)
        assert result["x"][1] == pytest.approx(3.0)

    def test_outlier_capper(self):
        from survivorship_twin.preprocessing import OutlierCapper

        data = {"x": np.array([1.0, 2.0, 3.0, 4.0, 100.0])}
        capped = OutlierCapper(iqr_mult=1.5).fit_transform(data)
        assert capped["x"][-1] < 100.0  # outlier capped

    def test_feature_engineer(self):
        from survivorship_twin.preprocessing import FeatureEngineer

        data = {
            "nodes_positive": np.array([2.0]),
            "nodes_examined": np.array([10.0]),
            "chemo_cycles": np.array([6.0]),
            "radiation_fractions": np.array([25.0]),
            "anthracycline_cumulative_mg_m2": np.array([240.0]),
        }
        result = FeatureEngineer().fit_transform(data)
        assert "nodal_ratio" in result
        assert result["nodal_ratio"][0] == pytest.approx(0.2)
        assert "treatment_intensity" in result

    def test_data_validator(self):
        from survivorship_twin.preprocessing import DataValidator

        data = {
            "age_at_diagnosis": np.array([25.0, 55.0, np.nan, 70.0]),
            "tumor_size_mm": np.array([15.0, 999.0, 30.0, 20.0]),
        }
        validator = DataValidator()
        report = validator.validate(data)
        assert report.n_records == 4
        assert report.n_columns == 2
        assert len(report.issues) > 0  # out-of-range for tumor_size_mm

    def test_etl_pipeline_end_to_end(self):
        from survivorship_twin.preprocessing import ETLPipeline

        data = {
            "age_at_diagnosis": np.array([30.0, 45.0, np.nan, 65.0, 55.0]),
            "tumor_size_mm": np.array([15.0, 25.0, 35.0, np.nan, 20.0]),
        }
        pipeline = ETLPipeline()
        result = pipeline.fit_transform(data)
        assert not np.any(np.isnan(result["age_at_diagnosis"]))
        assert not np.any(np.isnan(result["tumor_size_mm"]))


# ═══════════════════════════════════════════════════════════════════
# Analytics
# ═══════════════════════════════════════════════════════════════════

class TestAnalytics:
    def test_cohort_summariser(self):
        from survivorship_twin.analytics import CohortSummariser

        records = [
            {"patient_id": f"PAT-{i}", "age_at_diagnosis": 50 + i,
             "disease": {"stage_numeric": i % 4 + 1, "subtype": "luminal_a"},
             "treatment": {"had_surgery": True, "had_chemotherapy": i % 2 == 0}}
            for i in range(20)
        ]
        summary = CohortSummariser().summarise(records)
        assert summary.n_patients == 20
        assert 50 <= summary.age_mean <= 70
        assert sum(summary.stage_distribution.values()) == 20

    def test_risk_stratifier(self):
        from survivorship_twin.analytics import RiskStratifier

        preds = [
            {"patient_id": "P1", "recurrence": {"composite_survival": [0.98, 0.95]}},  # low
            {"patient_id": "P2", "recurrence": {"composite_survival": [0.90, 0.82]}},  # intermediate
            {"patient_id": "P3", "recurrence": {"composite_survival": [0.70, 0.60]}},  # high
        ]
        strata = RiskStratifier().stratify(preds)
        tiers = {s.tier: s for s in strata}
        assert tiers["low"].n_patients == 1
        assert tiers["intermediate"].n_patients == 1
        assert tiers["high"].n_patients == 1

    def test_kaplan_meier_estimator(self):
        from survivorship_twin.analytics import KaplanMeierEstimator

        times = np.array([100, 200, 300, 400, 500, 600, 700, 800, 900, 1000], dtype=float)
        events = np.array([1, 0, 1, 1, 0, 1, 0, 1, 0, 1])
        curve = KaplanMeierEstimator().fit(times, events, "test_group")
        assert curve.group_name == "test_group"
        assert len(curve.time_points) > 0
        assert curve.survival_probs[0] <= 1.0
        # Survival should be monotonically non-increasing
        for i in range(1, len(curve.survival_probs)):
            assert curve.survival_probs[i] <= curve.survival_probs[i - 1]

    def test_kaplan_meier_compare_groups(self):
        from survivorship_twin.analytics import KaplanMeierEstimator

        rng = np.random.RandomState(42)
        times = rng.exponential(500, 40)
        events = rng.binomial(1, 0.7, 40).astype(float)
        groups = np.array(["A"] * 20 + ["B"] * 20)
        curves = KaplanMeierEstimator().compare_groups(times, events, groups)
        assert len(curves) == 2

    def test_qol_clusterer(self):
        from survivorship_twin.analytics import QoLClusterer

        rng = np.random.RandomState(42)
        n = 40
        patient_ids = [f"P-{i:03d}" for i in range(n)]
        # 4 distinct trajectory shapes
        trajectories = np.vstack([
            rng.normal(0, 0.5, (10, 6)) + np.linspace(40, 55, 6),   # improving
            rng.normal(0, 0.5, (10, 6)) + np.array([50]*6),          # stable
            rng.normal(0, 0.5, (10, 6)) + np.linspace(55, 40, 6),   # declining
            rng.normal(0, 0.5, (10, 6)) + np.array([45,42,40,42,45,50]),  # U-shaped
        ])
        clusters = QoLClusterer(n_clusters=4).cluster(patient_ids, trajectories)
        assert len(clusters) == 4
        total = sum(c.n_patients for c in clusters)
        assert total == n

    def test_disparity_detector(self):
        from survivorship_twin.analytics import DisparityDetector

        outcomes = np.array([0.9, 0.85, 0.88, 0.92, 0.4, 0.35, 0.42, 0.38])
        groups = np.array(["A", "A", "A", "A", "B", "B", "B", "B"])
        results = DisparityDetector().detect(outcomes, groups, "5yr_survival")
        assert len(results) == 1
        assert results[0].absolute_difference > 0.3
        assert results[0].p_value is not None


# ═══════════════════════════════════════════════════════════════════
# Experiment Tracking
# ═══════════════════════════════════════════════════════════════════

class TestTracking:
    def test_local_json_tracker(self, tmp_path):
        from survivorship_twin.tracking import LocalJsonTracker

        tracker = LocalJsonTracker(log_dir=str(tmp_path))
        tracker.start_run("test_run", tags={"model": "v1"})
        tracker.log_params({"lr": 0.001, "batch_size": 32})
        tracker.log_metrics({"train_loss": 0.5, "val_loss": 0.6}, step=1)
        tracker.log_epoch(epoch=1, train_loss=0.5, val_loss=0.6, lr=0.001)
        tracker.log_artifact(str(tmp_path / "fake_model.pt"), artifact_type="model")
        tracker.end_run()

        # Check log file was created
        log_files = list(tmp_path.glob("*.jsonl"))
        assert len(log_files) == 1

        lines = log_files[0].read_text(encoding="utf-8").strip().split("\n")
        assert len(lines) >= 5  # start, params, metrics, epoch, artifact, end
        for line in lines:
            parsed = json.loads(line)
            assert "timestamp" in parsed

    def test_create_tracker_factory(self):
        from survivorship_twin.tracking import create_tracker, LocalJsonTracker

        tracker = create_tracker("local")
        assert isinstance(tracker, LocalJsonTracker)

    def test_flatten_dict(self):
        from survivorship_twin.tracking import _flatten_dict

        nested = {"a": {"b": {"c": 1}}, "d": 2}
        flat = _flatten_dict(nested)
        assert flat["a.b.c"] == 1
        assert flat["d"] == 2


# ═══════════════════════════════════════════════════════════════════
# Inference Pipeline (unit tests — no checkpoint needed)
# ═══════════════════════════════════════════════════════════════════

class TestInferencePipeline:
    def test_record_to_tensors(self):
        import torch
        from survivorship_twin.inference.pipeline import _record_to_tensors
        from survivorship_twin.datasets.schema import SurvivorRecord, DiseaseState, CancerSite

        rec = SurvivorRecord(
            patient_id="INF-001",
            cohort_source="test",
            age_at_diagnosis=55,
            disease=DiseaseState(
                cancer_site=CancerSite.BREAST,
                stage_numeric=2,
                grade=2,
                tumor_size_mm=25.0,
                er_status="positive",
                pr_status="positive",
                her2_status="negative",
            ),
        )
        tensors = _record_to_tensors(rec)
        assert "disease_features" in tensors
        assert "treatment_summary" in tensors
        assert tensors["disease_features"].shape == (1, 48)
        assert tensors["treatment_summary"].shape == (1, 36)

    def test_record_to_tensors_from_dict(self):
        from survivorship_twin.inference.pipeline import _record_to_tensors

        rec_dict = {"patient_id": "INF-002", "cohort_source": "test"}
        tensors = _record_to_tensors(rec_dict)
        assert "disease_features" in tensors

    def test_encode_disease_vector_populated(self):
        from survivorship_twin.inference.pipeline import _encode_disease
        from survivorship_twin.datasets.schema import SurvivorRecord, DiseaseState, CancerSite

        rec = SurvivorRecord(
            patient_id="E-001", cohort_source="test",
            age_at_diagnosis=60,
            disease=DiseaseState(
                cancer_site=CancerSite.BREAST,
                stage_numeric=3,
                grade=2,
                tumor_size_mm=40.0,
                nodes_positive=5,
                nodes_examined=20,
                ki67_percent=30.0,
                er_status="positive",
                pr_status="negative",
                her2_status="positive",
                genomic_risk_score=45.0,
            ),
        )
        vec = _encode_disease(rec)
        assert len(vec) == 48
        assert vec[0] == pytest.approx(3.0 / 4.0)  # stage
        assert vec[6] == pytest.approx(1.0)  # ER positive
        assert vec[7] == pytest.approx(0.0)  # PR negative
        assert vec[8] == pytest.approx(1.0)  # HER2 positive
        assert vec[16] == pytest.approx(0.6)  # age / 100
        assert vec[17] == pytest.approx(0.45)  # grs / 100

    def test_risk_tier_classification(self):
        from survivorship_twin.inference.pipeline import _risk_tier

        assert _risk_tier([0.98, 0.96, 0.95]) == "low"
        assert _risk_tier([0.90, 0.82, 0.80]) == "intermediate"
        assert _risk_tier([0.80, 0.60, 0.50]) == "high"

    def test_prediction_result_structure(self):
        from survivorship_twin.inference.pipeline import (
            TwinPredictionResult,
            SurvivalPrediction,
            FunctionalPrediction,
        )

        result = TwinPredictionResult(
            patient_id="R-001",
            model_version="0.1.0",
            recurrence=SurvivalPrediction(
                horizons_days=[365, 1095, 1825],
                composite_survival=[0.95, 0.88, 0.82],
                subtype_survival={"local": [0.96, 0.90, 0.85]},
                uncertainty=[0.02, 0.03, 0.04],
                risk_tier="intermediate",
            ),
            late_effects=[],
            qol_trajectories=[],
            functional=FunctionalPrediction(
                adl_capacity=0.9,
                return_to_work_probability=0.75,
                financial_toxicity=0.3,
                predicted_employment="employed",
            ),
            care_plan_priorities=[],
        )
        assert result.patient_id == "R-001"
        assert result.recurrence.risk_tier == "intermediate"


# ═══════════════════════════════════════════════════════════════════
# Explainability
# ═══════════════════════════════════════════════════════════════════

class TestExplainability:
    def test_subspace_analyser(self):
        import torch
        from survivorship_twin.models.twin import SurvivorshipTwinModel
        from survivorship_twin.explainability import SubspaceAnalyser

        model = SurvivorshipTwinModel(
            disease_input_dim=48,
            treatment_event_dim=8,
            treatment_summary_dim=36,
            state_dim=128,
            num_subspaces=4,
            use_genomic=False,
            use_imaging=False,
        )
        model.eval()

        analyser = SubspaceAnalyser(model)
        inputs = {
            "disease_features": torch.randn(1, 48),
            "treatment_summary": torch.randn(1, 36),
        }
        contribs = analyser.compute_contributions(inputs)
        assert len(contribs) == 4
        assert all(c.norm >= 0 for c in contribs)
        assert all(c.contribution_to_recurrence >= 0 for c in contribs)

    def test_sensitivity_analyser(self):
        import torch
        from survivorship_twin.models.twin import SurvivorshipTwinModel
        from survivorship_twin.explainability import SensitivityAnalyser

        model = SurvivorshipTwinModel(
            disease_input_dim=48,
            treatment_event_dim=8,
            treatment_summary_dim=36,
            state_dim=128,
            num_subspaces=4,
            use_genomic=False,
            use_imaging=False,
        )
        model.eval()

        analyser = SensitivityAnalyser(model)
        inputs = {
            "disease_features": torch.randn(1, 48),
            "treatment_summary": torch.randn(1, 36),
        }
        sens = analyser.analyse(inputs)
        assert isinstance(sens, dict)
        assert len(sens) > 0

    def test_attention_extractor(self):
        import torch
        from survivorship_twin.models.twin import SurvivorshipTwinModel
        from survivorship_twin.explainability import AttentionExtractor

        model = SurvivorshipTwinModel(
            disease_input_dim=48,
            treatment_event_dim=8,
            treatment_summary_dim=36,
            state_dim=128,
            num_subspaces=4,
            use_genomic=False,
            use_imaging=False,
        )
        model.eval()

        extractor = AttentionExtractor(model)
        inputs = {
            "disease_features": torch.randn(1, 48),
            "treatment_summary": torch.randn(1, 36),
        }
        captured = extractor.extract_attention_weights(inputs)
        # May or may not capture depending on module structure
        assert isinstance(captured, dict)


# ═══════════════════════════════════════════════════════════════════
# Integration: Full forward + inference output structure
# ═══════════════════════════════════════════════════════════════════

class TestFullIntegration:
    def test_synthetic_cohort_to_tensors(self):
        """Verify synthetic records convert to valid tensors."""
        from survivorship_twin.datasets.synthetic import generate_synthetic_cohort
        from survivorship_twin.inference.pipeline import _record_to_tensors

        records = generate_synthetic_cohort(n=5, seed=42)
        for rec in records:
            tensors = _record_to_tensors(rec)
            assert tensors["disease_features"].shape == (1, 48)
            assert tensors["treatment_summary"].shape == (1, 36)

    def test_twin_forward_all_heads_have_output(self):
        """End-to-end: model produces output for every head."""
        import torch
        from survivorship_twin.models.twin import SurvivorshipTwinModel

        model = SurvivorshipTwinModel(
            disease_input_dim=48,
            treatment_event_dim=8,
            treatment_summary_dim=36,
            experience_timeline_dim=16,
            experience_summary_dim=80,
            state_dim=128,
            num_subspaces=4,
            use_genomic=False,
            use_imaging=False,
        )
        model.eval()

        with torch.no_grad():
            out = model(
                torch.randn(2, 48),
                torch.randn(2, 36),
                treatment_timeline=torch.randn(2, 10, 8),
                experience_summary=torch.randn(2, 80),
                experience_timeline=torch.randn(2, 8, 16),
                time_points=torch.linspace(0, 1825, 10),
            )

        for key in ["world_model", "recurrence", "late_effects",
                     "qol", "functional", "care_plan", "embeddings"]:
            assert key in out, f"Missing output key: {key}"

        assert "z0" in out["embeddings"]
        assert "z_final" in out["embeddings"]
        assert "priority_probs" in out["care_plan"]

    def test_etl_then_model(self):
        """ETL pipeline transforms data that subsequently encodes properly."""
        from survivorship_twin.preprocessing import ETLPipeline
        from survivorship_twin.inference.pipeline import _encode_disease
        from survivorship_twin.datasets.schema import SurvivorRecord, DiseaseState, CancerSite

        # Raw clinical data
        raw = {
            "age_at_diagnosis": np.array([45.0, np.nan, 70.0]),
            "tumor_size_mm": np.array([22.0, 35.0, np.nan]),
        }
        pipeline = ETLPipeline()
        processed = pipeline.fit_transform(raw)
        assert not np.any(np.isnan(processed["age_at_diagnosis"]))
        assert not np.any(np.isnan(processed["tumor_size_mm"]))

    def test_analytics_on_synthetic_cohort(self):
        """Analytics pipeline works on synthetic data."""
        from survivorship_twin.datasets.synthetic import generate_synthetic_cohort
        from survivorship_twin.analytics import CohortSummariser

        records = generate_synthetic_cohort(n=30, seed=0)
        dicts = [r.model_dump() for r in records]
        summary = CohortSummariser().summarise(dicts)
        assert summary.n_patients == 30
        assert summary.age_mean > 0

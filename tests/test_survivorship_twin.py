"""
Tests for SurvivorshipTwin modules.
"""

from __future__ import annotations

import datetime
import numpy as np
import pytest


# ═══════════════════════════════════════════════════════════════════
# Schema & Synthetic Data
# ═══════════════════════════════════════════════════════════════════

class TestSchema:
    def test_survivor_record_creation(self):
        from survivorship_twin.datasets.schema import (
            SurvivorRecord, DiseaseState, CancerSite,
        )
        ds = DiseaseState(
            cancer_site=CancerSite.BREAST,
            stage_ajcc="IIA",
        )
        rec = SurvivorRecord(
            patient_id="TEST-001",
            cohort_source="test",
            disease=ds,
        )
        assert rec.patient_id == "TEST-001"
        assert rec.disease.cancer_site == CancerSite.BREAST

    def test_synthetic_cohort(self):
        from survivorship_twin.datasets.synthetic import generate_synthetic_cohort

        cohort = generate_synthetic_cohort(n=10, seed=42)
        assert len(cohort) == 10
        assert all(r.patient_id.startswith("SYN-") for r in cohort)
        assert all(r.disease is not None for r in cohort)


# ═══════════════════════════════════════════════════════════════════
# Harmonization
# ═══════════════════════════════════════════════════════════════════

class TestHarmonization:
    def test_instrument_registry(self):
        from survivorship_twin.harmonization.instruments import INSTRUMENT_REGISTRY
        assert "promis_global" in INSTRUMENT_REGISTRY
        assert "pro_ctcae" in INSTRUMENT_REGISTRY
        assert INSTRUMENT_REGISTRY["promis_global"].total_items > 0 or INSTRUMENT_REGISTRY["promis_global"].item_count() > 0

    def test_instrument_harmonizer_forward(self):
        import torch
        from survivorship_twin.harmonization.instrument_vae import InstrumentHarmonizer

        harmonizer = InstrumentHarmonizer(
            instrument_dims={"promis": 10, "proctcae": 27},
            latent_dim=16,
        )
        batch = {
            "promis": torch.randn(4, 10),
            "proctcae": torch.randn(4, 27),
        }
        out = harmonizer(batch)
        # Output is keyed per instrument
        assert "promis" in out
        assert "mu" in out["promis"]
        assert out["promis"]["z"].shape == (4, 16)


# ═══════════════════════════════════════════════════════════════════
# Encoders
# ═══════════════════════════════════════════════════════════════════

class TestEncoders:
    def test_disease_encoder(self):
        import torch
        from survivorship_twin.models.encoders.disease_encoder import DiseaseStateEncoder

        enc = DiseaseStateEncoder(input_dim=48, output_dim=64, use_genomic=False)
        x = torch.randn(4, 48)
        out = enc(x)
        assert out.shape == (4, 64)

    def test_disease_encoder_with_genomic(self):
        import torch
        from survivorship_twin.models.encoders.disease_encoder import DiseaseStateEncoder

        enc = DiseaseStateEncoder(input_dim=48, output_dim=64, use_genomic=True, genomic_input_dim=2000)
        x = torch.randn(4, 48)
        g = torch.randn(4, 2000)
        out = enc(x, genomic_features=g)
        assert out.shape == (4, 64)

    def test_treatment_encoder(self):
        import torch
        from survivorship_twin.models.encoders.treatment_encoder import TreatmentExposureEncoder

        enc = TreatmentExposureEncoder(event_dim=32, summary_dim=20, output_dim=64)
        summary = torch.randn(4, 20)
        timeline = torch.randn(4, 10, 32)  # 10 events
        out = enc(summary, timeline)
        assert out.shape == (4, 64)

    def test_experience_encoder(self):
        import torch
        from survivorship_twin.models.encoders.experience_encoder import SurvivorExperienceEncoder

        enc = SurvivorExperienceEncoder(timeline_item_dim=16, summary_dim=24, output_dim=64)
        summary = torch.randn(4, 24)
        timeline = torch.randn(4, 8, 16)  # 8 timepoints
        out = enc(summary, timeline)
        assert out.shape == (4, 64)


# ═══════════════════════════════════════════════════════════════════
# World Model
# ═══════════════════════════════════════════════════════════════════

class TestWorldModel:
    def test_survivor_state_forward(self):
        import torch
        from survivorship_twin.models.world_model.survivor_state import SurvivorStateWorldModel

        model = SurvivorStateWorldModel(
            state_dim=128,
            num_subspaces=4,
            disease_dim=64,
            treatment_dim=64,
            experience_dim=64,
            imaging_dim=0,
            harmonized_dim=0,
        )
        disease_emb = torch.randn(2, 64)
        treatment_emb = torch.randn(2, 64)
        experience_emb = torch.randn(2, 64)
        t_span = torch.linspace(0, 365, 13)
        out = model(disease_emb, treatment_emb, experience_emb, time_points=t_span)
        assert isinstance(out, dict)


# ═══════════════════════════════════════════════════════════════════
# Prediction Heads
# ═══════════════════════════════════════════════════════════════════

class TestHeads:
    def test_recurrence_head(self):
        import torch
        from survivorship_twin.models.heads.prediction_heads import RecurrenceHead

        head = RecurrenceHead(state_dim=128)
        z = torch.randn(4, 128)
        out = head(z)
        assert isinstance(out, dict)
        # Should contain survival or hazard outputs
        assert len(out) > 0

    def test_late_effects_head(self):
        import torch
        from survivorship_twin.models.heads.prediction_heads import LateEffectsHead

        head = LateEffectsHead(state_dim=128)
        z = torch.randn(4, 128)
        out = head(z)
        assert isinstance(out, dict)
        # Should have multiple domains
        assert len(out) > 0

    def test_qol_trajectory_head(self):
        import torch
        from survivorship_twin.models.heads.prediction_heads import QoLTrajectoryHead

        head = QoLTrajectoryHead(state_dim=128)
        # forward expects (T, B, state_dim) trajectory
        z_traj = torch.randn(12, 4, 128)
        out = head(z_traj)
        assert isinstance(out, dict)
        assert len(out) > 0

    def test_care_plan_head(self):
        import torch
        from survivorship_twin.models.heads.prediction_heads import CarePlanHead

        head = CarePlanHead(state_dim=128)
        z = torch.randn(4, 128)
        out = head(z)
        assert "priority_probs" in out
        assert out["priority_probs"].shape[0] == 4


# ═══════════════════════════════════════════════════════════════════
# Evaluation Metrics
# ═══════════════════════════════════════════════════════════════════

class TestMetrics:
    def test_concordance_index(self):
        from survivorship_twin.evaluation.metrics import concordance_index

        times = np.array([100, 200, 300, 400, 500])
        risk = np.array([0.9, 0.7, 0.5, 0.3, 0.1])
        events = np.array([1, 1, 1, 1, 1])
        ci = concordance_index(times, risk, events)
        # Perfect ranking → CI = 1.0
        assert ci == 1.0

    def test_time_dependent_auc(self):
        from survivorship_twin.evaluation.metrics import time_dependent_auc

        np.random.seed(42)
        n = 200
        times = np.random.exponential(500, n)
        risk = 1.0 / (times + 1) + np.random.normal(0, 0.01, n)
        events = (np.random.rand(n) > 0.3).astype(float)

        aucs = time_dependent_auc(times, risk, events, [365, 1095])
        assert isinstance(aucs, dict)
        for h in aucs:
            assert aucs[h] >= 0.0 or np.isnan(aucs[h])

    def test_trajectory_rmse(self):
        from survivorship_twin.evaluation.metrics import trajectory_rmse

        actual = np.array([50.0, 48.0, np.nan, 52.0, 55.0])
        pred = np.array([49.0, 47.0, 50.0, 53.0, 54.0])
        rmse = trajectory_rmse(pred, actual)
        assert rmse > 0
        assert rmse < 5

    def test_precision_at_k(self):
        from survivorship_twin.evaluation.metrics import precision_at_k

        probs = np.array([0.9, 0.1, 0.8, 0.2, 0.7, 0.05])
        labels = np.array([1, 0, 1, 0, 1, 0])
        p5 = precision_at_k(probs, labels, k=3)
        assert p5 == 1.0  # top-3 are all positives


# ═══════════════════════════════════════════════════════════════════
# Care Plan
# ═══════════════════════════════════════════════════════════════════

class TestCarePlan:
    def test_compose_care_plan(self):
        from survivorship_twin.care_plan.composer import (
            CarePlanComposer, render_care_plan_markdown, render_care_plan_dict,
        )

        composer = CarePlanComposer()
        doc = composer.compose(
            patient_id="TEST-001",
            model_outputs={
                "recurrence": {"survival_5yr_risk": 0.18},
                "late_effects": {
                    "cardiac": {"grade": 2, "probs": [0.1, 0.3, 0.4, 0.15, 0.05]},
                    "fatigue": {"grade": 1, "probs": [0.2, 0.5, 0.2, 0.08, 0.02]},
                },
                "functional": {"financial_toxicity": 0.7, "rtw_prob": 0.4},
                "care_plan": {"priority_flags": [0.8, 0.9, 0.3, 0.2, 0.1, 0.1, 0.1, 0.1, 0.6, 0.1, 0.7, 0.1]},
            },
            patient_context={"cancer_summary": "Breast cancer stage IIA"},
        )

        assert doc.recurrence_risk_tier == "intermediate"
        assert len(doc.recommendations) > 0
        assert len(doc.surveillance_schedule) > 0

        md = render_care_plan_markdown(doc)
        assert "# Survivorship Care Plan" in md

        d = render_care_plan_dict(doc)
        assert d["patient_id"] == "TEST-001"


# ═══════════════════════════════════════════════════════════════════
# Questionnaire Engine
# ═══════════════════════════════════════════════════════════════════

class TestQuestionnaire:
    def test_promis_scoring(self):
        from survivorship_twin.questionnaires.engine import (
            promis_global_health_10, ScoringEngine, ItemResponse,
        )

        instrument = promis_global_health_10()
        engine = ScoringEngine(instrument)

        responses = [
            ItemResponse(item.item_id, 3) for item in instrument.items
        ]
        scores = engine.score(responses)
        assert len(scores) == len(instrument.domains)
        assert all(s.n_items_answered > 0 for s in scores)

    def test_adaptive_selector(self):
        from survivorship_twin.questionnaires.engine import (
            pro_ctcae_survivorship, AdaptiveSelector,
        )

        instrument = pro_ctcae_survivorship()
        selector = AdaptiveSelector(instrument)

        administered = 0
        while True:
            item = selector.next_item()
            if item is None:
                break
            selector.record_response(item.item_id, 3)
            administered += 1

        assert administered <= instrument.max_items_cat
        assert selector.current_se < 10  # should have reduced

    def test_result_to_pro_outcomes(self):
        from survivorship_twin.questionnaires.engine import (
            promis_global_health_10, ScoringEngine, ItemResponse,
            QuestionnaireResult, result_to_pro_outcomes,
        )

        instrument = promis_global_health_10()
        engine = ScoringEngine(instrument)
        responses = [ItemResponse(item.item_id, 4) for item in instrument.items]
        domain_scores = engine.score(responses)

        result = QuestionnaireResult(
            instrument_id=instrument.instrument_id,
            patient_id="TEST-002",
            administered_at=datetime.datetime.now(datetime.timezone.utc),
            responses=responses,
            domain_scores=domain_scores,
        )

        pro_outcomes = result_to_pro_outcomes(result)
        assert len(pro_outcomes) == len(instrument.domains)
        assert all(o.instrument == "promis_global_10" for o in pro_outcomes)


# ═══════════════════════════════════════════════════════════════════
# Integration: Full Twin Assembly
# ═══════════════════════════════════════════════════════════════════

class TestTwinIntegration:
    def test_twin_forward_pass(self):
        """Smoke test: full forward pass through TwinModel with dummy data."""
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

        disease = torch.randn(2, 48)
        t_summary = torch.randn(2, 36)
        t_timeline = torch.randn(2, 10, 8)
        e_summary = torch.randn(2, 80)
        e_timeline = torch.randn(2, 8, 16)
        t_eval = torch.linspace(0, 1825, 20)

        with torch.no_grad():
            outputs = model(
                disease, t_summary,
                treatment_timeline=t_timeline,
                experience_summary=e_summary,
                experience_timeline=e_timeline,
                time_points=t_eval,
            )

        assert isinstance(outputs, dict)

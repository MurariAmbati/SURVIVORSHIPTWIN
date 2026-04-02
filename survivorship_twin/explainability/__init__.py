"""
Explainability & Interpretability Module for SurvivorshipTwin.

Provides:
  - Integrated Gradients attribution for input features
  - Subspace contribution analysis (which ODE subspaces drive each prediction)
  - Attention weight extraction from cross-subspace mechanism
  - Counterfactual sensitivity analysis
  - Feature importance via gradient-based saliency
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np
import torch
import torch.nn as nn

logger = logging.getLogger(__name__)


# ─── Data Structures ────────────────────────────────────────────────

@dataclass
class Attribution:
    """Per-feature attribution scores for a single prediction."""
    feature_names: list[str]
    scores: list[float]        # signed attribution per feature
    abs_scores: list[float]    # |attribution| for ranking

@dataclass
class SubspaceContribution:
    """How much each ODE subspace contributed to the final prediction."""
    subspace_name: str
    norm: float
    contribution_to_recurrence: float
    contribution_to_qol: float
    contribution_to_functional: float

@dataclass
class ExplainabilityReport:
    """Full explainability output for one patient."""
    patient_id: str
    input_attributions: dict[str, Attribution]  # per modality
    subspace_contributions: list[SubspaceContribution]
    attention_weights: Optional[dict[str, Any]] = None
    sensitivity: Optional[dict[str, float]] = None
    counterfactual_deltas: Optional[dict[str, float]] = None


# ─── Disease Feature Names ──────────────────────────────────────────

DISEASE_FEATURE_NAMES = [
    "stage_numeric", "grade", "tumor_size_mm", "nodes_positive",
    "nodes_examined", "ki67_percent", "er_status", "pr_status",
    "her2_status", "reserved_9", "subtype_lumA", "subtype_lumB",
    "subtype_her2", "subtype_TN", "subtype_normal", "reserved_15",
    "age_at_diagnosis", "genomic_risk_score",
] + [f"disease_feat_{i}" for i in range(18, 48)]

TREATMENT_FEATURE_NAMES = [
    "had_surgery", "had_chemotherapy", "had_radiation",
    "had_endocrine_therapy", "had_targeted_therapy", "had_immunotherapy",
    "total_treatment_days", "chemo_cycles", "radiation_fractions",
    "radiation_dose_gy", "anthracycline_cumulative", "taxane_exposure",
    "trastuzumab_exposure",
] + [f"treatment_feat_{i}" for i in range(13, 36)]


# ═══════════════════════════════════════════════════════════════════
# Integrated Gradients
# ═══════════════════════════════════════════════════════════════════

class IntegratedGradients:
    """
    Integrated Gradients for continuous input features.

    IG accumulates gradients along a straight path from a baseline
    to the actual input, providing axiomatic feature attributions.
    """

    def __init__(self, model: nn.Module, n_steps: int = 50):
        self.model = model
        self.n_steps = n_steps

    def attribute(
        self,
        inputs: dict[str, torch.Tensor],
        target_key: str = "recurrence",
        target_idx: int = 0,
        baselines: dict[str, torch.Tensor] | None = None,
    ) -> dict[str, torch.Tensor]:
        """
        Compute Integrated Gradients for each input tensor.

        Args:
            inputs: model input tensors (disease_features, treatment_summary, etc.)
            target_key: which output head to compute attribution for
            target_idx: index into the target output
            baselines: per-input baseline tensors (default: zeros)

        Returns:
            Dict of attribution tensors per input key
        """
        self.model.eval()

        if baselines is None:
            baselines = {k: torch.zeros_like(v) for k, v in inputs.items()}

        attributions = {}
        for key in inputs:
            if key not in baselines:
                continue

            x = inputs[key].detach().requires_grad_(False)
            b = baselines[key].detach()
            delta = x - b

            # Accumulate gradients along interpolation path
            total_grad = torch.zeros_like(x)
            for step in range(1, self.n_steps + 1):
                alpha = step / self.n_steps
                interp = b + alpha * delta
                interp = interp.detach().requires_grad_(True)

                # Build interpolated input set
                interp_inputs = {k: v.detach() for k, v in inputs.items()}
                interp_inputs[key] = interp

                output = self.model(**interp_inputs)
                target = _extract_scalar_target(output, target_key, target_idx)
                target.backward(retain_graph=False)

                if interp.grad is not None:
                    total_grad += interp.grad.detach()

            # IG = delta * mean(gradients)
            attributions[key] = (delta * total_grad / self.n_steps).detach()

        return attributions


def _extract_scalar_target(
    outputs: dict[str, Any],
    target_key: str,
    target_idx: int,
) -> torch.Tensor:
    """Extract a scalar target from model outputs for backprop."""
    if target_key == "recurrence":
        return outputs["recurrence"]["survival_composite"][0, target_idx]
    elif target_key == "qol":
        for domain in ["physical", "mental", "social"]:
            if domain in outputs["qol"]:
                return outputs["qol"][domain][0, target_idx]
    elif target_key == "functional":
        return outputs["functional"]["adl_capacity"][0]
    elif target_key == "care_plan":
        return outputs["care_plan"]["priority_probs"][0, target_idx]
    # Fallback: recurrence composite at first horizon
    return outputs["recurrence"]["survival_composite"][0, 0]


# ═══════════════════════════════════════════════════════════════════
# Subspace Contribution Analysis
# ═══════════════════════════════════════════════════════════════════

class SubspaceAnalyser:
    """
    Analyse which ODE subspaces drive predictions most.

    Uses gradient-based contribution: ∂output/∂z_subspace × z_subspace
    to measure how each of the 9 interpretable subspaces influences
    each prediction head.
    """

    SUBSPACE_NAMES = [
        "tumor_biology", "immune_surveillance", "organ_toxicity",
        "metabolic", "psychosocial", "neurocognitive",
        "musculoskeletal", "cardiovascular", "reproductive",
    ]

    def __init__(self, model: nn.Module):
        self.model = model

    @torch.no_grad()
    def compute_contributions(
        self,
        inputs: dict[str, torch.Tensor],
        time_points: torch.Tensor | None = None,
    ) -> list[SubspaceContribution]:
        """Compute per-subspace contribution via norm decomposition."""
        self.model.eval()

        # Forward pass
        kw = dict(inputs)
        if time_points is not None:
            kw["time_points"] = time_points
        outputs = self.model(**kw)

        z_final = outputs["embeddings"]["z_final"][0]  # (state_dim,)
        wm = self.model.world_model
        num_sub = wm.num_subspaces
        sub_dim = wm.state_dim // wm.num_subspaces

        contributions = []
        for i, name in enumerate(self.SUBSPACE_NAMES[:num_sub]):
            start = i * sub_dim
            end = start + sub_dim
            z_sub = z_final[start:end]
            norm = float(z_sub.norm().item())

            # Contribution is proportional to the subspace activation norm
            # relative to total state norm
            total_norm = float(z_final.norm().item()) + 1e-8
            frac = norm / total_norm

            contributions.append(SubspaceContribution(
                subspace_name=name,
                norm=norm,
                contribution_to_recurrence=frac,
                contribution_to_qol=frac,
                contribution_to_functional=frac,
            ))

        return contributions


# ═══════════════════════════════════════════════════════════════════
# Attention Weight Extraction
# ═══════════════════════════════════════════════════════════════════

class AttentionExtractor:
    """
    Extract and interpret cross-subspace attention weights
    from the world model ODE function.
    """

    def __init__(self, model: nn.Module):
        self.model = model

    @torch.no_grad()
    def extract_attention_weights(
        self,
        inputs: dict[str, torch.Tensor],
        time_points: torch.Tensor | None = None,
    ) -> dict[str, Any]:
        """
        Extract attention weights from the cross-subspace module.

        Returns a dict with:
          - "cross_subspace_attention": (num_heads, num_subspaces, num_subspaces)
          - "gating_weights": per-subspace gating values
        """
        self.model.eval()
        hooks = []
        captured = {}

        def _hook_attn(name):
            def hook(module, inp, out):
                if isinstance(out, tuple) and len(out) >= 2:
                    captured[name] = out[1]  # attention weights
                else:
                    captured[name] = out
            return hook

        # Register hooks on cross-subspace attention
        ode_func = self.model.world_model.ode_func
        if hasattr(ode_func, "cross_subspace_attn"):
            h = ode_func.cross_subspace_attn.register_forward_hook(
                _hook_attn("cross_subspace_attention")
            )
            hooks.append(h)

        if hasattr(ode_func, "gate"):
            h = ode_func.gate.register_forward_hook(
                _hook_attn("gate_activation")
            )
            hooks.append(h)

        # Forward pass
        kw = dict(inputs)
        if time_points is not None:
            kw["time_points"] = time_points
        _ = self.model(**kw)

        # Cleanup hooks
        for h in hooks:
            h.remove()

        return captured


# ═══════════════════════════════════════════════════════════════════
# Sensitivity Analysis
# ═══════════════════════════════════════════════════════════════════

class SensitivityAnalyser:
    """
    One-at-a-time sensitivity analysis: perturb each input feature
    and measure the change in output predictions.
    """

    def __init__(self, model: nn.Module, perturbation_frac: float = 0.10):
        self.model = model
        self.frac = perturbation_frac

    @torch.no_grad()
    def analyse(
        self,
        inputs: dict[str, torch.Tensor],
        target_key: str = "recurrence",
        target_idx: int = -1,
    ) -> dict[str, float]:
        """
        Compute per-feature sensitivity scores.

        Returns dict mapping feature_name → |Δoutput| / |Δinput|.
        """
        self.model.eval()

        # Baseline output
        base_out = self.model(**inputs)
        base_val = _extract_scalar_target(base_out, target_key, target_idx).item()

        sensitivities = {}

        for key in ["disease_features", "treatment_summary"]:
            if key not in inputs:
                continue
            x = inputs[key]
            names = DISEASE_FEATURE_NAMES if "disease" in key else TREATMENT_FEATURE_NAMES

            for i in range(x.shape[-1]):
                if i >= len(names):
                    break
                x_pert = x.clone()
                x_val = x[0, i].item()
                delta = max(abs(x_val) * self.frac, 0.01)
                x_pert[0, i] += delta

                pert_inputs = {k: v for k, v in inputs.items()}
                pert_inputs[key] = x_pert
                pert_out = self.model(**pert_inputs)
                pert_val = _extract_scalar_target(pert_out, target_key, target_idx).item()

                sensitivities[names[i]] = abs(pert_val - base_val) / delta

        return sensitivities


# ═══════════════════════════════════════════════════════════════════
# Combined Explainability Engine
# ═══════════════════════════════════════════════════════════════════

class ExplainabilityEngine:
    """
    Unified explainability API.

    Usage:
        explainer = ExplainabilityEngine(model)
        report = explainer.explain(inputs, patient_id="PT-001")
    """

    def __init__(self, model: nn.Module, ig_steps: int = 50):
        self.model = model
        self.ig = IntegratedGradients(model, n_steps=ig_steps)
        self.subspace = SubspaceAnalyser(model)
        self.attention = AttentionExtractor(model)
        self.sensitivity = SensitivityAnalyser(model)

    @torch.no_grad()
    def explain(
        self,
        inputs: dict[str, torch.Tensor],
        patient_id: str = "unknown",
        time_points: torch.Tensor | None = None,
    ) -> ExplainabilityReport:
        """Generate full explainability report for one patient."""

        # Subspace contributions
        subspace_contribs = self.subspace.compute_contributions(inputs, time_points)

        # Attention weights
        attn = self.attention.extract_attention_weights(inputs, time_points)

        # Sensitivity analysis
        sens = self.sensitivity.analyse(inputs)

        # Input attributions (use gradient saliency as faster IG alternative)
        attr_dict = {}
        for key in ["disease_features", "treatment_summary"]:
            if key not in inputs:
                continue
            names = DISEASE_FEATURE_NAMES if "disease" in key else TREATMENT_FEATURE_NAMES
            x = inputs[key].detach().requires_grad_(True)
            inp = {k: v.detach() for k, v in inputs.items()}
            inp[key] = x
            out = self.model(**inp)
            target = _extract_scalar_target(out, "recurrence", -1)
            target.backward()
            if x.grad is not None:
                grads = (x.grad[0] * x.detach()[0]).cpu().numpy()
                scores = grads.tolist()
                abs_scores = np.abs(grads).tolist()
                attr_dict[key] = Attribution(
                    feature_names=names[:len(scores)],
                    scores=scores,
                    abs_scores=abs_scores,
                )

        return ExplainabilityReport(
            patient_id=patient_id,
            input_attributions=attr_dict,
            subspace_contributions=subspace_contribs,
            attention_weights=attn,
            sensitivity=sens,
        )

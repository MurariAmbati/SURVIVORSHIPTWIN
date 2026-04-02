"""Reinforcement learning: DTR agents, off-policy evaluation, batch RL."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

import numpy as np

logger = logging.getLogger(__name__)


# ── Data Structures ──────────────────────────────────────────────────

@dataclass
class Transition:
    """Single RL transition (s, a, r, s')."""
    state: np.ndarray
    action: int
    reward: float
    next_state: np.ndarray
    done: bool = False


@dataclass
class PolicyEvalResult:
    """Off-policy evaluation result."""
    estimated_value: float
    ci_lower: float = 0.0
    ci_upper: float = 0.0
    method: str = ""
    effective_sample_size: float = 0.0


# ── DTR Agent (Dynamic Treatment Regime) ─────────────────────────

class DTRAgent:
    """Deep Q-Network agent for dynamic treatment regime optimisation."""

    def __init__(self, state_dim: int = 32, n_actions: int = 4,
                 hidden_dim: int = 64, gamma: float = 0.99):
        self.state_dim = state_dim
        self.n_actions = n_actions
        self.gamma = gamma
        rng = np.random.default_rng(42)
        self._W1 = rng.standard_normal((state_dim, hidden_dim)) * 0.01
        self._b1 = np.zeros(hidden_dim)
        self._W2 = rng.standard_normal((hidden_dim, n_actions)) * 0.01
        self._b2 = np.zeros(n_actions)

    def q_values(self, state: np.ndarray) -> np.ndarray:
        """Compute Q-values for all actions."""
        s = state[:self.state_dim] if len(state) >= self.state_dim else np.pad(state, (0, self.state_dim - len(state)))
        h = np.maximum(0, s @ self._W1 + self._b1)  # ReLU
        return h @ self._W2 + self._b2

    def select_action(self, state: np.ndarray, epsilon: float = 0.0) -> int:
        """Epsilon-greedy action selection."""
        if np.random.random() < epsilon:
            return int(np.random.randint(self.n_actions))
        return int(np.argmax(self.q_values(state)))

    def update(self, batch: list[Transition], lr: float = 0.001):
        """Simple batch Q-learning update."""
        for t in batch:
            q = self.q_values(t.state)
            target = t.reward
            if not t.done:
                target += self.gamma * float(np.max(self.q_values(t.next_state)))
            # Gradient for selected action
            error = target - q[t.action]
            s = t.state[:self.state_dim] if len(t.state) >= self.state_dim else np.pad(t.state, (0, self.state_dim - len(t.state)))
            h = np.maximum(0, s @ self._W1 + self._b1)
            # Update W2 for the selected action
            self._W2[:, t.action] += lr * error * h
            self._b2[t.action] += lr * error


# ── Off-Policy Evaluator ────────────────────────────────────────

class OffPolicyEvaluator:
    """Evaluate a target policy using historical data from a behaviour policy."""

    def importance_sampling(
        self,
        trajectories: list[list[Transition]],
        target_policy: Callable[[np.ndarray], np.ndarray],
        behavior_probs: list[list[float]],
        gamma: float = 0.99,
    ) -> PolicyEvalResult:
        """Per-decision importance sampling estimate."""
        weighted_returns = []
        weights_list = []

        for traj, b_probs in zip(trajectories, behavior_probs):
            w = 1.0
            G = 0.0
            for step, (t, bp) in enumerate(zip(traj, b_probs)):
                pi = target_policy(t.state)
                target_prob = float(pi[t.action]) if len(pi) > t.action else 0.01
                w *= target_prob / max(bp, 0.01)
                G += (gamma ** step) * t.reward
            weighted_returns.append(w * G)
            weights_list.append(w)

        arr = np.array(weighted_returns) if weighted_returns else np.array([0.0])
        ess = (sum(weights_list) ** 2) / max(sum(w ** 2 for w in weights_list), 1e-8)

        return PolicyEvalResult(
            estimated_value=float(np.mean(arr)),
            ci_lower=float(np.percentile(arr, 2.5)),
            ci_upper=float(np.percentile(arr, 97.5)),
            method="IS",
            effective_sample_size=float(ess),
        )


# ── Constrained Policy Optimiser ─────────────────────────────────

class ConstrainedPolicyOptimiser:
    """Policy optimisation with safety constraints (toxicity budget)."""

    def __init__(self, toxicity_budget: float = 0.3, n_actions: int = 4):
        self.toxicity_budget = toxicity_budget
        self.n_actions = n_actions

    def constrained_action(
        self,
        q_values: np.ndarray,
        toxicity_estimates: np.ndarray,
    ) -> int:
        """Select action that maximises Q-value within toxicity constraint."""
        safe_mask = toxicity_estimates <= self.toxicity_budget
        if not np.any(safe_mask):
            # Fallback: least toxic action
            return int(np.argmin(toxicity_estimates))
        masked_q = np.where(safe_mask, q_values, -np.inf)
        return int(np.argmax(masked_q))


# ── Reward Designer ──────────────────────────────────────────────

class RewardDesigner:
    """Composite reward function for survivorship care RL."""

    def __init__(self, weights: Optional[dict[str, float]] = None):
        self.weights = weights or {
            "survival": 1.0,
            "qol": 0.8,
            "toxicity": -0.5,
            "cost": -0.2,
            "adherence": 0.3,
        }

    def compute(self, outcomes: dict[str, float]) -> float:
        """Weighted composite reward from multi-dimensional outcomes."""
        reward = 0.0
        for key, weight in self.weights.items():
            reward += weight * outcomes.get(key, 0.0)
        return reward


# ── Batch RL Pipeline ────────────────────────────────────────────

class BatchRLPipeline:
    """Full batch RL pipeline: data prep → training → evaluation."""

    def __init__(self, agent: Optional[DTRAgent] = None,
                 evaluator: Optional[OffPolicyEvaluator] = None):
        self.agent = agent or DTRAgent()
        self.evaluator = evaluator or OffPolicyEvaluator()

    def train(self, transitions: list[Transition], n_epochs: int = 10,
              batch_size: int = 32, lr: float = 0.001):
        """Train agent on batch data."""
        rng = np.random.default_rng()
        for epoch in range(n_epochs):
            indices = rng.choice(len(transitions), min(batch_size, len(transitions)), replace=False)
            batch = [transitions[i] for i in indices]
            self.agent.update(batch, lr=lr)


# ── Policy Interpreter ───────────────────────────────────────────

class PolicyInterpreter:
    """Interpret learned policy for clinical understanding."""

    def feature_importance(
        self,
        agent: DTRAgent,
        states: np.ndarray,
        n_perturbations: int = 50,
    ) -> np.ndarray:
        """Permutation-based feature importance for action selection."""
        rng = np.random.default_rng()
        baseline_actions = np.array([agent.select_action(s) for s in states])
        importance = np.zeros(states.shape[1])

        for feat in range(states.shape[1]):
            changes = 0
            for _ in range(n_perturbations):
                perturbed = states.copy()
                perturbed[:, feat] = rng.permutation(perturbed[:, feat])
                new_actions = np.array([agent.select_action(s) for s in perturbed])
                changes += np.sum(new_actions != baseline_actions)
            importance[feat] = changes / (n_perturbations * len(states))
        return importance

    def action_distribution(self, agent: DTRAgent, states: np.ndarray) -> dict[int, float]:
        """Compute action frequency distribution across states."""
        actions = [agent.select_action(s) for s in states]
        counts: dict[int, int] = {}
        for a in actions:
            counts[a] = counts.get(a, 0) + 1
        return {a: c / len(actions) for a, c in counts.items()}


# ── Twin Simulation Environment ──────────────────────────────────

class TwinSimulationEnv:
    """RL environment wrapping the digital twin for simulated rollouts."""

    def __init__(self, state_dim: int = 32, n_actions: int = 4):
        self.state_dim = state_dim
        self.n_actions = n_actions
        self._state = np.zeros(state_dim)
        self._step_count = 0
        self._max_steps = 52  # ~1 year of weekly decisions
        self._rng = np.random.default_rng()

    def reset(self, initial_state: Optional[np.ndarray] = None) -> np.ndarray:
        self._state = initial_state if initial_state is not None else self._rng.standard_normal(self.state_dim) * 0.1
        self._step_count = 0
        return self._state.copy()

    def step(self, action: int) -> tuple[np.ndarray, float, bool, dict[str, Any]]:
        """Take action, return (next_state, reward, done, info)."""
        # Simplified dynamics
        effect = np.zeros(self.state_dim)
        effect[action % self.state_dim] = 0.1
        noise = self._rng.standard_normal(self.state_dim) * 0.02
        self._state = self._state + effect + noise
        self._step_count += 1

        # Reward: improvement in first component minus toxicity proxy
        reward = float(self._state[0]) - 0.1 * float(np.abs(self._state).sum())
        done = self._step_count >= self._max_steps

        return self._state.copy(), reward, done, {"step": self._step_count}

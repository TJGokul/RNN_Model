"""
Reinforcement learning decision agent for claim/no claim evaluation.
Uses model probability states and a recursive penalty policy to improve final decisions.
"""

import pickle
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np

from src.config import (
    RL_POLICY_PATH,
    RL_NUM_BINS,
    RL_MAX_RECURSIVE_CHECKS,
    RL_PENALTY_FACTOR,
    RL_EXPLORATION_RATE,
)


class RLDecisionAgent:
    """Simple RL-based binary decision agent for crop insurance claims."""

    def __init__(
        self,
        policy_path: Optional[str] = None,
        num_bins: int = RL_NUM_BINS,
        max_recursive_checks: int = RL_MAX_RECURSIVE_CHECKS,
        penalty_factor: float = RL_PENALTY_FACTOR,
        exploration_rate: float = RL_EXPLORATION_RATE,
    ):
        self.policy_path = Path(policy_path) if policy_path else Path(RL_POLICY_PATH)
        self.num_bins = num_bins
        self.max_recursive_checks = max_recursive_checks
        self.penalty_factor = penalty_factor
        self.exploration_rate = exploration_rate
        self.q_table = np.zeros((self.num_bins, 2), dtype=np.float32)

        self._load_policy()

    def _load_policy(self) -> None:
        """Load an existing RL policy if available."""
        if self.policy_path.exists():
            try:
                with open(self.policy_path, 'rb') as f:
                    self.q_table = pickle.load(f)
                print(f"✅ RL policy loaded from {self.policy_path}")
            except Exception as e:
                print(f"⚠️ Failed to load RL policy: {e}. Using default policy.")
                self._initialize_default_policy()
        else:
            self._initialize_default_policy()

    def _initialize_default_policy(self) -> None:
        """Create a default policy based on model probability confidence."""
        for state_idx in range(self.num_bins):
            probability = state_idx / float(self.num_bins - 1)
            self.q_table[state_idx, 1] = probability * 2.0
            self.q_table[state_idx, 0] = (1.0 - probability) * 2.0

    def save_policy(self) -> None:
        """Save the Q-table policy to disk."""
        try:
            self.policy_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.policy_path, 'wb') as f:
                pickle.dump(self.q_table, f)
            print(f"✅ RL policy saved to {self.policy_path}")
        except Exception as e:
            print(f"⚠️ Could not save RL policy: {e}")

    def state_index(self, probability: float) -> int:
        """Convert a probability into a discrete RL state index."""
        clipped = float(np.clip(probability, 0.0, 1.0))
        return int(np.floor(clipped * (self.num_bins - 1)))

    def select_action(self, probability: float) -> int:
        """Select an action from the current state using a small amount of exploration."""
        state_idx = self.state_index(probability)
        if np.random.rand() < self.exploration_rate:
            return int(np.random.choice([0, 1]))
        q_values = self.q_table[state_idx]
        return int(np.argmax(q_values))

    def compute_reward(
        self,
        action: int,
        actual_label: Optional[int] = None,
        probability: Optional[float] = None,
        recursion_depth: int = 0,
    ) -> float:
        """Compute reward using actual outcome or probability confidence."""
        penalty = recursion_depth * self.penalty_factor
        if actual_label is not None:
            if action == actual_label:
                return 10.0 - penalty
            if action == 1 and actual_label == 0:
                return -5.0 - penalty
            return -10.0 - penalty

        if probability is None:
            return -penalty

        confidence = probability if action == 1 else 1.0 - probability
        return confidence * 5.0 - penalty

    def _should_recheck(
        self,
        probability: float,
        action: int,
        recursion_depth: int,
    ) -> bool:
        """Decide whether the agent should perform another recursive check."""
        if recursion_depth >= self.max_recursive_checks:
            return False

        state_idx = self.state_index(probability)
        value_diff = abs(self.q_table[state_idx, 1] - self.q_table[state_idx, 0])
        if value_diff < 0.5 or 0.45 < probability < 0.55:
            return True

        return False

    def recursive_decision(
        self,
        probability: float,
        recursion_depth: int = 0,
    ) -> Tuple[int, Dict[str, Any]]:
        """Run recursive decision checks with penalty until a stable action is reached."""
        action = self.select_action(probability)
        penalty = recursion_depth * self.penalty_factor

        if self._should_recheck(probability, action, recursion_depth):
            return self.recursive_decision(probability, recursion_depth + 1)

        return action, {
            'recursive_checks': recursion_depth,
            'penalty': penalty,
            'state_index': self.state_index(probability),
            'probability': probability,
            'action': action,
        }

    def decide(self, probability: float) -> Dict[str, Any]:
        """Return an RL-enhanced decision based on model probability."""
        action, info = self.recursive_decision(probability)
        return {
            'action': action,
            'action_label': 'Claim' if action == 1 else 'No Claim',
            'probability': probability,
            'recursive_checks': info['recursive_checks'],
            'penalty': info['penalty'],
            'state_index': info['state_index'],
            'adjusted_threshold': 0.5 if action == 1 else 0.5,
        }

    def train_from_outcomes(self, probabilities: np.ndarray, labels: np.ndarray) -> None:
        """Train the RL policy from model probabilities and actual labels."""
        q_sum = np.zeros((self.num_bins, 2), dtype=np.float32)
        q_count = np.zeros((self.num_bins, 2), dtype=np.int32)

        for probability, label in zip(probabilities.flatten(), labels.flatten()):
            state_idx = self.state_index(float(probability))
            for action in (0, 1):
                reward = self.compute_reward(action, actual_label=int(label), recursion_depth=0)
                q_sum[state_idx, action] += reward
                q_count[state_idx, action] += 1

        mask = q_count > 0
        self.q_table[mask] = q_sum[mask] / q_count[mask]
        self.save_policy()

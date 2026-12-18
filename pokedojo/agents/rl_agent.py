"""RL agent loader supporting pure-Python checkpoints and optional MaskablePPO."""

from __future__ import annotations

import random
from pathlib import Path
from typing import Optional, Sequence

from ..actions import decode_battle_action
from ..battle import Battle
from ..draft import DraftManager
from ..engine import encode_battle_observation, encode_draft_observation
from ..models import Action
from ..rl.pure_rl import MaskedPolicy
from .base import BaseAgent
from .random_agent import RandomAgent


class RLAgent(BaseAgent):
    """Wraps a trained RL checkpoint (pure-Python JSON policy or sb3-contrib MaskablePPO)."""

    def __init__(
        self,
        name: str,
        model_path: Optional[Path] = None,
        deterministic: bool = False,
    ) -> None:
        super().__init__(name)
        self.model_path = Path(model_path) if model_path is not None else None
        self.deterministic = deterministic
        self.backend = "random_fallback"
        self.policy: Optional[MaskedPolicy] = None
        self.sb3_model = None
        self._fallback = RandomAgent(name=name)

        if self.model_path is not None and self.model_path.exists():
            if self.model_path.suffix == ".json":
                self.policy = MaskedPolicy.load(self.model_path)
                self.backend = "pure_rl"
            elif self.model_path.suffix == ".zip":
                try:
                    from sb3_contrib import MaskablePPO  # type: ignore

                    self.sb3_model = MaskablePPO.load(str(self.model_path))
                    self.backend = "maskable_ppo"
                except ImportError:
                    self.backend = "random_fallback"

    def _predict(self, obs: Sequence[float], mask: Sequence[bool], rng: random.Random) -> int:
        if self.backend == "pure_rl" and self.policy is not None:
            return self.policy.select_action(obs, mask, rng=rng, deterministic=self.deterministic)
        if self.backend == "maskable_ppo" and self.sb3_model is not None:
            import numpy as np  # type: ignore

            action, _ = self.sb3_model.predict(
                np.asarray(obs, dtype=np.float32),
                action_masks=np.asarray(mask, dtype=bool),
                deterministic=self.deterministic,
            )
            return int(action)
        valid = [i for i, ok in enumerate(mask) if ok]
        return rng.choice(valid)

    def select_draft_pick(
        self,
        draft: DraftManager,
        player_id: int,
        mask: Sequence[bool],
        rng: random.Random,
    ) -> int:
        if self.backend == "random_fallback":
            return self._fallback.select_draft_pick(draft, player_id, mask, rng)
        obs = encode_draft_observation(draft, player_id)
        return self._predict(obs, mask, rng)

    def select_battle_action(
        self,
        battle: Battle,
        side: int,
        mask: Sequence[bool],
        rng: random.Random,
    ) -> Action:
        if self.backend == "random_fallback":
            return self._fallback.select_battle_action(battle, side, mask, rng)
        obs = encode_battle_observation(battle, side)
        idx = self._predict(obs, mask, rng)
        return decode_battle_action(idx)

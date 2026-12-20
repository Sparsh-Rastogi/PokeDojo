"""RL agent loader supporting pure-Python A2C checkpoints and optional MaskablePPO."""

from __future__ import annotations

import random
from pathlib import Path
from typing import Optional, Sequence

from ..actions import decode_slot_action
from ..battle import Battle
from ..draft import DraftManager
from ..engine import encode_draft_observation, encode_slot_observation
from ..models import Action
from ..rl.features import ACTION_FEAT_DIM
from ..rl.pure_rl import CHECKPOINT_FORMAT, MaskedPolicy
from .base import BaseAgent
from .random_agent import RandomAgent


class RLAgent(BaseAgent):
    """Wraps a trained RL checkpoint (pure-Python A2C JSON or sb3-contrib MaskablePPO)."""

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
                pol = MaskedPolicy.load(self.model_path)
                if pol.format == CHECKPOINT_FORMAT and len(pol.w_battle) == ACTION_FEAT_DIM:
                    self.policy = pol
                    self.backend = "pure_a2c"
                else:
                    self.backend = "incompatible_checkpoint"
            elif self.model_path.suffix == ".zip":
                try:
                    from sb3_contrib import MaskablePPO  # type: ignore

                    self.sb3_model = MaskablePPO.load(str(self.model_path))
                    self.backend = "maskable_ppo"
                except ImportError:
                    self.backend = "random_fallback"

    def select_draft_pick(
        self,
        draft: DraftManager,
        player_id: int,
        mask: Sequence[bool],
        rng: random.Random,
    ) -> int:
        if self.backend == "pure_a2c" and self.policy is not None:
            return self.policy.select_draft_pick(draft, player_id, mask, rng, deterministic=self.deterministic)
        if self.backend == "maskable_ppo" and self.sb3_model is not None:
            import numpy as np  # type: ignore

            obs = encode_draft_observation(draft, player_id)
            action, _ = self.sb3_model.predict(
                np.asarray(obs, dtype=np.float32),
                action_masks=np.asarray(mask, dtype=bool),
                deterministic=self.deterministic,
            )
            return int(action)
        return self._fallback.select_draft_pick(draft, player_id, mask, rng)

    def select_slot_action(
        self,
        battle: Battle,
        side: int,
        actor_slot: int,
        mask: Sequence[bool],
        rng: random.Random,
    ) -> Action:
        if self.backend == "pure_a2c" and self.policy is not None:
            idx = self.policy.select_battle_action(
                battle, side, actor_slot, mask, rng, deterministic=self.deterministic
            )
            return decode_slot_action(idx, actor_slot)
        if self.backend == "maskable_ppo" and self.sb3_model is not None:
            import numpy as np  # type: ignore

            obs = encode_slot_observation(battle, side, actor_slot)
            action, _ = self.sb3_model.predict(
                np.asarray(obs, dtype=np.float32),
                action_masks=np.asarray(mask, dtype=bool),
                deterministic=self.deterministic,
            )
            return decode_slot_action(int(action), actor_slot)
        return self._fallback.select_slot_action(battle, side, actor_slot, mask, rng)

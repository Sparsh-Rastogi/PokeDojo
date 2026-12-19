"""Agent wrapper for the Hierarchical PPO v3 bot `rl_bitconjurer` (fast NumPy inference)."""

from __future__ import annotations

import random
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

from ..actions import decode_slot_action, legal_indices
from ..battle import Battle
from ..draft import DraftManager
from ..models import Action
from ..rl.bitconjurer import (
    HierarchicalPPOModel,
    OPT_CONSERVE_REST,
    RoundPlan,
    _np_log_softmax,
    build_option_masks,
    extract_draft_cands_v2,
    extract_manager_state_and_opt_feats,
    extract_worker_action_features,
)
from ..rl.features import extract_state_features
from .base import BaseAgent
from .random_agent import RandomAgent


class BitConjurerAgent(BaseAgent):
    """Loads models/rl_bitconjurer.pt and runs fast NumPy H-PPO v3 inference."""

    def __init__(
        self,
        name: str = "RL-BitConjurer",
        model_path: Optional[Path] = None,
        deterministic: bool = True,
    ) -> None:
        super().__init__(name)
        self.model_path = Path(model_path) if model_path is not None else None
        self.deterministic = deterministic
        self.backend = "random_fallback"
        self.model: Optional[HierarchicalPPOModel] = None
        self.metadata = {}
        self._fallback = RandomAgent(name=name)
        self._plan = RoundPlan()

        if self.model_path is not None and self.model_path.exists():
            try:
                self.model, self.metadata = HierarchicalPPOModel.load(self.model_path)
                self.backend = "hier_ppo_v6"
            except Exception as exc:  # pragma: no cover
                print(f"[BitConjurerAgent] Failed to load {self.model_path}: {exc}")
                self.backend = "random_fallback"

    def select_draft_pick(
        self,
        draft: DraftManager,
        player_id: int,
        mask: Sequence[bool],
        rng: random.Random,
    ) -> int:
        if self.backend != "hier_ppo_v6" or self.model is None:
            return self._fallback.select_draft_pick(draft, player_id, mask, rng)

        valid = [i for i in legal_indices(mask) if i < draft.data.pool_size]
        if len(valid) <= 1:
            return valid[0]

        cands = np.asarray(extract_draft_cands_v2(draft, player_id, valid), dtype=np.float32)
        logits, _ = self.model.np_draft(cands, need_val=False)
        if self.deterministic:
            return valid[int(np.argmax(logits))]
        probs = np.exp(_np_log_softmax(logits))
        probs /= probs.sum()
        return valid[int(np.random.choice(len(valid), p=probs))]

    def select_slot_action(
        self,
        battle: Battle,
        side: int,
        actor_slot: int,
        mask: Sequence[bool],
        rng: random.Random,
    ) -> Action:
        if self.backend != "hier_ppo_v6" or self.model is None:
            return self._fallback.select_slot_action(battle, side, actor_slot, mask, rng)

        self._plan.ensure_fresh(battle, side, actor_slot)
        valid_all = legal_indices(mask)
        if len(valid_all) <= 1:
            idx = valid_all[0]
            self._plan.record(battle, side, actor_slot, OPT_CONSERVE_REST, idx)
            return decode_slot_action(idx, actor_slot)

        opt_mask, opt_actions = build_option_masks(battle, side, actor_slot, mask)
        base_s = extract_state_features(battle, side)
        s_h, opt_feats, _ = extract_manager_state_and_opt_feats(
            battle, side, actor_slot, base_s, opt_actions, self._plan
        )
        m_logits, _ = self.model.np_manager(s_h, opt_feats, np.asarray(opt_mask, dtype=bool), need_val=False)
        if self.deterministic:
            opt_id = int(np.argmax(m_logits))
        else:
            m_probs = np.exp(_np_log_softmax(m_logits))
            m_probs /= m_probs.sum()
            opt_id = int(np.random.choice(len(opt_mask), p=m_probs))

        a_valid = opt_actions[opt_id]
        if len(a_valid) == 1:
            idx = a_valid[0]
        else:
            af = np.asarray(
                [extract_worker_action_features(battle, side, actor_slot, i, self._plan) for i in a_valid],
                dtype=np.float32,
            )
            w_logits, _ = self.model.np_worker(np.asarray(base_s, dtype=np.float32), opt_id, af, need_val=False)
            if self.deterministic:
                k = int(np.argmax(w_logits))
            else:
                w_probs = np.exp(_np_log_softmax(w_logits))
                w_probs /= w_probs.sum()
                k = int(np.random.choice(len(a_valid), p=w_probs))
            idx = a_valid[k]

        self._plan.record(battle, side, actor_slot, opt_id, idx)
        return decode_slot_action(idx, actor_slot)

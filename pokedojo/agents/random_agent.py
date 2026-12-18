"""Masked uniform random baseline agent."""

from __future__ import annotations

import random
from typing import Sequence

from ..actions import decode_battle_action, legal_indices
from ..battle import Battle
from ..draft import DraftManager
from ..models import Action
from .base import BaseAgent


class RandomAgent(BaseAgent):
    def __init__(self, name: str = "Random Bot") -> None:
        super().__init__(name)

    def select_draft_pick(
        self,
        draft: DraftManager,
        player_id: int,
        mask: Sequence[bool],
        rng: random.Random,
    ) -> int:
        choices = [i for i in legal_indices(mask) if i < draft.data.pool_size]
        return rng.choice(choices)

    def select_battle_action(
        self,
        battle: Battle,
        side: int,
        mask: Sequence[bool],
        rng: random.Random,
    ) -> Action:
        choices = legal_indices(mask)
        return decode_battle_action(rng.choice(choices))

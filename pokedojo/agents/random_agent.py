"""Masked uniform random baseline agent for PokeDojo v3."""

from __future__ import annotations

import random
from typing import Sequence

from ..actions import decode_slot_action, legal_indices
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

    def select_slot_action(
        self,
        battle: Battle,
        side: int,
        actor_slot: int,
        mask: Sequence[bool],
        rng: random.Random,
    ) -> Action:
        choices = legal_indices(mask)
        return decode_slot_action(rng.choice(choices), actor_slot)

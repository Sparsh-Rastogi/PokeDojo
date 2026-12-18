"""Base agent interface for PokeDojo."""

from __future__ import annotations

import random
from abc import ABC, abstractmethod
from typing import List, Sequence

from ..battle import Battle
from ..draft import DraftManager
from ..models import Action


class BaseAgent(ABC):
    def __init__(self, name: str) -> None:
        self.name = name

    @abstractmethod
    def select_draft_pick(
        self,
        draft: DraftManager,
        player_id: int,
        mask: Sequence[bool],
        rng: random.Random,
    ) -> int:
        raise NotImplementedError

    @abstractmethod
    def select_battle_action(
        self,
        battle: Battle,
        side: int,
        mask: Sequence[bool],
        rng: random.Random,
    ) -> Action:
        raise NotImplementedError

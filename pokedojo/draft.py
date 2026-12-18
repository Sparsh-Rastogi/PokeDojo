"""Snake draft manager for PokeDojo."""

from __future__ import annotations

from typing import List, Optional, Sequence

from .actions import compute_draft_mask
from .config import GameData


class DraftManager:
    """Manages the 10-pick snake draft across 5 players from the 14-Pokemon pool."""

    def __init__(self, data: GameData, snake_order: Optional[Sequence[int]] = None) -> None:
        self.data = data
        self.num_players = data.config.draft.num_players
        self.team_size = data.config.draft.team_size
        self.snake_order = tuple(snake_order) if snake_order is not None else data.config.draft.snake_order
        self.reset()

    def reset(self) -> None:
        self.pick_index: int = 0
        self.picked_set: set[int] = set()
        self.picks: List[List[int]] = [[] for _ in range(self.num_players)]
        self.pick_history: List[tuple[int, int]] = []  # (player_id, pokemon_id)

    @property
    def done(self) -> bool:
        return self.pick_index >= len(self.snake_order)

    @property
    def current_player(self) -> Optional[int]:
        if self.done:
            return None
        return self.snake_order[self.pick_index]

    @property
    def available_ids(self) -> List[int]:
        return [p.id for p in self.data.pokemon if p.id not in self.picked_set]

    @property
    def unpicked_ids(self) -> List[int]:
        return self.available_ids

    def action_mask(self) -> List[bool]:
        if self.done:
            return [False] * 27
        return compute_draft_mask(self.available_ids, self.data.pool_size)

    def make_pick(self, pokemon_id: int) -> int:
        if self.done:
            raise RuntimeError("Draft is already complete.")
        if pokemon_id not in self.data.pokemon_by_id:
            raise ValueError(f"Unknown pokemon_id: {pokemon_id}")
        if pokemon_id in self.picked_set:
            raise ValueError(f"Pokemon {pokemon_id} has already been drafted.")

        player_id = self.snake_order[self.pick_index]
        self.picks[player_id].append(pokemon_id)
        self.picked_set.add(pokemon_id)
        self.pick_history.append((player_id, pokemon_id))
        self.pick_index += 1
        return player_id

    def get_team_templates(self, player_id: int):
        return [self.data.get_pokemon(pid) for pid in self.picks[player_id]]

    def get_all_teams(self) -> List[List[int]]:
        return [list(team) for team in self.picks]

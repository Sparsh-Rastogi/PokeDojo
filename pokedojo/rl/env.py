"""Gymnasium environments for PokeDojo (Stage 1 single battle + Stage 2 unified).

Requires optional dependencies: gymnasium, numpy (and sb3-contrib for MaskablePPO).
"""

from __future__ import annotations

import random
from typing import Any, List, Optional, Sequence, Tuple

try:
    import gymnasium as gym
    from gymnasium import spaces
    import numpy as np
except ImportError as exc:  # pragma: no cover - optional dependency
    gym = None  # type: ignore
    spaces = None  # type: ignore
    np = None  # type: ignore
    _IMPORT_ERROR = exc
else:
    _IMPORT_ERROR = None

from ..actions import OBS_DIM, TOTAL_ACTION_COUNT, decode_battle_action
from ..agents.heuristic_agent import HeuristicBot
from ..agents.random_agent import RandomAgent
from ..battle import Battle
from ..config import GameData, load_game_data
from ..draft import DraftManager
from ..engine import encode_battle_observation, encode_draft_observation
from ..tournament import Tournament


def _require_gym() -> None:
    if gym is None or np is None:
        raise ImportError(
            "Gymnasium environments require `gymnasium` and `numpy`. "
            "Install them with: pip install -r requirements.txt"
        ) from _IMPORT_ERROR


class SingleBattleEnv(gym.Env if gym else object):  # type: ignore[misc]
    """Stage 1 curriculum env: single 2v2 battle with random teams."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        data: Optional[GameData] = None,
        opponent=None,
        seed: Optional[int] = None,
    ) -> None:
        _require_gym()
        super().__init__()
        self.data = data if data is not None else load_game_data()
        self.opponent = opponent if opponent is not None else HeuristicBot()
        self.rng = random.Random(seed)
        self.action_space = spaces.Discrete(TOTAL_ACTION_COUNT)
        self.observation_space = spaces.Box(
            low=0.0, high=1.0, shape=(OBS_DIM,), dtype=np.float32
        )
        self.battle: Optional[Battle] = None

    def action_masks(self):
        assert self.battle is not None
        return np.asarray(self.battle.action_mask(0), dtype=bool)

    def reset(self, *, seed: Optional[int] = None, options: Optional[dict] = None):
        if seed is not None:
            self.rng.seed(seed)
        pool = [p.id for p in self.data.pokemon]
        picked = self.rng.sample(pool, 4)
        self.battle = Battle.from_ids(self.data, picked[:2], picked[2:], rng=self.rng)
        obs = np.asarray(encode_battle_observation(self.battle, 0), dtype=np.float32)
        return obs, {"action_mask": self.action_masks()}

    def step(self, action: int):
        assert self.battle is not None
        mask1 = self.battle.action_mask(1)
        a1 = self.opponent.select_battle_action(self.battle, 1, mask1, self.rng)
        own_max = max(1, self.battle.team_max_hp(0))
        opp_max = max(1, self.battle.team_max_hp(1))
        res = self.battle.step(decode_battle_action(int(action)), a1)

        rw = self.data.config.rewards
        reward = (
            rw.hp_shaping_weight * (res.hp_removed_by_side[1] / opp_max)
            - rw.hp_shaping_weight * (res.hp_removed_by_side[0] / own_max)
        )
        if res.done:
            if res.is_draw:
                reward += rw.match_draw
            elif res.winner == 0:
                reward += rw.match_win
            else:
                reward += rw.match_loss

        obs = np.asarray(encode_battle_observation(self.battle, 0), dtype=np.float32)
        info = {"action_mask": self.action_masks(), "winner": res.winner, "is_draw": res.is_draw}
        return obs, float(reward), res.done, False, info


class PokeDojoEnv(gym.Env if gym else object):  # type: ignore[misc]
    """Stage 2 unified env: full Snake Draft -> Round-Robin Tournament.

    Matches not involving the learning agent are simulated with fixed opponents
    (HeuristicBot or RandomAgent). The agent's draft seat (0..4) is randomized
    every episode.
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        data: Optional[GameData] = None,
        opponents: Optional[Sequence[Any]] = None,
        seed: Optional[int] = None,
    ) -> None:
        _require_gym()
        super().__init__()
        self.data = data if data is not None else load_game_data()
        self.opponents_pool = list(opponents) if opponents else [HeuristicBot(), RandomAgent()]
        self.rng = random.Random(seed)
        self.action_space = spaces.Discrete(TOTAL_ACTION_COUNT)
        self.observation_space = spaces.Box(
            low=0.0, high=1.0, shape=(OBS_DIM,), dtype=np.float32
        )
        self.phase = "draft"
        self.agent_seat = 0
        self.players: List[Any] = []
        self.draft: Optional[DraftManager] = None
        self.tournament: Optional[Tournament] = None
        self.agent_matches: List[Tuple[int, int]] = []
        self.current_match_idx = 0
        self.current_opp_id = 1
        self.battle: Optional[Battle] = None

    def _current_obs_and_mask(self):
        if self.phase == "draft":
            assert self.draft is not None
            obs = encode_draft_observation(self.draft, self.agent_seat)
            mask = self.draft.action_mask()
        else:
            assert self.battle is not None
            obs = encode_battle_observation(self.battle, 0, draft=self.draft, player_id=self.agent_seat)
            mask = self.battle.action_mask(0)
        return np.asarray(obs, dtype=np.float32), np.asarray(mask, dtype=bool)

    def action_masks(self):
        return self._current_obs_and_mask()[1]

    def _advance_draft_to_agent_or_battle(self) -> None:
        assert self.draft is not None
        while not self.draft.done and self.draft.current_player != self.agent_seat:
            pid = self.draft.current_player
            choice = self.players[pid].select_draft_pick(
                self.draft, pid, self.draft.action_mask(), self.rng
            )
            self.draft.make_pick(choice)

        if self.draft.done:
            self._start_tournament_phase()

    def _start_tournament_phase(self) -> None:
        assert self.draft is not None
        teams = self.draft.get_all_teams()
        names = [f"P{i + 1}" for i in range(self.data.config.draft.num_players)]
        self.tournament = Tournament(self.data, names, teams, rng=self.rng)
        self.agent_matches = []

        # Simulate all non-agent matches immediately; queue agent matches.
        for pa, pb in self.tournament.schedule:
            if pa == self.agent_seat or pb == self.agent_seat:
                self.agent_matches.append((pa, pb))
            else:
                b = Battle.from_ids(self.data, teams[pa], teams[pb], rng=self.rng)
                while not b.done:
                    a0 = self.players[pa].select_battle_action(b, 0, b.action_mask(0), self.rng)
                    a1 = self.players[pb].select_battle_action(b, 1, b.action_mask(1), self.rng)
                    b.step(a0, a1)
                self.tournament.record_match(
                    pa, pb, b.winner, b.is_draw,
                    b.round_number, b.team_hp_pct_sum(0), b.team_hp_pct_sum(1)
                )

        self.phase = "battle"
        self.current_match_idx = 0
        self._open_next_agent_match()

    def _open_next_agent_match(self) -> None:
        assert self.draft is not None
        pa, pb = self.agent_matches[self.current_match_idx]
        self.current_opp_id = pb if pa == self.agent_seat else pa
        self.battle = Battle.from_ids(
            self.data,
            self.draft.picks[self.agent_seat],
            self.draft.picks[self.current_opp_id],
            rng=self.rng,
        )

    def reset(self, *, seed: Optional[int] = None, options: Optional[dict] = None):
        if seed is not None:
            self.rng.seed(seed)
        n = self.data.config.draft.num_players
        self.agent_seat = self.rng.randrange(n)
        self.players = [
            None if i == self.agent_seat else self.rng.choice(self.opponents_pool)
            for i in range(n)
        ]
        self.draft = DraftManager(self.data)
        self.phase = "draft"
        self.battle = None
        self.tournament = None
        self._advance_draft_to_agent_or_battle()
        obs, mask = self._current_obs_and_mask()
        return obs, {"action_mask": mask, "phase": self.phase, "seat": self.agent_seat}

    def step(self, action: int):
        rw = self.data.config.rewards
        if self.phase == "draft":
            assert self.draft is not None
            self.draft.make_pick(int(action))
            reward = 0.0
            if rw.synergy_bonus > 0 and len(self.draft.picks[self.agent_seat]) == 2:
                t0 = self.data.get_pokemon(self.draft.picks[self.agent_seat][0]).type
                t1 = self.data.get_pokemon(self.draft.picks[self.agent_seat][1]).type
                if t0 != t1:
                    reward += rw.synergy_bonus
            self._advance_draft_to_agent_or_battle()
            obs, mask = self._current_obs_and_mask()
            return obs, float(reward), False, False, {"action_mask": mask, "phase": self.phase}

        # Battle phase
        assert self.battle is not None and self.tournament is not None
        opp = self.players[self.current_opp_id]
        a1 = opp.select_battle_action(self.battle, 1, self.battle.action_mask(1), self.rng)
        own_max = max(1, self.battle.team_max_hp(0))
        opp_max = max(1, self.battle.team_max_hp(1))
        res = self.battle.step(decode_battle_action(int(action)), a1)

        reward = (
            rw.hp_shaping_weight * (res.hp_removed_by_side[1] / opp_max)
            - rw.hp_shaping_weight * (res.hp_removed_by_side[0] / own_max)
        )
        terminated = False
        if res.done:
            if res.is_draw:
                reward += rw.match_draw
            elif res.winner == 0:
                reward += rw.match_win
            else:
                reward += rw.match_loss

            pa, pb = self.agent_matches[self.current_match_idx]
            if pa == self.agent_seat:
                self.tournament.record_match(
                    pa, pb, self.battle.winner, self.battle.is_draw,
                    self.battle.round_number, self.battle.team_hp_pct_sum(0), self.battle.team_hp_pct_sum(1)
                )
            else:
                rev_w = None if self.battle.winner is None else (1 - self.battle.winner)
                self.tournament.record_match(
                    pa, pb, rev_w, self.battle.is_draw,
                    self.battle.round_number, self.battle.team_hp_pct_sum(1), self.battle.team_hp_pct_sum(0)
                )

            self.current_match_idx += 1
            if self.current_match_idx >= len(self.agent_matches):
                terminated = True
                if self.tournament.winner_id == self.agent_seat:
                    reward += rw.tournament_win
            else:
                self._open_next_agent_match()

        obs, mask = self._current_obs_and_mask()
        return obs, float(reward), terminated, False, {"action_mask": mask, "phase": self.phase}

"""Decoupled GameEngine + normalized 151-dim observation encoder for PokeDojo v3."""

from __future__ import annotations

import random
from typing import Callable, List, Optional, Sequence, Tuple

from .actions import DRAFT_ACTION_COUNT, OBS_DIM, decode_slot_action
from .battle import Battle
from .config import GameData, load_game_data
from .draft import DraftManager
from .models import Action, RoundResult
from .tournament import MatchRecord, PlayerStanding, Tournament


def encode_draft_observation(draft: DraftManager, player_id: int) -> List[float]:
    """Build normalized 151-dim observation vector during the draft phase."""
    obs = [0.0] * OBS_DIM
    obs[0] = 0.0
    picked = draft.picked_set
    own_set = set(draft.picks[player_id])

    for pid in range(DRAFT_ACTION_COUNT):
        obs[1 + pid] = 0.0 if pid in picked else 1.0
    obs[22] = draft.pick_index / max(1, len(draft.snake_order))
    for pid in own_set:
        if pid < DRAFT_ACTION_COUNT:
            obs[23 + pid] = 1.0
    for pid in picked - own_set:
        if pid < DRAFT_ACTION_COUNT:
            obs[44 + pid] = 1.0
    return obs


def encode_slot_observation(
    battle: Battle,
    side: int,
    actor_slot: int,
    draft: Optional[DraftManager] = None,
    player_id: Optional[int] = None,
) -> List[float]:
    """Build normalized 151-dim observation vector for one Pokemon choosing its action."""
    obs = [0.0] * OBS_DIM
    obs[0] = 1.0

    if draft is not None and player_id is not None:
        picked = draft.picked_set
        own_set = set(draft.picks[player_id])
        for pid in range(DRAFT_ACTION_COUNT):
            obs[1 + pid] = 0.0 if pid in picked else 1.0
        obs[22] = 1.0
        for pid in own_set:
            if pid < DRAFT_ACTION_COUNT:
                obs[23 + pid] = 1.0
        for pid in picked - own_set:
            if pid < DRAFT_ACTION_COUNT:
                obs[44 + pid] = 1.0

    # active_slot_onehot [65..67]
    obs[65 + actor_slot] = 1.0

    own_team = battle.teams[side]
    opp_team = battle.teams[1 - side]
    max_stamina = max(1, battle.cfg.stamina.max)
    turn_cap = max(1, battle.cfg.battle.turn_cap)
    num_types_m1 = max(1, len(battle.data.types) - 1)

    offset = 68
    for poke in (own_team[0], own_team[1], own_team[2], opp_team[0], opp_team[1], opp_team[2]):
        obs[offset + 0] = poke.type_id / num_types_m1
        obs[offset + 1] = poke.speed / 110.0
        obs[offset + 2] = poke.hp_ratio
        obs[offset + 3] = poke.stamina / max_stamina
        obs[offset + 4] = min(1.0, poke.cooldowns[0] / 4.0)
        obs[offset + 5] = min(1.0, poke.cooldowns[1] / 4.0)
        obs[offset + 6] = min(1.0, poke.cooldowns[2] / 4.0)
        obs[offset + 7] = 1.0 if poke.alive else 0.0
        obs[offset + 8] = 1.0 if poke.burn is not None else 0.0
        obs[offset + 9] = 1.0 if poke.poison is not None else 0.0
        obs[offset + 10] = 1.0 if poke.sleeping else 0.0
        obs[offset + 11] = 1.0 if poke.shield is not None else 0.0
        offset += 12

    # Round features [140..141]
    obs[140] = min(1.0, battle.round_number / turn_cap)
    obs[141] = max(0.0, (turn_cap - battle.round_number) / turn_cap)

    # Actor's per-move type matchup vs each opponent [142..150]
    actor = own_team[actor_slot]
    m_idx = 142
    for move in actor.moves:
        for opp_p in opp_team:
            if move.is_attack:
                mod = battle.data.type_modifier(move.type, opp_p.type)
                obs[m_idx] = max(0.0, min(1.0, mod - 0.5))
            else:
                obs[m_idx] = 0.5
            m_idx += 1

    return obs


def collect_team_actions(battle: Battle, side: int, agent, rng: random.Random) -> List[Action]:
    """Ask an agent to queue an action for each of its 3 Pokemon slots."""
    queued: List[Action] = []
    for slot in range(battle.team_size):
        mask = battle.slot_action_mask(side, slot)
        raw = agent.select_slot_action(battle, side=side, actor_slot=slot, mask=mask, rng=rng)
        act = decode_slot_action(raw, slot) if isinstance(raw, int) else raw
        queued.append(act)
    return queued


class GameEngine:
    """Orchestrates a full Draft -> Round-Robin tournament with pluggable agents."""

    def __init__(
        self,
        data: Optional[GameData] = None,
        rng: Optional[random.Random] = None,
    ) -> None:
        self.data = data if data is not None else load_game_data()
        self.rng = rng if rng is not None else random.Random()

    def run_single_battle(
        self,
        team0_ids: Sequence[int],
        team1_ids: Sequence[int],
        agent0,
        agent1,
        rng: Optional[random.Random] = None,
        on_round: Optional[Callable[[Battle, RoundResult], None]] = None,
        on_start: Optional[Callable[[Battle], None]] = None,
    ) -> Tuple[Battle, List[RoundResult]]:
        battle_rng = rng if rng is not None else self.rng
        battle = Battle.from_ids(self.data, team0_ids, team1_ids, rng=battle_rng)
        if on_start:
            on_start(battle)

        results: List[RoundResult] = []
        while not battle.done:
            q0 = collect_team_actions(battle, 0, agent0, battle_rng)
            q1 = collect_team_actions(battle, 1, agent1, battle_rng)
            res = battle.step_round(q0, q1)
            results.append(res)
            if on_round:
                on_round(battle, res)

        return battle, results

    def run_draft(
        self,
        agents: Sequence,
        on_pick: Optional[Callable[[DraftManager, int, int], None]] = None,
        snake_order: Optional[Sequence[int]] = None,
    ) -> DraftManager:
        draft = DraftManager(self.data, snake_order=snake_order, num_players=len(agents))
        while not draft.done:
            pid = draft.current_player
            mask = draft.action_mask()
            choice = agents[pid].select_draft_pick(draft, player_id=pid, mask=mask, rng=self.rng)
            draft.make_pick(choice)
            if on_pick:
                on_pick(draft, pid, choice)
        return draft

    def run_tournament(
        self,
        agents: Sequence,
        on_pick: Optional[Callable[[DraftManager, int, int], None]] = None,
        on_match_start: Optional[Callable[[int, int, int, int, Battle], None]] = None,
        on_round: Optional[Callable[[Battle, RoundResult], None]] = None,
        on_match_end: Optional[Callable[[MatchRecord], None]] = None,
        snake_order: Optional[Sequence[int]] = None,
        record_events: bool = False,
    ) -> Tuple[DraftManager, Tournament, List[PlayerStanding]]:
        draft = self.run_draft(agents, on_pick=on_pick, snake_order=snake_order)
        names = [a.name for a in agents]
        teams = draft.get_all_teams()
        tournament = Tournament(self.data, names, teams, rng=self.rng)

        for m_idx, (pa, pb) in enumerate(tournament.schedule):
            def _start(b: Battle) -> None:
                if on_match_start:
                    on_match_start(m_idx + 1, len(tournament.schedule), pa, pb, b)

            battle, results = self.run_single_battle(
                teams[pa], teams[pb], agents[pa], agents[pb],
                rng=self.rng, on_round=on_round, on_start=_start,
            )
            rec = tournament.record_match(
                player_a=pa,
                player_b=pb,
                battle_winner=battle.winner,
                is_draw=battle.is_draw,
                rounds=battle.round_number,
                hp_pct_a=battle.team_hp_pct_sum(0),
                hp_pct_b=battle.team_hp_pct_sum(1),
                events=(results if record_events else []),
            )
            if on_match_end:
                on_match_end(rec)

        return draft, tournament, tournament.standings()

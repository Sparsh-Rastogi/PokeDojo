"""Round-robin tournament manager with exact tie-breakers from plan.md."""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from itertools import combinations
from typing import Dict, List, Optional, Sequence, Tuple

from .config import GameData


@dataclass
class MatchRecord:
    player_a: int
    player_b: int
    winner: Optional[int]  # player_id or None for draw
    is_draw: bool
    rounds: int
    hp_pct_a: float  # sum of current_hp / max_hp (0.0 to 2.0)
    hp_pct_b: float
    events: list = field(default_factory=list)


@dataclass
class PlayerStanding:
    rank: int
    player_id: int
    name: str
    points: float
    wins: int
    draws: int
    losses: int
    total_hp_pct: float  # sum across all matches (each match 0..2 or normalized 0..1)
    team_ids: Tuple[int, int]


class Tournament:
    """Tracks round-robin schedule, scoring, and tie-breakers."""

    def __init__(
        self,
        data: GameData,
        player_names: Sequence[str],
        teams: Sequence[Sequence[int]],
        rng: Optional[random.Random] = None,
    ) -> None:
        self.data = data
        self.cfg = data.config.tournament
        self.player_names = list(player_names)
        self.num_players = len(self.player_names)
        self.teams = [tuple(t) for t in teams]
        self.rng = rng if rng is not None else random.Random()
        self.schedule: List[Tuple[int, int]] = list(combinations(range(self.num_players), 2))
        self.records: List[MatchRecord] = []
        self._h2h: Dict[Tuple[int, int], float] = {}

    @property
    def done(self) -> bool:
        return len(self.records) >= len(self.schedule)

    def record_match(
        self,
        player_a: int,
        player_b: int,
        battle_winner: Optional[int],
        is_draw: bool,
        rounds: int,
        hp_pct_a: float,
        hp_pct_b: float,
        events: Optional[list] = None,
    ) -> MatchRecord:
        if is_draw or battle_winner is None:
            winner_id = None
            pts_a = self.cfg.draw_points
            pts_b = self.cfg.draw_points
        elif battle_winner == 0:
            winner_id = player_a
            pts_a = self.cfg.win_points
            pts_b = self.cfg.loss_points
        else:
            winner_id = player_b
            pts_a = self.cfg.loss_points
            pts_b = self.cfg.win_points

        self._h2h[(player_a, player_b)] = self._h2h.get((player_a, player_b), 0.0) + pts_a
        self._h2h[(player_b, player_a)] = self._h2h.get((player_b, player_a), 0.0) + pts_b

        rec = MatchRecord(
            player_a=player_a,
            player_b=player_b,
            winner=winner_id,
            is_draw=is_draw,
            rounds=rounds,
            hp_pct_a=hp_pct_a,
            hp_pct_b=hp_pct_b,
            events=events if events is not None else [],
        )
        self.records.append(rec)
        return rec

    def _stats(self) -> Dict[int, Dict[str, float]]:
        stats = {
            pid: {"points": 0.0, "wins": 0, "draws": 0, "losses": 0, "hp_pct": 0.0}
            for pid in range(self.num_players)
        }
        for rec in self.records:
            stats[rec.player_a]["hp_pct"] += rec.hp_pct_a
            stats[rec.player_b]["hp_pct"] += rec.hp_pct_b
            if rec.is_draw:
                stats[rec.player_a]["points"] += self.cfg.draw_points
                stats[rec.player_b]["points"] += self.cfg.draw_points
                stats[rec.player_a]["draws"] += 1
                stats[rec.player_b]["draws"] += 1
            elif rec.winner == rec.player_a:
                stats[rec.player_a]["points"] += self.cfg.win_points
                stats[rec.player_a]["wins"] += 1
                stats[rec.player_b]["losses"] += 1
            else:
                stats[rec.player_b]["points"] += self.cfg.win_points
                stats[rec.player_b]["wins"] += 1
                stats[rec.player_a]["losses"] += 1
        return stats

    def standings(self) -> List[PlayerStanding]:
        """Compute ranked standings using plan.md tie-breakers:
        1. Total points
        2. Head-to-head points (direct for 2-way; mini-league among tied players for multi-way)
        3. Sum of remaining team HP % across all matches
        4. Random
        """
        stats = self._stats()

        # Group players by points descending.
        by_points: Dict[float, List[int]] = {}
        for pid in range(self.num_players):
            pts = round(stats[pid]["points"], 6)
            by_points.setdefault(pts, []).append(pid)

        ordered_ids: List[int] = []
        for pts in sorted(by_points.keys(), reverse=True):
            group = by_points[pts]
            if len(group) == 1:
                ordered_ids.extend(group)
                continue

            # Tie-breaker 2: head-to-head points among tied players only.
            h2h_scores: Dict[int, float] = {}
            for p in group:
                h2h_scores[p] = round(
                    sum(self._h2h.get((p, q), 0.0) for q in group if q != p), 6
                )
            subgroups: Dict[float, List[int]] = {}
            for p in group:
                subgroups.setdefault(h2h_scores[p], []).append(p)

            for h2h_pts in sorted(subgroups.keys(), reverse=True):
                sg = subgroups[h2h_pts]
                if len(sg) == 1:
                    ordered_ids.extend(sg)
                    continue
                # Tie-breaker 3: total remaining HP %.
                # Tie-breaker 4: random.
                tie_rand = {p: self.rng.random() for p in sg}
                sg.sort(key=lambda p: (round(stats[p]["hp_pct"], 9), tie_rand[p]), reverse=True)
                ordered_ids.extend(sg)

        return [
            PlayerStanding(
                rank=idx + 1,
                player_id=pid,
                name=self.player_names[pid],
                points=stats[pid]["points"],
                wins=int(stats[pid]["wins"]),
                draws=int(stats[pid]["draws"]),
                losses=int(stats[pid]["losses"]),
                total_hp_pct=stats[pid]["hp_pct"],
                team_ids=self.teams[pid],
            )
            for idx, pid in enumerate(ordered_ids)
        ]

    @property
    def winner_id(self) -> int:
        return self.standings()[0].player_id

"""Milestone 4 evaluation: run full 5-player tournaments and log metrics."""

from __future__ import annotations

import argparse
import random
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from pokedojo.agents import HeuristicBot, RLAgent, RandomAgent
from pokedojo.config import load_game_data
from pokedojo.engine import GameEngine

MODELS_DIR = ROOT / "models"


def _load_tier(tier: str, label: str):
    p_zip = MODELS_DIR / f"ppo_{tier}.zip"
    if p_zip.exists():
        try:
            import sb3_contrib  # noqa: F401
            return RLAgent(label, p_zip, deterministic=True)
        except ImportError:
            pass
    p_json = MODELS_DIR / f"rl_{tier}.json"
    return RLAgent(label, p_json if p_json.exists() else None, deterministic=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate PokeDojo 5-player tournament tiers")
    parser.add_argument("--tournaments", type=int, default=200)
    parser.add_argument("--seed", type=int, default=123)
    args = parser.parse_args()

    data = load_game_data()
    rng = random.Random(args.seed)
    engine = GameEngine(data, rng=rng)

    roster = [
        RandomAgent("Random (P1)"),
        HeuristicBot("Heuristic (P2)"),
        _load_tier("low", "RL-Low (P3)"),
        _load_tier("medium", "RL-Medium (P4)"),
        _load_tier("large", "RL-Large (P5)"),
    ]

    champ_counts = defaultdict(int)
    points_sum = defaultdict(float)
    seat_champ = defaultdict(int)
    pick_counts = defaultdict(int)

    for _ in range(args.tournaments):
        # Shuffle draft seat order so seat bias doesn't confound tier strength.
        seat_perm = list(range(5))
        rng.shuffle(seat_perm)
        seated_agents = [roster[i] for i in seat_perm]

        draft, _, standings = engine.run_tournament(seated_agents)
        for s in standings:
            orig_idx = seat_perm[s.player_id]
            name = roster[orig_idx].name
            points_sum[name] += s.points
            if s.rank == 1:
                champ_counts[name] += 1
                seat_champ[s.player_id] += 1

        for _, pid in draft.pick_history:
            pick_counts[pid] += 1

    print(f"\n=== TOURNAMENT EVALUATION ({args.tournaments} randomized-seat tournaments) ===")
    print(f"{'Agent':<18} {'Backend':<16} {'AvgPts':>7} {'Champ%':>8}")
    print("-" * 54)
    for a in roster:
        backend = a.backend if isinstance(a, RLAgent) else "builtin"
        avg_pts = points_sum[a.name] / args.tournaments
        champ_pct = champ_counts[a.name] / args.tournaments * 100.0
        print(f"{a.name:<18} {backend:<16} {avg_pts:>7.2f} {champ_pct:>7.1f}%")

    print("\n=== CHAMPIONSHIP RATE BY DRAFT SEAT ===")
    for seat in range(5):
        print(f"  Seat {seat + 1}: {seat_champ[seat] / args.tournaments * 100:5.1f}%")

    print("\n=== TOP DRAFT PICK RATES ===")
    ranked_picks = sorted(
        [(pick_counts[p.id] / args.tournaments * 100.0, p.name, p.type) for p in data.pokemon],
        reverse=True,
    )
    for pct, name, ptype in ranked_picks:
        print(f"  {name:<12} ({ptype:<8}): {pct:5.1f}%")


if __name__ == "__main__":
    main()

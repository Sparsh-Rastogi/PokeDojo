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
        RandomAgent("Random"),
        HeuristicBot("Heuristic"),
        _load_tier("low", "RL-Low"),
        _load_tier("medium", "RL-Medium"),
        _load_tier("large", "RL-Large"),
    ]
    bc_path = MODELS_DIR / "rl_bitconjurer.pt"
    if bc_path.exists():
        try:
            from pokedojo.agents.bitconjurer_agent import BitConjurerAgent
            roster.append(BitConjurerAgent("RL-BitConjurer", bc_path, deterministic=True))
        except ImportError:
            pass

    champ_counts = defaultdict(int)
    appear_counts = defaultdict(int)
    points_sum = defaultdict(float)
    seat_champ = defaultdict(int)
    pick_counts = defaultdict(int)
    n_seats = data.config.draft.num_players

    for _ in range(args.tournaments):
        # Sample 5 bots from the roster (if >5) and shuffle draft seat order so seat bias doesn't confound strength.
        seat_perm = rng.sample(range(len(roster)), n_seats)
        rng.shuffle(seat_perm)
        seated_agents = [roster[i] for i in seat_perm]

        draft, _, standings = engine.run_tournament(seated_agents)
        for s in standings:
            orig_idx = seat_perm[s.player_id]
            name = roster[orig_idx].name
            appear_counts[name] += 1
            points_sum[name] += s.points
            if s.rank == 1:
                champ_counts[name] += 1
                seat_champ[s.player_id] += 1

        for _, pid in draft.pick_history:
            pick_counts[pid] += 1

    print(f"\n=== TOURNAMENT EVALUATION ({args.tournaments} randomized-seat {n_seats}-player tournaments) ===")
    print(f"{'Agent':<18} {'Backend':<16} {'Apps':>5} {'AvgPts':>7} {'Champ%':>8}")
    print("-" * 60)
    for a in roster:
        backend = getattr(a, "backend", "builtin")
        apps = max(1, appear_counts[a.name])
        avg_pts = points_sum[a.name] / apps
        champ_pct = champ_counts[a.name] / apps * 100.0
        print(f"{a.name:<18} {backend:<16} {appear_counts[a.name]:>5d} {avg_pts:>7.2f} {champ_pct:>7.1f}%")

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

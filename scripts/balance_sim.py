"""Balance simulation for PokeDojo v3 (21 Pokemon, 3v3 queued rounds)."""

from __future__ import annotations

import argparse
import random
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pokedojo.agents import HeuristicBot, RandomAgent
from pokedojo.battle import Battle
from pokedojo.config import load_game_data
from pokedojo.engine import collect_team_actions


def run_balance_sim(num_battles: int = 3000, policy: str = "heuristic", seed: int = 7) -> None:
    data = load_game_data()
    rng = random.Random(seed)
    agent = HeuristicBot() if policy == "heuristic" else RandomAgent()
    pool = [p.id for p in data.pokemon]

    wins = defaultdict(float)
    games = defaultdict(int)
    total_rounds = 0
    draws = 0
    turn_caps = 0
    aoe_uses = 0
    total_moves = 0

    for _ in range(num_battles):
        sample = rng.sample(pool, 6)
        t0, t1 = sample[:3], sample[3:]
        battle = Battle.from_ids(data, t0, t1, rng=rng)
        while not battle.done:
            q0 = collect_team_actions(battle, 0, agent, rng)
            q1 = collect_team_actions(battle, 1, agent, rng)
            for side, q in ((0, q0), (1, q1)):
                for slot, act in enumerate(q):
                    if not act.is_rest:
                        total_moves += 1
                        if battle.teams[side][slot].moves[act.move_slot].is_aoe:
                            aoe_uses += 1
            battle.step_round(q0, q1)

        total_rounds += battle.round_number
        if battle.is_draw:
            draws += 1
        if battle.round_number >= data.config.battle.turn_cap:
            turn_caps += 1

        for pid in t0:
            games[pid] += 1
            wins[pid] += 0.5 if battle.is_draw else (1.0 if battle.winner == 0 else 0.0)
        for pid in t1:
            games[pid] += 1
            wins[pid] += 0.5 if battle.is_draw else (1.0 if battle.winner == 1 else 0.0)

    rates = sorted(
        [((wins[p.id] / games[p.id] * 100.0) if games[p.id] else 0.0, p.name, p.type, games[p.id]) for p in data.pokemon],
        reverse=True,
    )
    print(f"\n=== BALANCE SIM v3 ({num_battles} 3v3 battles, policy={policy}) ===")
    print(f"Avg rounds: {total_rounds / num_battles:.2f} | Draws: {draws / num_battles * 100:.2f}% | Turn-cap hits: {turn_caps / num_battles * 100:.2f}%")
    print(f"AoE move share: {aoe_uses / max(1, total_moves) * 100:.2f}% of all non-Rest moves")
    print("-" * 52)
    print(f"{'Pokemon':<12} {'Type':<9} {'WinRate':>8} {'Games':>7} {'Flag':>6}")
    print("-" * 52)
    for wr, name, ptype, g in rates:
        flag = "HIGH" if wr > 65 else ("LOW" if wr < 35 else "OK")
        print(f"{name:<12} {ptype:<9} {wr:>7.1f}% {g:>7d} {flag:>6}")


def main() -> None:
    parser = argparse.ArgumentParser(description="PokeDojo v3 balance simulator")
    parser.add_argument("--battles", type=int, default=3000)
    parser.add_argument("--policy", choices=["heuristic", "random", "both"], default="both")
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    if args.policy in ("random", "both"):
        run_balance_sim(args.battles, policy="random", seed=args.seed)
    if args.policy in ("heuristic", "both"):
        run_balance_sim(args.battles, policy="heuristic", seed=args.seed)


if __name__ == "__main__":
    main()

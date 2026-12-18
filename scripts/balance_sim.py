"""Milestone 1.5 Balance Simulation & Stamina Design Verification."""

from __future__ import annotations

import argparse
import random
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pokedojo.actions import REST_ACTION_INDEX, decode_battle_action, legal_indices
from pokedojo.agents import HeuristicBot, RandomAgent
from pokedojo.battle import Battle
from pokedojo.config import load_game_data
from pokedojo.models import Action


def run_balance_sim(num_battles: int = 4000, policy: str = "heuristic", seed: int = 7) -> dict:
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
        sample = rng.sample(pool, 4)
        t0, t1 = sample[:2], sample[2:]
        battle = Battle.from_ids(data, t0, t1, rng=rng)
        while not battle.done:
            a0 = agent.select_battle_action(battle, 0, battle.action_mask(0), rng)
            a1 = agent.select_battle_action(battle, 1, battle.action_mask(1), rng)
            for side, act in ((0, a0), (1, a1)):
                if not act.is_rest:
                    m = battle.teams[side][act.actor_slot].moves[act.move_slot]
                    total_moves += 1
                    if m.is_aoe:
                        aoe_uses += 1
            battle.step(a0, a1)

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

    rates = []
    for p in data.pokemon:
        g = games[p.id]
        wr = (wins[p.id] / g * 100.0) if g else 0.0
        rates.append((wr, p.name, p.type, g))
    rates.sort(reverse=True)

    print(f"\n=== BALANCE SIM ({num_battles} battles, policy={policy}) ===")
    print(f"Avg rounds: {total_rounds / num_battles:.2f} | Draws: {draws / num_battles * 100:.2f}% | Turn-cap hits: {turn_caps / num_battles * 100:.2f}%")
    print(f"AoE move share: {aoe_uses / max(1, total_moves) * 100:.2f}% of all non-Rest moves")
    print("-" * 52)
    print(f"{'Pokemon':<12} {'Type':<9} {'WinRate':>8} {'Games':>7} {'Flag':>6}")
    print("-" * 52)
    for wr, name, ptype, g in rates:
        flag = "HIGH" if wr > 65 else ("LOW" if wr < 35 else "OK")
        print(f"{name:<12} {ptype:<9} {wr:>7.1f}% {g:>7d} {flag:>6}")

    return {"rates": rates, "avg_rounds": total_rounds / num_battles, "draws": draws}


def _pick_best_attack(battle: Battle, side: int, actor_slot: int, rng: random.Random) -> Action:
    """Pick the highest expected-damage legal attack for a given actor slot (else Rest)."""
    actor = battle.teams[side][actor_slot]
    opp_team = battle.teams[1 - side]
    mask = battle.action_mask(side)
    best_act = None
    best_ev = -1.0
    for idx in legal_indices(mask):
        if idx == REST_ACTION_INDEX:
            continue
        act = decode_battle_action(idx)
        if act.actor_slot != actor_slot:
            continue
        move = actor.moves[act.move_slot]
        if not move.is_attack:
            continue
        targets = [p for p in opp_team if p.alive] if move.is_aoe else [opp_team[act.target_slot]]
        ev = sum(
            min(t.hp, move.base_damage * battle.data.type_modifier(move.type, t.type))
            for t in targets
        )
        if ev > best_ev:
            best_ev = ev
            best_act = act
    return best_act if best_act is not None else Action.rest()


def run_stamina_test(num_battles: int = 1000, seed: int = 99) -> float:
    """Verify alternating attackers beats spamming one attacker on mirrored teams."""
    data = load_game_data()
    rng = random.Random(seed)
    pool = [p.id for p in data.pokemon]
    alt_wins = 0.0

    for _ in range(num_battles):
        pair = rng.sample(pool, 2)
        battle = Battle.from_ids(data, pair, pair, rng=rng)
        turn = 0
        while not battle.done:
            # Side 0: alternates slot 0 / slot 1 (falls back to living slot)
            pref0 = turn % 2
            if not battle.teams[0][pref0].alive:
                pref0 = 1 - pref0
            a0 = _pick_best_attack(battle, 0, pref0, rng)

            # Side 1: spams slot 0 until fainted, then slot 1
            pref1 = 0 if battle.teams[1][0].alive else 1
            a1 = _pick_best_attack(battle, 1, pref1, rng)

            battle.step(a0, a1)
            turn += 1

        alt_wins += 0.5 if battle.is_draw else (1.0 if battle.winner == 0 else 0.0)

    wr = alt_wins / num_battles * 100.0
    print(f"\n=== STAMINA DESIGN TEST ({num_battles} mirrored battles) ===")
    print(f"Alternating attackers vs Spamming slot 0: {wr:.1f}% win rate")
    return wr


def main() -> None:
    parser = argparse.ArgumentParser(description="PokeDojo balance simulator (Milestone 1.5)")
    parser.add_argument("--battles", type=int, default=4000)
    parser.add_argument("--policy", choices=["heuristic", "random", "both"], default="both")
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    if args.policy in ("random", "both"):
        run_balance_sim(args.battles, policy="random", seed=args.seed)
    if args.policy in ("heuristic", "both"):
        run_balance_sim(args.battles, policy="heuristic", seed=args.seed)
    run_stamina_test(1000, seed=args.seed + 100)


if __name__ == "__main__":
    main()

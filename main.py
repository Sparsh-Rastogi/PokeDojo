"""PokeDojo CLI entry point."""

from __future__ import annotations

import argparse
import random
from pathlib import Path
from typing import List, Optional

from pokedojo.agents import HeuristicBot, HumanCLIAgent, RLAgent, RandomAgent
from pokedojo.cli import (
    render_battle_state,
    render_match_summary,
    render_round_events,
    render_standings,
)
from pokedojo.config import load_game_data
from pokedojo.engine import GameEngine

MODELS_DIR = Path(__file__).resolve().parent / "models"


def _find_model(tier: str) -> Optional[Path]:
    # Prefer MaskablePPO (.zip) if trained and sb3-contrib is installed; otherwise pure-Python (.json).
    zip_path = MODELS_DIR / f"ppo_{tier}.zip"
    if zip_path.exists():
        try:
            import sb3_contrib  # noqa: F401
            return zip_path
        except ImportError:
            pass
    json_path = MODELS_DIR / f"rl_{tier}.json"
    if json_path.exists():
        return json_path
    return None


def build_players(human_name: Optional[str] = None, auto: bool = False) -> List:
    p1 = HeuristicBot("Bot (P1 Proxy)") if auto else HumanCLIAgent(human_name or "You (Player 1)")
    p2 = HeuristicBot("Heuristic Bot")
    p3 = RLAgent("RL-Low (P3)", _find_model("low"))
    p4 = RLAgent("RL-Medium (P4)", _find_model("medium"))
    p5 = RLAgent("RL-Large (P5)", _find_model("large"))
    return [p1, p2, p3, p4, p5]


def run_tournament_cli(seed: Optional[int] = None, auto: bool = False) -> None:
    data = load_game_data()
    rng = random.Random(seed)
    engine = GameEngine(data, rng=rng)
    players = build_players(auto=auto)

    print("=" * 78)
    print("WELCOME TO POKEDOJO — 2v2 RL POKEMON BATTLE ARENA")
    print("=" * 78)
    print("Participants:")
    for idx, p in enumerate(players, start=1):
        extra = f" [{p.backend}]" if isinstance(p, RLAgent) else ""
        print(f"  P{idx}: {p.name}{extra}")

    def on_pick(draft, pid, choice):
        poke = data.get_pokemon(choice)
        print(f"  [Draft #{draft.pick_index:2d}] P{pid + 1} ({players[pid].name}) drafted {poke.name} ({poke.type})")

    def on_match_start(num, total, pa, pb, battle):
        if pa == 0 or pb == 0:
            print(f"\n>>> Match {num}/{total}: {players[pa].name} vs {players[pb].name} <<<")

    def on_round(battle, res):
        # Show round logs for interactive human matches only.
        if not auto:
            render_round_events(res)

    def on_match_end(rec):
        if not auto and (rec.player_a == 0 or rec.player_b == 0):
            print("\nMatch finished!")
        render_match_summary(rec, [p.name for p in players])

    if auto:
        draft, _, standings = engine.run_tournament(players, on_pick=on_pick, on_match_end=on_match_end)
    else:
        # Only log round-by-round events during Player 1's matches.
        draft = engine.run_draft(players, on_pick=on_pick)
        from pokedojo.tournament import Tournament

        names = [p.name for p in players]
        teams = draft.get_all_teams()
        tournament = Tournament(data, names, teams, rng=rng)
        print("\n" + "=" * 78)
        print("ROUND-ROBIN TOURNAMENT BEGINS (10 MATCHES)")
        print("=" * 78)
        for m_idx, (pa, pb) in enumerate(tournament.schedule, start=1):
            is_human = pa == 0 or pb == 0
            if is_human:
                print(f"\n>>> Match {m_idx}/10: {names[pa]} vs {names[pb]} <<<")
            battle, _ = engine.run_single_battle(
                teams[pa],
                teams[pb],
                players[pa],
                players[pb],
                rng=rng,
                on_round=(on_round if is_human else None),
            )
            if is_human:
                render_battle_state(battle, perspective=0 if pa == 0 else 1)
            rec = tournament.record_match(
                player_a=pa,
                player_b=pb,
                battle_winner=battle.winner,
                is_draw=battle.is_draw,
                rounds=battle.round_number,
                hp_pct_a=battle.team_hp_pct_sum(0),
                hp_pct_b=battle.team_hp_pct_sum(1),
            )
            render_match_summary(rec, names)
        standings = tournament.standings()

    render_standings(standings, draft)


def run_quick_battle_cli(opponent_tier: str, seed: Optional[int] = None) -> None:
    data = load_game_data()
    rng = random.Random(seed)
    engine = GameEngine(data, rng=rng)

    opp_map = {
        "random": RandomAgent("Random Bot"),
        "heuristic": HeuristicBot("Heuristic Bot"),
        "low": RLAgent("RL-Low", _find_model("low")),
        "medium": RLAgent("RL-Medium", _find_model("medium")),
        "large": RLAgent("RL-Large", _find_model("large")),
    }
    opp = opp_map[opponent_tier]
    human = HumanCLIAgent("You")

    # Quick mini-draft: human picks 2, opponent picks 2.
    draft = engine.run_draft([human, opp], snake_order=(0, 1, 1, 0))
    print(f"\nStarting Quick 2v2 Battle: {human.name} vs {opp.name}")
    battle, _ = engine.run_single_battle(
        draft.picks[0],
        draft.picks[1],
        human,
        opp,
        rng=rng,
        on_round=lambda b, r: render_round_events(r),
    )
    render_battle_state(battle, perspective=0)
    if battle.is_draw:
        print("\nResult: DRAW!")
    elif battle.winner == 0:
        print("\nResult: YOU WIN!")
    else:
        print(f"\nResult: {opp.name} WINS!")


def main() -> None:
    parser = argparse.ArgumentParser(description="PokeDojo — 2v2 RL Pokemon Battle Arena")
    sub = parser.add_subparsers(dest="command")

    t_cmd = sub.add_parser("tournament", help="Play a full 5-player snake-draft round-robin tournament")
    t_cmd.add_argument("--seed", type=int, default=None, help="Random seed")
    t_cmd.add_argument("--auto", action="store_true", help="Simulate P1 with a Heuristic Bot (non-interactive)")

    q_cmd = sub.add_parser("quick", help="Play a quick 2v2 battle against a chosen AI")
    q_cmd.add_argument("--opponent", choices=["random", "heuristic", "low", "medium", "large"], default="heuristic")
    q_cmd.add_argument("--seed", type=int, default=None, help="Random seed")

    w_cmd = sub.add_parser("web", help="Launch the minimal local HTML web frontend")
    w_cmd.add_argument("--host", default="127.0.0.1", help="Host to bind (default: 127.0.0.1)")
    w_cmd.add_argument("--port", type=int, default=8000, help="Port to bind (default: 8000)")
    w_cmd.add_argument("--no-browser", action="store_true", help="Do not auto-open browser tab")

    args = parser.parse_args()
    if args.command == "quick":
        run_quick_battle_cli(args.opponent, seed=args.seed)
    elif args.command == "web":
        from pokedojo.web import serve

        serve(host=args.host, port=args.port, open_browser=not args.no_browser)
    else:
        seed = getattr(args, "seed", None)
        auto = getattr(args, "auto", False)
        run_tournament_cli(seed=seed, auto=auto)


if __name__ == "__main__":
    main()

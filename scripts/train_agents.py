"""Train pure-Python RL checkpoints (Low / Medium / Large) and save to models/.

Works out of the box with zero external dependencies. For the full sb3-contrib
MaskablePPO curriculum pipeline from plan.md, use scripts/train_ppo.py.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from pokedojo.agents import HeuristicBot, RandomAgent
from pokedojo.config import load_game_data
from pokedojo.rl.pure_rl import PureRLTrainer


def main() -> None:
    parser = argparse.ArgumentParser(description="Train PokeDojo pure-Python RL tiers")
    parser.add_argument("--low", type=int, default=800, help="Stage 1 battles for Low checkpoint")
    parser.add_argument("--medium", type=int, default=5000, help="Total Stage 1 battles for Medium checkpoint")
    parser.add_argument("--large", type=int, default=15000, help="Total Stage 1 battles for Large checkpoint")
    parser.add_argument("--stage2-med", type=int, default=150, help="Stage 2 tournaments for Medium checkpoint")
    parser.add_argument("--stage2-large", type=int, default=450, help="Additional Stage 2 tournaments for Large checkpoint")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    data = load_game_data()
    models_dir = ROOT / "models"
    models_dir.mkdir(exist_ok=True)
    heur = HeuristicBot()
    rand = RandomAgent()
    trainer = PureRLTrainer(data, seed=args.seed)
    t0 = time.time()

    print(f"Training Low tier: {args.low} Stage 1 battles...")
    trainer.train_stage1(args.low, heur, rand, heuristic_prob=0.4, self_play_prob=0.1, snapshot_every=400)
    trainer.save_checkpoint(models_dir / "rl_low.json", tier="low", started_at=t0)
    print(f"  Saved models/rl_low.json ({trainer.total_battle_episodes} battles, {time.time() - t0:.1f}s)")

    delta_med = max(0, args.medium - args.low)
    print(f"Training Medium tier: +{delta_med} Stage 1 battles, +{args.stage2_med} Stage 2 tournaments...")
    trainer.train_stage1(delta_med, heur, rand, heuristic_prob=0.6, self_play_prob=0.25, snapshot_every=1000)
    trainer.train_stage2(args.stage2_med, heur, rand, snapshot_every=75)
    trainer.save_checkpoint(models_dir / "rl_medium.json", tier="medium", started_at=t0)
    print(
        f"  Saved models/rl_medium.json ({trainer.total_battle_episodes} battles, "
        f"{trainer.total_tournament_episodes} tournaments, {time.time() - t0:.1f}s)"
    )

    delta_large = max(0, args.large - args.medium)
    print(f"Training Large tier: +{delta_large} Stage 1 battles, +{args.stage2_large} Stage 2 tournaments...")
    trainer.train_stage1(delta_large, heur, rand, heuristic_prob=0.65, self_play_prob=0.3, snapshot_every=2000)
    trainer.train_stage2(args.stage2_large, heur, rand, snapshot_every=150)
    trainer.save_checkpoint(models_dir / "rl_large.json", tier="large", started_at=t0)
    print(
        f"  Saved models/rl_large.json ({trainer.total_battle_episodes} battles, "
        f"{trainer.total_tournament_episodes} tournaments, {time.time() - t0:.1f}s)"
    )


if __name__ == "__main__":
    main()

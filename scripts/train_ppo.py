"""Curriculum MaskablePPO trainer (Milestone 3 from plan.md).

Requires optional dependencies:
    pip install -r requirements.txt
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def main() -> None:
    try:
        from sb3_contrib import MaskablePPO  # type: ignore
        from sb3_contrib.common.wrappers import ActionMasker  # type: ignore
    except ImportError:
        print(
            "sb3-contrib is not installed.\n"
            "Install optional RL dependencies with:\n"
            "    pip install -r requirements.txt\n"
            "Or run the zero-dependency trainer instead:\n"
            "    python scripts/train_agents.py"
        )
        raise SystemExit(1)

    from pokedojo.config import load_game_data
    from pokedojo.rl.env import PokeDojoEnv, SingleBattleEnv

    parser = argparse.ArgumentParser(description="Train MaskablePPO tiers for PokeDojo")
    parser.add_argument("--low-steps", type=int, default=50_000)
    parser.add_argument("--medium-steps", type=int, default=250_000)
    parser.add_argument("--large-steps", type=int, default=1_000_000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    data = load_game_data()
    models_dir = ROOT / "models"
    models_dir.mkdir(exist_ok=True)

    def mask_fn(env):
        return env.action_masks()

    # Stage 1: Single 2v2 battles with random teams.
    stage1_env = ActionMasker(SingleBattleEnv(data=data, seed=args.seed), mask_fn)
    model = MaskablePPO("MlpPolicy", stage1_env, verbose=1, seed=args.seed)
    model.learn(total_timesteps=args.low_steps)
    model.save(str(models_dir / "ppo_low"))
    print("Saved models/ppo_low.zip")

    # Stage 2: Fine-tune on unified Draft -> Round-Robin tournament loop.
    stage2_env = ActionMasker(PokeDojoEnv(data=data, seed=args.seed + 1), mask_fn)
    model.set_env(stage2_env)

    if args.medium_steps > args.low_steps:
        model.learn(total_timesteps=args.medium_steps - args.low_steps, reset_num_timesteps=False)
    model.save(str(models_dir / "ppo_medium"))
    print("Saved models/ppo_medium.zip")

    if args.large_steps > args.medium_steps:
        model.learn(total_timesteps=args.large_steps - args.medium_steps, reset_num_timesteps=False)
    model.save(str(models_dir / "ppo_large"))
    print("Saved models/ppo_large.zip")


if __name__ == "__main__":
    main()

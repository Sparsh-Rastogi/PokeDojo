"""Train `rl_bitconjurer` using Hierarchical PPO with a 120-second CPU budget."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

# Set single-thread BLAS/OpenMP before importing torch to avoid barrier overhead on tiny MLPs
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from pokedojo.agents import HeuristicBot, RLAgent, RandomAgent
from pokedojo.config import load_game_data
from pokedojo.rl.bitconjurer import BitConjurerTrainer


def main() -> None:
    parser = argparse.ArgumentParser(description="Train rl_bitconjurer (Hierarchical PPO)")
    parser.add_argument("--budget", type=float, default=120.0, help="Wall-clock training budget in seconds")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    data = load_game_data()
    models_dir = ROOT / "models"
    models_dir.mkdir(exist_ok=True)

    opponents = {
        "random": RandomAgent("Random"),
        "heuristic": HeuristicBot("Heuristic"),
        "low": RLAgent("RL-Low", models_dir / "rl_low.json", deterministic=False),
        "medium": RLAgent("RL-Medium", models_dir / "rl_medium.json", deterministic=False),
        "large": RLAgent("RL-Large", models_dir / "rl_large.json", deterministic=False),
    }

    trainer = BitConjurerTrainer(
        data=data,
        seed=args.seed,
        budget_sec=args.budget,
        opponents_map=opponents,
    )
    out_path = models_dir / "rl_bitconjurer.pt"
    trainer.train(out_path)


if __name__ == "__main__":
    main()

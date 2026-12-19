"""Export models/rl_bitconjurer.pt (pokedojo_hier_ppo_v6) to compact JSON for browser JS."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from pokedojo.rl.bitconjurer import CHECKPOINT_FORMAT, HierarchicalPPOModel


def _round_nested(obj, ndigits: int = 5):
    if isinstance(obj, float):
        return round(obj, ndigits)
    if isinstance(obj, list):
        return [_round_nested(x, ndigits) for x in obj]
    return obj


def main() -> None:
    src = ROOT / "models" / "rl_bitconjurer.pt"
    dst = ROOT / "models" / "rl_bitconjurer.json"
    if not src.exists():
        raise SystemExit(f"Missing checkpoint: {src}")

    model, meta = HierarchicalPPOModel.load(src)
    weights = {}
    for k, v in model._np.items():
        if isinstance(v, tuple):
            w, b = v
            weights[k] = [
                _round_nested(w.tolist()),
                None if b is None else _round_nested(b.tolist()),
            ]
        else:
            weights[k] = _round_nested(v.tolist())

    payload = {
        "format": CHECKPOINT_FORMAT,
        "metadata": meta,
        "weights": weights,
    }
    with dst.open("w", encoding="utf-8") as f:
        json.dump(payload, f, separators=(",", ":"))
    print(f"Exported {src.relative_to(ROOT)} -> {dst.relative_to(ROOT)} ({dst.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()

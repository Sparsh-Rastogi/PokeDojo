"""Sync data/ and models/ JSON assets into docs/ for static deployment."""

from __future__ import annotations

import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "docs"


def main() -> None:
    (DOCS / "data").mkdir(parents=True, exist_ok=True)
    (DOCS / "models").mkdir(parents=True, exist_ok=True)

    for fname in ("pokemon.json", "config.json"):
        src = ROOT / "data" / fname
        dst = DOCS / "data" / fname
        shutil.copy2(src, dst)
        print(f"Copied {src.relative_to(ROOT)} -> {dst.relative_to(ROOT)}")

    for tier in ("low", "medium", "large", "bitconjurer"):
        src = ROOT / "models" / f"rl_{tier}.json"
        if src.exists():
            dst = DOCS / "models" / src.name
            shutil.copy2(src, dst)
            print(f"Copied {src.relative_to(ROOT)} -> {dst.relative_to(ROOT)}")

    nojekyll = DOCS / ".nojekyll"
    nojekyll.touch(exist_ok=True)
    print("Static bundle ready in docs/")


if __name__ == "__main__":
    main()

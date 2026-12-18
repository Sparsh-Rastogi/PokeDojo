# PokeDojo — RL-Based 2v2 Pokémon Battle Arena

A complete, data-driven turn-based 2v2 Pokémon battle arena built from [plan.md](plan.md). Five participants draft **2 Pokémon each** from a shared pool of **14** using a snake draft (`P1 → P2 → P3 → P4 → P5 → P5 → P4 → P3 → P2 → P1`), then compete in a **10-match round-robin tournament** with tie-breakers (points → head-to-head → remaining team HP% → random).

The entire game, CLI, heuristic bot, balance simulator, and built-in masked policy-gradient RL trainer run with **Python 3.10+ standard library only** (zero required installs). An optional `gymnasium` + `sb3-contrib` `MaskablePPO` pipeline is also included.

## Quick Start

```bash
# Launch the minimal HTML web frontend (opens http://127.0.0.1:8000)
python main.py web

# Play a full 5-player snake-draft round-robin tournament (interactive CLI)
python main.py

# Non-interactive demo tournament (Bot controls Player 1)
python main.py tournament --auto --seed 42

# Quick 2v2 battle against a specific AI tier
python main.py quick --opponent heuristic
python main.py quick --opponent large
```

## Project Layout

```text
PokeDojo/
├── main.py                      # Playable CLI entry point (tournament & quick modes)
├── data/
│   ├── pokemon.json             # 14 Pokemon, 42 moves, and 12-type chart (balance-tuned)
│   └── config.json              # All tunable battle, stamina, draft, and RL reward constants
├── models/                      # Saved RL checkpoints (rl_*.json or optional ppo_*.zip)
├── pokedojo/
│   ├── config.py                # Typed config & dataset loader
│   ├── models.py                # Move, PokemonState, BurnStatus, Action, RoundResult
│   ├── actions.py               # Discrete(27) encoding, decoding & action masking
│   ├── draft.py                 # Snake-order DraftManager
│   ├── battle.py                # 2v2 simultaneous-turn Battle state machine
│   ├── tournament.py            # Round-robin Tournament with exact tie-breakers
│   ├── engine.py                # Decoupled GameEngine + normalized 86-dim obs encoder
│   ├── cli.py                   # Terminal boards, HP bars, logs & standings
│   ├── agents/
│   │   ├── random_agent.py      # Masked random baseline
│   │   ├── heuristic_agent.py   # Rule-based bot (type coverage, heals, stamina rotation)
│   │   ├── human_agent.py       # Interactive CLI Player 1
│   │   └── rl_agent.py          # Loads pure-Python (.json) or MaskablePPO (.zip) checkpoints
│   └── rl/
│       ├── pure_rl.py           # Zero-dependency masked REINFORCE+baseline trainer
│       └── env.py               # Gymnasium envs (SingleBattleEnv & PokeDojoEnv)
├── scripts/
│   ├── balance_sim.py           # Milestone 1.5 balance sim & stamina rotation test
│   ├── train_agents.py          # Train Low / Medium / Large pure-Python RL checkpoints
│   ├── train_ppo.py             # Optional sb3-contrib MaskablePPO curriculum trainer
│   └── evaluate_tournament.py   # Milestone 4 randomized-seat tournament evaluator
└── tests/
    └── test_engine.py           # Unit tests for mechanics, masking, draft, tie-breakers & RL
```

## Useful Commands

```bash
# Run unit tests
python -m unittest discover -s tests -v

# Run balance simulation + stamina rotation test (Milestone 1.5)
python scripts/balance_sim.py --battles 4000 --policy both

# Retrain built-in RL checkpoints (no extra packages needed)
python scripts/train_agents.py --low 600 --medium 4000 --large 12000 --stage2-med 120 --stage2-large 350

# Evaluate all 5 AI tiers across randomized-seat tournaments (Milestone 4)
python scripts/evaluate_tournament.py --tournaments 200
```

## Optional: `MaskablePPO` (`sb3-contrib`) Pipeline

`main.py` automatically prefers `models/ppo_<tier>.zip` when `sb3-contrib` is installed and falls back to `models/rl_<tier>.json` otherwise.

```bash
pip install -r requirements.txt
python scripts/train_ppo.py --low-steps 50000 --medium-steps 250000 --large-steps 1000000
```

## Deploy Static Site (GitHub Pages / Netlify / Vercel)

The `docs/` folder is a complete standalone browser version (`docs/index.html` + `docs/engine.js` + `docs/data/` + `docs/models/` — ~62 KB of JSON assets, zero backend needed, multi-user automatically).

Whenever you edit `data/` or retrain `models/rl_*.json`, refresh `docs/` with:
```bash
python scripts/build_static.py
```

- **GitHub Pages:** Push the repo → *Settings → Pages → Build and deployment → Source: Deploy from a branch → Branch: `main`, Folder: `/docs`*.
- **Netlify:** Connect the repo (auto-detects [netlify.toml](netlify.toml) and publishes `docs/`).
- **Vercel:** Connect the repo (auto-detects [vercel.json](vercel.json) and serves `docs/`).
- **Local static preview:** `python -m http.server 8000 -d docs`

## Key Mechanics Implemented

- **Action Space:** `Discrete(27)` with full legality masking (`0–13` draft, `14–25` `actor×6 + move×2 + target`, `26` Rest). AoE moves mask `target=1` out; `self_only` heals (Snorlax's *Slumber*) mask partner targets out.
- **Stamina System:** 100 cap, `0.5 + stamina / 200` outgoing attack multiplier (heals unaffected), `+5` acting / `+20` idle / `+20` Rest end-of-round regen.
- **Cooldowns:** Block exactly `cooldown` full rounds (e.g., `cooldown: 1` skips 1 round before reuse).
- **Special Effects:** `Leech Seed` (50% lifesteal of actual HP removed), `Submission` (15% recoil), `Will-O-Wisp` (burn: `-25%` outgoing damage + 6 DoT/round for 3 rounds), `Slumber` (self-heal).
- **Turn Cap & Draws:** 30-round cap resolved by summed team HP%; equal HP% or simultaneous last-Pokémon KO results in a draw (0.5 pts each).

"""Interactive CLI agent for human Player 1."""

from __future__ import annotations

import random
from typing import Sequence

from ..actions import REST_ACTION_INDEX, decode_battle_action, legal_indices
from ..battle import Battle
from ..cli import render_battle_state, render_draft_board
from ..draft import DraftManager
from ..models import Action
from .base import BaseAgent


class HumanCLIAgent(BaseAgent):
    def __init__(self, name: str = "You (Player 1)") -> None:
        super().__init__(name)

    def select_draft_pick(
        self,
        draft: DraftManager,
        player_id: int,
        mask: Sequence[bool],
        rng: random.Random,
    ) -> int:
        render_draft_board(draft, highlight_player=player_id)
        avail = [i for i in legal_indices(mask) if i < draft.data.pool_size]
        while True:
            raw = input(f"\n[{self.name}] Enter Pokemon ID to draft ({avail[0]}-{draft.data.pool_size - 1}, or 'q' to quit): ").strip()
            if raw.lower() in ("q", "quit", "exit"):
                raise SystemExit("Exited tournament.")
            if raw.isdigit():
                pid = int(raw)
                if pid in avail:
                    return pid
            print(f"  Invalid choice. Available IDs: {avail}")

    def select_battle_action(
        self,
        battle: Battle,
        side: int,
        mask: Sequence[bool],
        rng: random.Random,
    ) -> Action:
        render_battle_state(battle, perspective=side)
        valid = legal_indices(mask)
        options = []
        own_team = battle.teams[side]
        opp_team = battle.teams[1 - side]

        print("\nLegal Actions:")
        for opt_num, idx in enumerate(valid, start=1):
            if idx == REST_ACTION_INDEX:
                label = f"Rest (Team pass: +{battle.cfg.stamina.rest_regen} stamina to active Pokemon)"
                options.append((opt_num, Action.rest()))
            else:
                act = decode_battle_action(idx)
                actor = own_team[act.actor_slot]
                move = actor.moves[act.move_slot]
                if move.is_aoe:
                    tgt_str = "BOTH enemies"
                    info = f"{move.base_damage} AoE dmg"
                elif move.is_heal:
                    ally = own_team[act.target_slot]
                    tgt_str = f"{ally.name} (ally)" if act.target_slot != act.actor_slot else f"{ally.name} (self)"
                    info = f"+{move.heal_amount} HP"
                else:
                    enemy = opp_team[act.target_slot]
                    tmod = battle.data.type_modifier(move.type, enemy.type)
                    eff = " [SE x1.5]" if tmod > 1.01 else (" [NVE x0.5]" if tmod < 0.99 else "")
                    tgt_str = f"{enemy.name}{eff}"
                    info = f"{move.base_damage} dmg"
                label = f"{actor.name} -> {move.name} ({info}, {move.stamina_cost} stam) -> {tgt_str}"
                options.append((opt_num, act))
            print(f"  {opt_num:2d}. {label}")

        while True:
            raw = input(f"\n[{self.name}] Choose action [1-{len(options)}] (or 'q' to quit): ").strip()
            if raw.lower() in ("q", "quit", "exit"):
                raise SystemExit("Exited battle.")
            if raw.isdigit():
                n = int(raw)
                if 1 <= n <= len(options):
                    return options[n - 1][1]
            print(f"  Please enter a number between 1 and {len(options)}.")

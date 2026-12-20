"""Interactive CLI agent for human Player 1 (3v3 queued rounds)."""

from __future__ import annotations

import random
from typing import Sequence

from ..actions import REST_ACTION_INDEX, decode_slot_action, legal_indices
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
            raw = input(
                f"\n[{self.name}] Enter Pokemon ID to draft (0-{draft.data.pool_size - 1}, or 'q' to quit): "
            ).strip()
            if raw.lower() in ("q", "quit", "exit"):
                raise SystemExit("Exited tournament.")
            if raw.isdigit() and int(raw) in avail:
                return int(raw)
            print(f"  Invalid choice. Available IDs: {avail}")

    def select_slot_action(
        self,
        battle: Battle,
        side: int,
        actor_slot: int,
        mask: Sequence[bool],
        rng: random.Random,
    ) -> Action:
        own_team = battle.teams[side]
        opp_team = battle.teams[1 - side]
        actor = own_team[actor_slot]

        if not actor.alive or actor.sleeping:
            return Action.rest(actor_slot=actor_slot)

        if actor_slot == 0 or all((not own_team[i].alive or own_team[i].sleeping) for i in range(actor_slot)):
            render_battle_state(battle, perspective=side)

        valid = legal_indices(mask)
        options = []
        print(f"\nQueue action for [{actor_slot}] {actor.name} ({actor.type}, HP {actor.hp}/{actor.max_hp}, STM {actor.stamina}):")
        for opt_num, idx in enumerate(valid, start=1):
            if idx == REST_ACTION_INDEX:
                label = f"Rest (+{battle.cfg.stamina.rest_regen} stamina to {actor.name})"
                options.append((opt_num, Action.rest(actor_slot=actor_slot)))
            else:
                act = decode_slot_action(idx, actor_slot)
                move = actor.moves[act.move_slot]
                if move.is_aoe:
                    tgt_str = "ALL enemies"
                    info = f"{move.base_damage} AoE {move.type}"
                elif move.is_shield:
                    ally = own_team[act.target_slot]
                    tgt_str = f"{ally.name} (self)" if act.target_slot == actor_slot else ally.name
                    info = "Shield 1r (0.5x dmg)"
                elif move.is_heal:
                    ally = own_team[act.target_slot]
                    tgt_str = f"{ally.name} (self)" if act.target_slot == actor_slot else ally.name
                    info = f"+{move.heal_amount} HP"
                elif move.is_status:
                    enemy = opp_team[act.target_slot]
                    tgt_str = enemy.name
                    if "sleep" in move.effects:
                        info = f"Sleep {move.effects['sleep'].get('duration', 2)}r"
                    elif "poison" in move.effects:
                        info = f"Poison {move.effects['poison'].get('dot_damage', 0)}/r"
                    else:
                        info = "Status"
                else:
                    enemy = opp_team[act.target_slot]
                    tmod = battle.data.type_modifier(move.type, enemy.type)
                    eff = " [SE x1.5]" if tmod > 1.01 else (" [NVE x0.5]" if tmod < 0.99 else "")
                    tgt_str = f"{enemy.name}{eff}"
                    info = f"{move.base_damage} {move.type} dmg"
                label = f"{move.name} ({info}, {move.stamina_cost} stm) -> {tgt_str}"
                options.append((opt_num, act))
            print(f"  {opt_num:2d}. {label}")

        while True:
            raw = input(f"  Choose [1-{len(options)}] (or 'q' to quit): ").strip()
            if raw.lower() in ("q", "quit", "exit"):
                raise SystemExit("Exited battle.")
            if raw.isdigit():
                n = int(raw)
                if 1 <= n <= len(options):
                    return options[n - 1][1]
            print(f"  Please enter a number between 1 and {len(options)}.")

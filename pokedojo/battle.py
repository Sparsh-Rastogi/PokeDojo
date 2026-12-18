"""2v2 turn-based battle state machine."""

from __future__ import annotations

import random
from typing import List, Optional, Sequence, Tuple

from .actions import (
    compute_battle_mask,
    decode_battle_action,
    encode_battle_action,
)
from .config import GameData
from .models import (
    Action,
    BurnStatus,
    Move,
    PokemonState,
    PokemonTemplate,
    RoundEvent,
    RoundResult,
)


class Battle:
    """Headless 2v2 battle simulator matching plan.md v2 mechanics."""

    def __init__(
        self,
        data: GameData,
        team0_templates: Sequence[PokemonTemplate],
        team1_templates: Sequence[PokemonTemplate],
        rng: Optional[random.Random] = None,
    ) -> None:
        if len(team0_templates) != 2 or len(team1_templates) != 2:
            raise ValueError("Each team must have exactly 2 Pokemon.")
        self.data = data
        self.cfg = data.config
        self.rng = rng if rng is not None else random.Random()
        start_stamina = self.cfg.stamina.start
        self.teams: List[List[PokemonState]] = [
            [PokemonState.from_template(t, start_stamina) for t in team0_templates],
            [PokemonState.from_template(t, start_stamina) for t in team1_templates],
        ]
        self.round_number: int = 0
        self.done: bool = False
        self.winner: Optional[int] = None
        self.is_draw: bool = False
        self.history: List[RoundResult] = []

    @classmethod
    def from_ids(
        cls,
        data: GameData,
        team0_ids: Sequence[int],
        team1_ids: Sequence[int],
        rng: Optional[random.Random] = None,
    ) -> "Battle":
        return cls(
            data=data,
            team0_templates=[data.get_pokemon(i) for i in team0_ids],
            team1_templates=[data.get_pokemon(i) for i in team1_ids],
            rng=rng,
        )

    def action_mask(self, side: int) -> List[bool]:
        if self.done:
            return [False] * 27
        return compute_battle_mask(self.teams[side], self.teams[1 - side])

    def team_hp_pct_sum(self, side: int) -> float:
        """Sum of current_hp / max_hp across both Pokemon (0.0 to 2.0)."""
        return sum(p.hp_ratio for p in self.teams[side])

    def team_hp_pct(self, side: int) -> float:
        """Average HP fraction across the team (0.0 to 1.0)."""
        return self.team_hp_pct_sum(side) / len(self.teams[side])

    def team_max_hp(self, side: int) -> int:
        return sum(p.max_hp for p in self.teams[side])

    def _side_alive(self, side: int) -> bool:
        return any(p.alive for p in self.teams[side])

    def step(self, action0: Action | int, action1: Action | int) -> RoundResult:
        if self.done:
            raise RuntimeError("Battle is already finished.")

        act0 = decode_battle_action(action0) if isinstance(action0, int) else action0
        act1 = decode_battle_action(action1) if isinstance(action1, int) else action1

        mask0 = self.action_mask(0)
        mask1 = self.action_mask(1)
        idx0 = encode_battle_action(act0)
        idx1 = encode_battle_action(act1)
        if not mask0[idx0]:
            raise ValueError(f"Illegal action for side 0: {act0} (idx={idx0})")
        if not mask1[idx1]:
            raise ValueError(f"Illegal action for side 1: {act1} (idx={idx1})")

        self.round_number += 1
        events: List[RoundEvent] = []
        hp_removed = [0, 0]
        healed = [0, 0]
        rested = [act0.is_rest, act1.is_rest]
        acted_slot: List[Optional[int]] = [None, None]

        # Build execution order: faster actor first; ties broken randomly; Rest resolves last.
        entries: List[Tuple[int, Action]] = [(0, act0), (1, act1)]
        move_entries = [(s, a) for s, a in entries if not a.is_rest]
        rest_entries = [(s, a) for s, a in entries if a.is_rest]

        if len(move_entries) == 2:
            spd0 = self.teams[0][move_entries[0][1].actor_slot].speed
            spd1 = self.teams[1][move_entries[1][1].actor_slot].speed
            if spd1 > spd0:
                move_entries.reverse()
            elif spd0 == spd1 and self.rng.random() < 0.5:
                move_entries.reverse()

        for side, action in move_entries:
            actor = self.teams[side][action.actor_slot]
            if not actor.alive:
                events.append(
                    RoundEvent(
                        kind="fizzle",
                        side=side,
                        message=f"{actor.name} fainted before it could act!",
                    )
                )
                continue

            acted_slot[side] = action.actor_slot
            move = actor.moves[action.move_slot]
            actor.stamina = max(0, actor.stamina - move.stamina_cost)
            # Set cooldown + 1 so end-of-round tick leaves exactly `move.cooldown` rounds blocked.
            if move.cooldown > 0:
                actor.cooldowns[action.move_slot] = move.cooldown + 1

            if move.is_heal:
                self._resolve_heal(side, actor, move, action.target_slot, events, healed)
            else:
                self._resolve_attack(
                    side, actor, move, action.target_slot, events, hp_removed, healed
                )

        for side, _ in rest_entries:
            events.append(
                RoundEvent(
                    kind="rest",
                    side=side,
                    message=f"Team {side + 1} rested (+{self.cfg.stamina.rest_regen} stamina to active Pokemon).",
                )
            )

        # End-of-round burn DoT (before regen & win check).
        for side in (0, 1):
            for poke in self.teams[side]:
                if poke.alive and poke.burn is not None:
                    dot = min(poke.hp, poke.burn.dot_damage)
                    poke.hp -= dot
                    hp_removed[side] += dot
                    events.append(
                        RoundEvent(
                            kind="burn_dot",
                            side=side,
                            message=f"{poke.name} took {dot} burn damage.",
                            data={"pokemon": poke.name, "damage": dot},
                        )
                    )
                    if not poke.alive:
                        poke.burn = None
                        events.append(
                            RoundEvent(
                                kind="ko",
                                side=side,
                                message=f"{poke.name} fainted from burn!",
                                data={"pokemon": poke.name},
                            )
                        )
                    else:
                        poke.burn.duration -= 1
                        if poke.burn.duration <= 0:
                            poke.burn = None

        # End-of-round stamina regen & cooldown tick (only for living Pokemon).
        st_cfg = self.cfg.stamina
        for side in (0, 1):
            for slot, poke in enumerate(self.teams[side]):
                if not poke.alive:
                    continue
                if rested[side]:
                    regen = st_cfg.rest_regen
                elif acted_slot[side] == slot:
                    regen = st_cfg.acting_regen
                else:
                    regen = st_cfg.idle_regen
                poke.stamina = min(st_cfg.max, poke.stamina + regen)

                for m_idx in range(3):
                    if poke.cooldowns[m_idx] > 0:
                        poke.cooldowns[m_idx] -= 1

        # Victory / Draw / Turn cap check.
        alive0 = self._side_alive(0)
        alive1 = self._side_alive(1)

        if not alive0 and not alive1:
            self.done = True
            self.is_draw = True
            self.winner = None
        elif not alive0:
            self.done = True
            self.winner = 1
        elif not alive1:
            self.done = True
            self.winner = 0
        elif self.round_number >= self.cfg.battle.turn_cap:
            self.done = True
            pct0 = self.team_hp_pct_sum(0)
            pct1 = self.team_hp_pct_sum(1)
            if abs(pct0 - pct1) <= 1e-9:
                self.is_draw = True
                self.winner = None
                msg = f"Turn cap ({self.cfg.battle.turn_cap}) reached — Draw! ({pct0*50:.1f}% vs {pct1*50:.1f}%)"
            elif pct0 > pct1:
                self.winner = 0
                msg = f"Turn cap ({self.cfg.battle.turn_cap}) reached — Team 1 wins on HP%! ({pct0*50:.1f}% vs {pct1*50:.1f}%)"
            else:
                self.winner = 1
                msg = f"Turn cap ({self.cfg.battle.turn_cap}) reached — Team 2 wins on HP%! ({pct1*50:.1f}% vs {pct0*50:.1f}%)"
            events.append(RoundEvent(kind="turn_cap", side=-1, message=msg))

        result = RoundResult(
            round_number=self.round_number,
            events=events,
            hp_removed_by_side=hp_removed,
            healed_by_side=healed,
            done=self.done,
            winner=self.winner,
            is_draw=self.is_draw,
        )
        self.history.append(result)
        return result

    def _resolve_heal(
        self,
        side: int,
        actor: PokemonState,
        move: Move,
        target_slot: int,
        events: List[RoundEvent],
        healed: List[int],
    ) -> None:
        ally = self.teams[side][target_slot]
        if not ally.alive:
            events.append(
                RoundEvent(
                    kind="fizzle",
                    side=side,
                    message=f"{actor.name}'s {move.name} had no living target.",
                )
            )
            return
        gain = min(ally.max_hp - ally.hp, move.heal_amount)
        ally.hp += gain
        healed[side] += gain
        events.append(
            RoundEvent(
                kind="move",
                side=side,
                message=f"{actor.name} used {move.name} on {ally.name} (+{gain} HP).",
                data={"actor": actor.name, "move": move.name, "target": ally.name, "heal": gain},
            )
        )

    def _resolve_attack(
        self,
        side: int,
        actor: PokemonState,
        move: Move,
        target_slot: int,
        events: List[RoundEvent],
        hp_removed: List[int],
        healed: List[int],
    ) -> None:
        opp = 1 - side
        targets = [p for p in self.teams[opp] if p.alive] if move.is_aoe else [self.teams[opp][target_slot]]
        if not targets or not any(t.alive for t in targets):
            events.append(
                RoundEvent(
                    kind="fizzle",
                    side=side,
                    message=f"{actor.name}'s {move.name} had no living target.",
                )
            )
            return

        # Note: stamina_coef uses stamina AFTER or BEFORE cost?
        # plan.md says: stamina_coef = 0.5 + current_stamina / 200; using a move drains cost.
        # Compute coef from stamina prior to paying cost? Wait: we already subtracted cost above,
        # so add back cost for pre-move stamina (so opening move at 100 stamina hits at 1.0x!).
        pre_stamina = actor.stamina + move.stamina_cost
        st_cfg = self.cfg.stamina
        bt_cfg = self.cfg.battle
        stamina_coef = st_cfg.coef_base + (pre_stamina / st_cfg.coef_divisor)
        burn_mult = actor.burn.attack_multiplier if actor.burn is not None else 1.0

        total_removed = 0
        for target in targets:
            if not target.alive:
                continue
            type_mod = self.data.type_modifier(move.type, target.type)
            is_crit = self.rng.random() < bt_cfg.crit_chance
            crit_mod = bt_cfg.crit_multiplier if is_crit else 1.0
            variance = self.rng.uniform(bt_cfg.variance_min, bt_cfg.variance_max)
            raw_dmg = move.base_damage * type_mod * crit_mod * variance * burn_mult * stamina_coef
            damage = max(1, round(raw_dmg))
            removed = min(target.hp, damage)
            target.hp -= removed
            hp_removed[opp] += removed
            total_removed += removed

            tag_parts: List[str] = []
            if type_mod > 1.01:
                tag_parts.append("super effective")
            elif type_mod < 0.99:
                tag_parts.append("not very effective")
            if is_crit:
                tag_parts.append("CRIT")
            tag = f" ({', '.join(tag_parts)})" if tag_parts else ""

            events.append(
                RoundEvent(
                    kind="move",
                    side=side,
                    message=f"{actor.name} used {move.name} on {target.name} for {removed} dmg{tag}.",
                    data={
                        "actor": actor.name,
                        "move": move.name,
                        "target": target.name,
                        "damage": removed,
                        "type_mod": type_mod,
                        "crit": is_crit,
                    },
                )
            )

            if not target.alive:
                target.burn = None
                events.append(
                    RoundEvent(
                        kind="ko",
                        side=opp,
                        message=f"{target.name} fainted!",
                        data={"pokemon": target.name},
                    )
                )
            elif "burn" in move.effects:
                b = move.effects["burn"]
                target.burn = BurnStatus(
                    duration=int(b["duration"]),
                    attack_multiplier=float(b["attack_multiplier"]),
                    dot_damage=int(b["dot_damage"]),
                )
                events.append(
                    RoundEvent(
                        kind="status",
                        side=opp,
                        message=f"{target.name} was burned!",
                        data={"pokemon": target.name, "status": "burn"},
                    )
                )

        # Lifesteal (uses actual HP removed, not raw formula damage).
        lifesteal_ratio = float(move.effects.get("lifesteal_ratio", 0.0))
        if lifesteal_ratio > 0 and total_removed > 0 and actor.alive:
            gain = min(actor.max_hp - actor.hp, max(1, round(total_removed * lifesteal_ratio)))
            if gain > 0:
                actor.hp += gain
                healed[side] += gain
                events.append(
                    RoundEvent(
                        kind="move",
                        side=side,
                        message=f"{actor.name} drained {gain} HP!",
                        data={"actor": actor.name, "heal": gain},
                    )
                )

        # Recoil (uses actual HP removed).
        recoil_ratio = float(move.effects.get("recoil_ratio", 0.0))
        if recoil_ratio > 0 and total_removed > 0 and actor.alive:
            recoil = min(actor.hp, max(1, round(total_removed * recoil_ratio)))
            actor.hp -= recoil
            hp_removed[side] += recoil
            events.append(
                RoundEvent(
                    kind="move",
                    side=side,
                    message=f"{actor.name} took {recoil} recoil damage!",
                    data={"actor": actor.name, "recoil": recoil},
                )
            )
            if not actor.alive:
                actor.burn = None
                events.append(
                    RoundEvent(
                        kind="ko",
                        side=side,
                        message=f"{actor.name} fainted from recoil!",
                        data={"pokemon": actor.name},
                    )
                )

"""3v3 simultaneous-queue battle state machine for PokeDojo v3.

All living Pokemon on both sides queue one action (move/target or Rest) before
any move executes. Execution order:
  1. Shield moves (priority, descending Speed)
  2. Attacks, heals, and status moves (descending Speed, ties broken randomly)
  3. Rest & sleeping skips

Key mechanics:
  - Focus-fire multiplier counts ALL queued attacks (single + AoE) targeting each defender:
      1 attacker -> 1.00x, 2 attackers -> 0.85x, 3 attackers -> 0.65x
  - Stamina coefficient: 0.2 + stamina / 125 (applies to outgoing attack damage only)
  - Stamina regen: +5 acting, +10 sleeping, +20 individual Rest
  - Sleep (3 rounds): skips turn, woken by direct attack OR burn DoT, NOT woken by poison DoT
  - Shield: halves incoming attack damage for the round
  - Dead target on single-target attack/status: fizzles
"""

from __future__ import annotations

import random
from typing import Dict, List, Optional, Sequence, Tuple

from .actions import (
    TOTAL_ACTION_COUNT,
    compute_slot_mask,
    decode_slot_action,
    encode_slot_action,
)
from .config import GameData
from .models import (
    Action,
    BurnStatus,
    Move,
    PoisonStatus,
    PokemonState,
    PokemonTemplate,
    RoundEvent,
    RoundResult,
    ShieldStatus,
)


class Battle:
    """Headless 3v3 simultaneous-queue battle engine."""

    def __init__(
        self,
        data: GameData,
        team0_templates: Sequence[PokemonTemplate],
        team1_templates: Sequence[PokemonTemplate],
        rng: Optional[random.Random] = None,
    ) -> None:
        team_size = data.config.battle.team_size
        if len(team0_templates) != team_size or len(team1_templates) != team_size:
            raise ValueError(f"Each team must have exactly {team_size} Pokemon.")
        self.data = data
        self.cfg = data.config
        self.team_size = team_size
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

    def slot_action_mask(self, side: int, actor_slot: int) -> List[bool]:
        if self.done:
            return [False] * TOTAL_ACTION_COUNT
        return compute_slot_mask(self.teams[side], self.teams[1 - side], actor_slot)

    def team_hp_pct_sum(self, side: int) -> float:
        """Sum of current_hp / max_hp across the team (0.0 to team_size)."""
        return sum(p.hp_ratio for p in self.teams[side])

    def team_hp_pct(self, side: int) -> float:
        """Average HP fraction across the team (0.0 to 1.0)."""
        return self.team_hp_pct_sum(side) / len(self.teams[side])

    def team_max_hp(self, side: int) -> int:
        return sum(p.max_hp for p in self.teams[side])

    def _side_alive(self, side: int) -> bool:
        return any(p.alive for p in self.teams[side])

    def step_round(
        self,
        actions0: Sequence[Action | int],
        actions1: Sequence[Action | int],
    ) -> RoundResult:
        if self.done:
            raise RuntimeError("Battle is already finished.")
        if len(actions0) != self.team_size or len(actions1) != self.team_size:
            raise ValueError(f"Expected {self.team_size} queued actions per side.")

        queued: List[List[Action]] = [[], []]
        for side, raw_list in ((0, actions0), (1, actions1)):
            for slot, raw in enumerate(raw_list):
                act = decode_slot_action(raw, slot) if isinstance(raw, int) else Action(
                    is_rest=raw.is_rest,
                    actor_slot=slot,
                    move_slot=raw.move_slot,
                    target_slot=raw.target_slot,
                )
                mask = self.slot_action_mask(side, slot)
                idx = encode_slot_action(act)
                if not mask[idx]:
                    raise ValueError(f"Illegal action for side {side} slot {slot}: {act} (idx={idx})")
                queued[side].append(act)

        self.round_number += 1
        events: List[RoundEvent] = []
        hp_removed = [0, 0]
        healed = [0, 0]

        # Track per-Pokemon round outcome for end-of-round regen.
        # "acted" | "rested" | "slept" | "idle"
        slot_outcome: List[List[str]] = [
            ["idle"] * self.team_size,
            ["idle"] * self.team_size,
        ]

        # Mark Pokemon that start the round asleep or queued Rest (eligible for dodge multiplier).
        slept_at_start: List[List[bool]] = [
            [p.alive and p.sleeping for p in self.teams[0]],
            [p.alive and p.sleeping for p in self.teams[1]],
        ]
        resting_this_round: List[List[bool]] = [
            [self.teams[0][s].alive and not slept_at_start[0][s] and queued[0][s].is_rest for s in range(self.team_size)],
            [self.teams[1][s].alive and not slept_at_start[1][s] and queued[1][s].is_rest for s in range(self.team_size)],
        ]

        # Count queued attacks (single + AoE) per defender for focus-fire scaling.
        target_attack_count: Dict[Tuple[int, int], int] = {}
        for side in (0, 1):
            opp = 1 - side
            for slot, act in enumerate(queued[side]):
                actor = self.teams[side][slot]
                if not actor.alive or slept_at_start[side][slot] or act.is_rest:
                    continue
                move = actor.moves[act.move_slot]
                if not move.is_attack:
                    continue
                if move.is_aoe:
                    for t_slot, enemy in enumerate(self.teams[opp]):
                        if enemy.alive:
                            key = (opp, t_slot)
                            target_attack_count[key] = target_attack_count.get(key, 0) + 1
                else:
                    if self.teams[opp][act.target_slot].alive:
                        key = (opp, act.target_slot)
                        target_attack_count[key] = target_attack_count.get(key, 0) + 1

        # Partition entries into priority shields, normal moves, and rest/sleep skips.
        shield_entries: List[Tuple[int, int, Action, int, float]] = []
        normal_entries: List[Tuple[int, int, Action, int, float]] = []
        rest_entries: List[Tuple[int, int]] = []

        for side in (0, 1):
            for slot, act in enumerate(queued[side]):
                actor = self.teams[side][slot]
                if not actor.alive:
                    continue
                if slept_at_start[side][slot]:
                    slot_outcome[side][slot] = "slept"
                    events.append(
                        RoundEvent(
                            kind="sleep",
                            side=side,
                            message=f"{actor.name} is fast asleep!",
                            data={"pokemon": actor.name},
                        )
                    )
                    continue
                if act.is_rest:
                    slot_outcome[side][slot] = "rested"
                    rest_entries.append((side, slot))
                    continue

                move = actor.moves[act.move_slot]
                tie_key = self.rng.random()
                if move.is_shield:
                    shield_entries.append((side, slot, act, actor.speed, tie_key))
                else:
                    normal_entries.append((side, slot, act, actor.speed, tie_key))

        # Sort by speed descending, random tie-break.
        shield_entries.sort(key=lambda e: (e[3], e[4]), reverse=True)
        normal_entries.sort(key=lambda e: (e[3], e[4]), reverse=True)

        for side, slot, act, _, _ in shield_entries + normal_entries:
            actor = self.teams[side][slot]
            if not actor.alive:
                events.append(
                    RoundEvent(
                        kind="fizzle",
                        side=side,
                        message=f"{actor.name} fainted before it could act!",
                    )
                )
                continue

            slot_outcome[side][slot] = "acted"
            move = actor.moves[act.move_slot]
            pre_stamina = actor.stamina
            actor.stamina = max(0, actor.stamina - move.stamina_cost)
            if move.cooldown > 0:
                actor.cooldowns[act.move_slot] = move.cooldown + 1

            if move.is_shield:
                self._resolve_shield(side, actor, move, act.target_slot, events)
            elif move.is_heal:
                self._resolve_heal(side, actor, move, act.target_slot, events, healed)
            elif move.is_status:
                self._resolve_status(side, actor, move, act.target_slot, events)
            else:
                self._resolve_attack(
                    side, actor, move, act.target_slot, pre_stamina,
                    target_attack_count, resting_this_round, events, hp_removed, healed,
                )

        for side, slot in rest_entries:
            poke = self.teams[side][slot]
            if poke.alive:
                events.append(
                    RoundEvent(
                        kind="rest",
                        side=side,
                        message=f"{poke.name} rested (+{self.cfg.stamina.rest_regen} stamina).",
                    )
                )

        # End-of-round DoT:
        #   - Burn DoT WAKES sleeping Pokemon
        #   - Poison DoT does NOT wake sleeping Pokemon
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
                        poke.clear_statuses()
                        events.append(
                            RoundEvent(
                                kind="ko",
                                side=side,
                                message=f"{poke.name} fainted from burn!",
                                data={"pokemon": poke.name},
                            )
                        )
                    else:
                        if poke.sleeping:
                            poke.sleep_turns = 0
                            events.append(
                                RoundEvent(
                                    kind="wake",
                                    side=side,
                                    message=f"{poke.name} woke up from the burn!",
                                    data={"pokemon": poke.name},
                                )
                            )
                        poke.burn.duration -= 1
                        if poke.burn.duration <= 0:
                            poke.burn = None

                if poke.alive and poke.poison is not None:
                    dot = min(poke.hp, poke.poison.dot_damage)
                    poke.hp -= dot
                    hp_removed[side] += dot
                    events.append(
                        RoundEvent(
                            kind="poison_dot",
                            side=side,
                            message=f"{poke.name} took {dot} poison damage.",
                            data={"pokemon": poke.name, "damage": dot},
                        )
                    )
                    if not poke.alive:
                        poke.clear_statuses()
                        events.append(
                            RoundEvent(
                                kind="ko",
                                side=side,
                                message=f"{poke.name} fainted from poison!",
                                data={"pokemon": poke.name},
                            )
                        )
                    else:
                        poke.poison.duration -= 1
                        if poke.poison.duration <= 0:
                            poke.poison = None

        # End-of-round stamina regen, cooldown ticks, sleep timer ticks, shield expiry.
        st_cfg = self.cfg.stamina
        for side in (0, 1):
            for slot, poke in enumerate(self.teams[side]):
                if not poke.alive:
                    continue
                outcome = slot_outcome[side][slot]
                if outcome == "rested":
                    regen = st_cfg.rest_regen
                elif outcome == "slept":
                    regen = st_cfg.sleep_regen
                elif outcome == "acted":
                    regen = st_cfg.acting_regen
                else:
                    regen = st_cfg.idle_regen
                poke.stamina = min(st_cfg.max, poke.stamina + regen)

                for m_idx in range(3):
                    if poke.cooldowns[m_idx] > 0:
                        poke.cooldowns[m_idx] -= 1

                # Decrement sleep timer for Pokemon that slept through the round (weren't already woken).
                if slept_at_start[side][slot] and poke.sleep_turns > 0:
                    poke.sleep_turns -= 1
                    if poke.sleep_turns == 0:
                        events.append(
                            RoundEvent(
                                kind="wake",
                                side=side,
                                message=f"{poke.name} woke up!",
                                data={"pokemon": poke.name},
                            )
                        )

                if poke.shield is not None:
                    poke.shield.duration -= 1
                    if poke.shield.duration <= 0:
                        poke.shield = None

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
            pct0 = self.team_hp_pct(0) * 100.0
            pct1 = self.team_hp_pct(1) * 100.0
            if abs(pct0 - pct1) <= 1e-6:
                self.is_draw = True
                self.winner = None
                msg = f"Turn cap ({self.cfg.battle.turn_cap}) reached — Draw! ({pct0:.1f}% vs {pct1:.1f}%)"
            elif pct0 > pct1:
                self.winner = 0
                msg = f"Turn cap ({self.cfg.battle.turn_cap}) reached — Team 1 wins on HP%! ({pct0:.1f}% vs {pct1:.1f}%)"
            else:
                self.winner = 1
                msg = f"Turn cap ({self.cfg.battle.turn_cap}) reached — Team 2 wins on HP%! ({pct1:.1f}% vs {pct0:.1f}%)"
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

    def _resolve_shield(
        self,
        side: int,
        actor: PokemonState,
        move: Move,
        target_slot: int,
        events: List[RoundEvent],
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
        sh = move.effects.get("shield", {})
        ally.shield = ShieldStatus(
            duration=int(sh.get("duration", 1)),
            damage_multiplier=float(sh.get("damage_multiplier", self.cfg.battle.shield_multiplier)),
        )
        events.append(
            RoundEvent(
                kind="status",
                side=side,
                message=f"{actor.name} shielded {ally.name} with {move.name}!",
                data={"actor": actor.name, "move": move.name, "target": ally.name},
            )
        )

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

    def _resolve_status(
        self,
        side: int,
        actor: PokemonState,
        move: Move,
        target_slot: int,
        events: List[RoundEvent],
    ) -> None:
        opp = 1 - side
        target = self.teams[opp][target_slot]
        if not target.alive:
            events.append(
                RoundEvent(
                    kind="fizzle",
                    side=side,
                    message=f"{actor.name}'s {move.name} fizzled!",
                )
            )
            return
        if "sleep" in move.effects:
            if target.sleeping:
                events.append(
                    RoundEvent(
                        kind="status",
                        side=opp,
                        message=f"{target.name} is already asleep!",
                    )
                )
            else:
                dur = int(move.effects["sleep"].get("duration", 2))
                target.sleep_turns = dur
                events.append(
                    RoundEvent(
                        kind="status",
                        side=opp,
                        message=f"{actor.name} used {move.name} — {target.name} fell asleep ({dur}r)!",
                        data={"actor": actor.name, "target": target.name, "status": "sleep"},
                    )
                )
        if "poison" in move.effects:
            ps = move.effects["poison"]
            target.poison = PoisonStatus(
                duration=int(ps["duration"]),
                dot_damage=int(ps["dot_damage"]),
            )
            events.append(
                RoundEvent(
                    kind="status",
                    side=opp,
                    message=f"{actor.name} used {move.name} — {target.name} was poisoned!",
                    data={"actor": actor.name, "target": target.name, "status": "poison"},
                )
            )

    def _resolve_attack(
        self,
        side: int,
        actor: PokemonState,
        move: Move,
        target_slot: int,
        pre_stamina: int,
        target_attack_count: Dict[Tuple[int, int], int],
        resting_this_round: List[List[bool]],
        events: List[RoundEvent],
        hp_removed: List[int],
        healed: List[int],
    ) -> None:
        opp = 1 - side
        if move.is_aoe:
            target_pairs = [(s, p) for s, p in enumerate(self.teams[opp]) if p.alive]
        else:
            tgt = self.teams[opp][target_slot]
            target_pairs = [(target_slot, tgt)] if tgt.alive else []

        if not target_pairs:
            events.append(
                RoundEvent(
                    kind="fizzle",
                    side=side,
                    message=f"{actor.name}'s {move.name} fizzled!",
                )
            )
            return

        st_cfg = self.cfg.stamina
        bt_cfg = self.cfg.battle
        stamina_coef = st_cfg.coef_base + (pre_stamina / st_cfg.coef_divisor)
        burn_mult = actor.burn.attack_multiplier if actor.burn is not None else 1.0

        total_removed = 0
        for t_slot, target in target_pairs:
            if not target.alive:
                continue
            type_mod = self.data.type_modifier(move.type, target.type)
            is_crit = self.rng.random() < bt_cfg.crit_chance
            crit_mod = bt_cfg.crit_multiplier if is_crit else 1.0
            variance = self.rng.uniform(bt_cfg.variance_min, bt_cfg.variance_max)
            focus_count = target_attack_count.get((opp, t_slot), 1)
            focus_mod = bt_cfg.focus_multiplier(focus_count)
            shield_mod = target.shield.damage_multiplier if target.shield is not None else 1.0
            dodge_mod = (
                bt_cfg.rest_dodge_multiplier(actor.speed, target.speed)
                if resting_this_round[opp][t_slot]
                else 1.0
            )

            raw_dmg = (
                move.base_damage
                * type_mod
                * crit_mod
                * variance
                * burn_mult
                * stamina_coef
                * focus_mod
                * shield_mod
                * dodge_mod
            )
            damage = max(1, round(raw_dmg))
            removed = min(target.hp, damage)
            target.hp -= removed
            hp_removed[opp] += removed
            total_removed += removed

            tags: List[str] = []
            if type_mod > 1.01:
                tags.append("SE")
            elif type_mod < 0.99:
                tags.append("NVE")
            if is_crit:
                tags.append("CRIT")
            if shield_mod < 0.99:
                tags.append("shielded")
            if dodge_mod < 0.99:
                tags.append(f"dodge ×{dodge_mod:.2f}")
            if focus_mod < 0.99:
                tags.append(f"focus ×{focus_mod:.2f}")
            tag = f" ({', '.join(tags)})" if tags else ""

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
                target.clear_statuses()
                events.append(
                    RoundEvent(
                        kind="ko",
                        side=opp,
                        message=f"{target.name} fainted!",
                        data={"pokemon": target.name},
                    )
                )
                continue

            # Direct attack wakes sleeping targets after damage lands!
            if target.sleeping:
                target.sleep_turns = 0
                events.append(
                    RoundEvent(
                        kind="wake",
                        side=opp,
                        message=f"{target.name} woke up from the attack!",
                        data={"pokemon": target.name},
                    )
                )

            if "burn" in move.effects:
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

            if "poison" in move.effects:
                ps = move.effects["poison"]
                target.poison = PoisonStatus(
                    duration=int(ps["duration"]),
                    dot_damage=int(ps["dot_damage"]),
                )
                events.append(
                    RoundEvent(
                        kind="status",
                        side=opp,
                        message=f"{target.name} was poisoned!",
                        data={"pokemon": target.name, "status": "poison"},
                    )
                )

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
                actor.clear_statuses()
                events.append(
                    RoundEvent(
                        kind="ko",
                        side=side,
                        message=f"{actor.name} fainted from recoil!",
                        data={"pokemon": actor.name},
                    )
                )

"""Rule-based Heuristic Bot for PokeDojo v3 (3v3, sleep/poison/burn/shield, per-move types)."""

from __future__ import annotations

import random
from typing import Sequence

from ..actions import REST_ACTION_INDEX, decode_slot_action, legal_indices
from ..battle import Battle
from ..config import GameData
from ..draft import DraftManager
from ..models import Action, PokemonTemplate
from .base import BaseAgent


class HeuristicBot(BaseAgent):
    """Drafts for stats, utility, and type coverage across 3 slots; battles with
    authentic move-type advantage, sleep/poison/shield awareness, and stamina management.
    """

    def __init__(self, name: str = "Heuristic Bot") -> None:
        super().__init__(name)

    def _base_rating(self, data: GameData, p: PokemonTemplate) -> float:
        off_score = 0.0
        util_score = 0.0
        for m in p.moves:
            if m.is_aoe:
                eff = (m.base_damage * 2.1) / max(1.0, 1.0 + 0.35 * m.cooldown)
                off_score = max(off_score, eff)
            elif m.is_attack:
                eff = m.base_damage / max(1.0, 1.0 + 0.25 * m.cooldown)
                off_score += 0.35 * eff
            elif m.is_heal:
                util_score += m.heal_amount * 0.38
            elif m.is_shield:
                util_score += 12.0
            if "burn" in m.effects:
                util_score += 12.0
            if "poison" in m.effects:
                util_score += 13.0
            if "sleep" in m.effects:
                util_score += 18.0
            if m.effects.get("lifesteal_ratio", 0) > 0:
                util_score += 7.0

        move_types = {m.type for m in p.moves if m.is_attack}
        se_union = set()
        for mt in move_types:
            se_union.update(data.type_chart[mt]["super_effective"])
        weaknesses = len(data.weaknesses_of(p.type))
        type_score = len(se_union) * 2.6 - weaknesses * 2.2

        return (p.hp * 0.22) + (p.speed * 0.26) + off_score + util_score + type_score

    def select_draft_pick(
        self,
        draft: DraftManager,
        player_id: int,
        mask: Sequence[bool],
        rng: random.Random,
    ) -> int:
        data = draft.data
        candidates = [i for i in legal_indices(mask) if i < data.pool_size]
        own_picks = [data.get_pokemon(pid) for pid in draft.picks[player_id]]
        opp_picks = [
            data.get_pokemon(pid)
            for opp_id, team in enumerate(draft.picks)
            if opp_id != player_id
            for pid in team
        ]

        best_id = candidates[0]
        best_score = -1e9
        for cid in candidates:
            cand = data.get_pokemon(cid)
            score = self._base_rating(data, cand)
            cand_weak = set(data.weaknesses_of(cand.type))
            cand_atk_types = {m.type for m in cand.moves if m.is_attack}

            for partner in own_picks:
                if cand.type == partner.type:
                    score -= 10.0
                partner_weak = set(data.weaknesses_of(partner.type))
                score -= len(cand_weak & partner_weak) * 3.0
                for w in partner_weak:
                    if any(data.type_modifier(mt, w) > 1.0 for mt in cand_atk_types):
                        score += 3.5

            for opp in opp_picks:
                if any(data.type_modifier(mt, opp.type) > 1.0 for mt in cand_atk_types):
                    score += 2.2
                if data.type_modifier(opp.type, cand.type) > 1.0:
                    score -= 1.8

            score += rng.uniform(0.0, 0.5)
            if score > best_score:
                best_score = score
                best_id = cid
        return best_id

    def select_slot_action(
        self,
        battle: Battle,
        side: int,
        actor_slot: int,
        mask: Sequence[bool],
        rng: random.Random,
    ) -> Action:
        data = battle.data
        st_cfg = battle.cfg.stamina
        own_team = battle.teams[side]
        opp_team = battle.teams[1 - side]
        actor = own_team[actor_slot]
        valid = legal_indices(mask)

        if not actor.alive or actor.sleeping:
            return Action.rest(actor_slot=actor_slot)

        stamina_coef = st_cfg.coef_base + (actor.stamina / st_cfg.coef_divisor)
        burn_mult = actor.burn.attack_multiplier if actor.burn else 1.0
        living_opps = sum(1 for p in opp_team if p.alive)

        best_action = Action.rest(actor_slot=actor_slot)
        best_score = -1e9

        for idx in valid:
            if idx == REST_ACTION_INDEX:
                if actor.stamina < 25:
                    score = 32.0
                elif actor.stamina < 40:
                    score = 21.0
                elif actor.stamina < 55:
                    score = 10.0
                else:
                    score = 1.0
                score += rng.uniform(0.0, 0.3)
                if score > best_score:
                    best_score = score
                    best_action = Action.rest(actor_slot=actor_slot)
                continue

            act = decode_slot_action(idx, actor_slot)
            move = actor.moves[act.move_slot]

            if move.is_shield:
                ally = own_team[act.target_slot]
                if ally.shield is not None:
                    score = -30.0
                elif 0.2 <= ally.hp_ratio <= 0.78:
                    score = 22.0 + (1.0 - ally.hp_ratio) * 18.0
                elif living_opps >= 2:
                    score = 14.0
                else:
                    score = 6.0
                score -= move.stamina_cost * 0.15
            elif move.is_heal:
                ally = own_team[act.target_slot]
                missing = ally.max_hp - ally.hp
                actual_heal = min(missing, move.heal_amount)
                if actual_heal <= 0:
                    score = -50.0
                elif ally.hp_ratio <= 0.45:
                    score = 18.0 + actual_heal * 0.95
                elif ally.hp_ratio <= 0.7:
                    score = 6.0 + actual_heal * 0.65
                else:
                    score = actual_heal * 0.25 - 12.0
                score -= move.stamina_cost * 0.15
            elif move.is_status:
                tgt = opp_team[act.target_slot]
                if "sleep" in move.effects and not tgt.sleeping and tgt.hp_ratio > 0.3:
                    # Prefer sleeping healthy, non-burned threats!
                    score = 32.0 + tgt.speed * 0.15 + tgt.hp_ratio * 12.0
                    if tgt.burn is not None:
                        score -= 18.0
                    if tgt.poison is not None:
                        score += 10.0  # Poison + Sleep combo!
                    score -= move.stamina_cost * 0.18
                elif "poison" in move.effects and tgt.poison is None and tgt.hp_ratio > 0.25:
                    score = 26.0 + tgt.hp_ratio * 10.0
                    if tgt.sleeping:
                        score += 14.0
                    score -= move.stamina_cost * 0.18
                else:
                    score = -40.0
            else:
                targets = [p for p in opp_team if p.alive] if move.is_aoe else [opp_team[act.target_slot]]
                total_ev = 0.0
                ko_bonus = 0.0
                util = 0.0
                wake_penalty = 0.0

                for tgt in targets:
                    type_mod = data.type_modifier(move.type, tgt.type)
                    shield_mod = tgt.shield.damage_multiplier if tgt.shield else 1.0
                    exp_dmg = move.base_damage * type_mod * stamina_coef * burn_mult * shield_mod
                    effective = min(tgt.hp, exp_dmg)
                    total_ev += effective

                    if exp_dmg >= tgt.hp:
                        ko_bonus += 24.0
                    elif tgt.hp_ratio < 0.35:
                        ko_bonus += 6.0

                    # Avoid waking a sleeping foe unless scoring a KO.
                    if tgt.sleeping and exp_dmg < tgt.hp:
                        wake_penalty += 18.0

                    if "burn" in move.effects and tgt.burn is None and tgt.hp_ratio > 0.35:
                        util += 14.0
                        if tgt.sleeping:
                            util -= 12.0
                    if "poison" in move.effects and tgt.poison is None and tgt.hp_ratio > 0.3:
                        util += 18.0
                        if tgt.sleeping:
                            util += 10.0

                ls = float(move.effects.get("lifesteal_ratio", 0.0))
                if ls > 0:
                    util += min(actor.max_hp - actor.hp, total_ev * ls) * 0.75
                rc = float(move.effects.get("recoil_ratio", 0.0))
                if rc > 0:
                    util -= total_ev * rc * (1.2 if actor.hp_ratio < 0.4 else 0.55)

                cost_penalty = move.stamina_cost * (0.08 if ko_bonus > 0 else 0.25)
                score = total_ev * 1.1 + ko_bonus + util - wake_penalty - cost_penalty

            score += rng.uniform(0.0, 0.3)
            if score > best_score:
                best_score = score
                best_action = act

        return best_action

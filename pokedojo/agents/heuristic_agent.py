"""Rule-based Heuristic Bot (Player 2 in plan.md)."""

from __future__ import annotations

import random
from typing import Sequence

from ..actions import REST_ACTION_INDEX, decode_battle_action, legal_indices
from ..battle import Battle
from ..config import GameData
from ..draft import DraftManager
from ..models import Action, PokemonTemplate
from .base import BaseAgent


class HeuristicBot(BaseAgent):
    """Drafts for base stats and type coverage; battles with type advantage,
    smart healing, KO seeking, and stamina rotation.
    """

    def __init__(self, name: str = "Heuristic Bot") -> None:
        super().__init__(name)

    def _base_rating(self, data: GameData, p: PokemonTemplate) -> float:
        off_score = 0.0
        util_score = 0.0
        for m in p.moves:
            if m.is_aoe:
                eff = (m.base_damage * 1.75) / max(1.0, 1.0 + 0.35 * m.cooldown)
                off_score = max(off_score, eff)
            elif m.is_attack:
                eff = m.base_damage / max(1.0, 1.0 + 0.25 * m.cooldown)
                off_score += 0.35 * eff
            elif m.is_heal:
                util_score += m.heal_amount * 0.45
            if "burn" in m.effects:
                util_score += 10.0
            if m.effects.get("lifesteal_ratio", 0) > 0:
                util_score += 6.0

        se_targets = len(data.type_chart[p.type]["super_effective"])
        weaknesses = len(data.weaknesses_of(p.type))
        type_score = se_targets * 3.0 - weaknesses * 2.5

        return (p.hp * 0.32) + (p.speed * 0.24) + off_score + util_score + type_score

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

            # Avoid duplicate types and shared weaknesses with partner.
            if own_picks:
                partner = own_picks[0]
                if cand.type == partner.type:
                    score -= 14.0
                cand_weak = set(data.weaknesses_of(cand.type))
                partner_weak = set(data.weaknesses_of(partner.type))
                shared = len(cand_weak & partner_weak)
                score -= shared * 4.5
                # Reward covering partner's weaknesses.
                for w in partner_weak:
                    if data.type_modifier(cand.type, w) > 1.0:
                        score += 5.0

            # Reward counter-coverage against already-drafted opponents.
            for opp in opp_picks:
                if data.type_modifier(cand.type, opp.type) > 1.0:
                    score += 3.0
                if data.type_modifier(opp.type, cand.type) > 1.0:
                    score -= 2.5

            # Tiny jitter to diversify ties.
            score += rng.uniform(0.0, 0.5)
            if score > best_score:
                best_score = score
                best_id = cid
        return best_id

    def select_battle_action(
        self,
        battle: Battle,
        side: int,
        mask: Sequence[bool],
        rng: random.Random,
    ) -> Action:
        data = battle.data
        st_cfg = battle.cfg.stamina
        own_team = battle.teams[side]
        opp_team = battle.teams[1 - side]
        valid = legal_indices(mask)

        # Evaluate every legal move.
        best_action = decode_battle_action(REST_ACTION_INDEX)
        best_score = -1e9

        both_low_stamina = all(
            (not p.alive) or p.stamina < 24 for p in own_team
        )
        living_own = [p for p in own_team if p.alive]
        max_own_stamina = max((p.stamina for p in living_own), default=0)

        for idx in valid:
            if idx == REST_ACTION_INDEX:
                score = 18.0 if both_low_stamina else 4.0
                if max_own_stamina < 20:
                    score += 12.0
                if score > best_score:
                    best_score = score
                    best_action = Action.rest()
                continue

            act = decode_battle_action(idx)
            actor = own_team[act.actor_slot]
            move = actor.moves[act.move_slot]
            stamina_coef = st_cfg.coef_base + (actor.stamina / st_cfg.coef_divisor)
            burn_mult = actor.burn.attack_multiplier if actor.burn else 1.0

            # Stamina rotation bias: encourage resting low-stamina actors when partner is fresher.
            partner_slot = 1 - act.actor_slot
            partner = own_team[partner_slot]
            rotation_adj = 0.0
            if partner.alive:
                st_diff = actor.stamina - partner.stamina
                rotation_adj = max(-8.0, min(8.0, st_diff * 0.14))
                if actor.stamina < 35 and partner.stamina >= 60:
                    rotation_adj -= 7.0

            if move.is_heal:
                ally = own_team[act.target_slot]
                missing_hp = ally.max_hp - ally.hp
                actual_heal = min(missing_hp, move.heal_amount)
                if actual_heal <= 0:
                    score = -50.0
                elif ally.hp_ratio <= 0.45:
                    score = 16.0 + actual_heal * 1.15
                elif ally.hp_ratio <= 0.65:
                    score = 6.0 + actual_heal * 0.85
                else:
                    score = actual_heal * 0.35 - 10.0
                score += rotation_adj - move.stamina_cost * 0.15
            else:
                targets = [p for p in opp_team if p.alive] if move.is_aoe else [opp_team[act.target_slot]]
                total_ev = 0.0
                ko_bonus = 0.0
                for tgt in targets:
                    type_mod = data.type_modifier(move.type, tgt.type)
                    exp_dmg = move.base_damage * type_mod * stamina_coef * burn_mult
                    effective = min(tgt.hp, exp_dmg)
                    total_ev += effective
                    if exp_dmg >= tgt.hp:
                        ko_bonus += 22.0
                    elif tgt.hp_ratio < 0.35:
                        ko_bonus += 6.0

                # Utility bonuses.
                util = 0.0
                if "burn" in move.effects:
                    for tgt in targets:
                        if tgt.burn is None and tgt.hp_ratio > 0.35:
                            util += 14.0
                lifesteal = float(move.effects.get("lifesteal_ratio", 0.0))
                if lifesteal > 0:
                    missing = actor.max_hp - actor.hp
                    util += min(missing, total_ev * lifesteal) * 0.85
                recoil = float(move.effects.get("recoil_ratio", 0.0))
                if recoil > 0:
                    self_dmg = total_ev * recoil
                    util -= self_dmg * (1.2 if actor.hp_ratio < 0.4 else 0.55)

                # Slight stamina conservation penalty when not scoring a KO.
                cost_penalty = move.stamina_cost * (0.08 if ko_bonus > 0 else 0.22)
                # Prefer faster actor slightly when tying on expected value.
                speed_bonus = actor.speed * 0.03
                score = total_ev * 1.15 + ko_bonus + util + rotation_adj + speed_bonus - cost_penalty

            score += rng.uniform(0.0, 0.25)
            if score > best_score:
                best_score = score
                best_action = act

        return best_action

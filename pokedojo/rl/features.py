"""Compact state, action, and draft feature extractors for pure-Python Actor-Critic."""

from __future__ import annotations

from typing import List

from ..actions import REST_ACTION_INDEX, decode_slot_action
from ..battle import Battle
from ..draft import DraftManager

STATE_FEAT_DIM = 14
ACTION_FEAT_DIM = 25
DRAFT_FEAT_DIM = 14


def extract_state_features(battle: Battle, side: int) -> List[float]:
    """Compact state vector phi(s) for the learned Critic V(s) = w_v . phi(s)."""
    own = battle.teams[side]
    opp = battle.teams[1 - side]
    max_st = max(1, battle.cfg.stamina.max)
    turn_cap = max(1, battle.cfg.battle.turn_cap)

    own_hp_pct = battle.team_hp_pct(side)
    opp_hp_pct = battle.team_hp_pct(1 - side)
    own_living = [p for p in own if p.alive]
    opp_living = [p for p in opp if p.alive]

    own_st = (sum(p.stamina for p in own_living) / (len(own_living) * max_st)) if own_living else 0.0
    opp_st = (sum(p.stamina for p in opp_living) / (len(opp_living) * max_st)) if opp_living else 0.0

    return [
        1.0,
        own_hp_pct - opp_hp_pct,
        (len(own_living) - len(opp_living)) / 3.0,
        own_st - opp_st,
        sum(1 for p in opp_living if p.sleeping) / 3.0,
        sum(1 for p in opp_living if p.poison is not None) / 3.0,
        sum(1 for p in opp_living if p.burn is not None) / 3.0,
        sum(1 for p in own_living if p.sleeping) / 3.0,
        sum(1 for p in own_living if p.poison is not None) / 3.0,
        sum(1 for p in own_living if p.burn is not None) / 3.0,
        sum(1 for p in own_living if p.shield is not None) / 3.0,
        sum(1 for p in opp_living if p.shield is not None) / 3.0,
        own_hp_pct,
        min(1.0, battle.round_number / turn_cap),
    ]


def extract_action_features(
    battle: Battle,
    side: int,
    actor_slot: int,
    action_index: int,
) -> List[float]:
    """Shared per-action feature vector psi(s, a) for the Battle Actor."""
    f = [0.0] * ACTION_FEAT_DIM
    own_team = battle.teams[side]
    opp_team = battle.teams[1 - side]
    actor = own_team[actor_slot]
    max_st = max(1, battle.cfg.stamina.max)
    actor_st_ratio = actor.stamina / max_st

    if action_index == REST_ACTION_INDEX:
        f[0] = 1.0
        f[1] = max(0.0, 1.0 - actor_st_ratio)
        f[2] = 1.0 if actor_st_ratio < 0.35 else 0.0
        living_opp_list = [p for p in opp_team if p.alive]
        if living_opp_list:
            avg_opp_speed = sum(p.speed for p in living_opp_list) / len(living_opp_list)
            f[24] = max(0.0, min(1.0, (actor.speed - avg_opp_speed) / 65.0))
        return f

    act = decode_slot_action(action_index, actor_slot)
    move = actor.moves[act.move_slot]
    st_cfg = battle.cfg.stamina
    stam_coef = st_cfg.coef_base + (actor.stamina / st_cfg.coef_divisor)
    burn_mult = actor.burn.attack_multiplier if actor.burn is not None else 1.0
    living_opps = sum(1 for p in opp_team if p.alive)

    f[21] = move.stamina_cost / max_st

    if move.is_heal:
        ally = own_team[act.target_slot]
        eff_heal = min(ally.max_hp - ally.hp, move.heal_amount)
        f[10] = 1.0
        f[11] = eff_heal / 100.0
        f[12] = (eff_heal / 100.0) * (1.0 - ally.hp_ratio)
        return f

    if move.is_shield:
        ally = own_team[act.target_slot]
        f[13] = 1.0
        if ally.shield is None:
            f[14] = living_opps / 3.0
            f[15] = 1.0 - ally.hp_ratio
        else:
            f[14] = -1.0
        return f

    if move.is_status:
        tgt = opp_team[act.target_slot]
        if "sleep" in move.effects and not tgt.sleeping and tgt.burn is None:
            f[16] = 1.0
            f[17] = tgt.hp_ratio * (tgt.speed / 105.0)
        if "poison" in move.effects and tgt.poison is None:
            f[18] = tgt.hp_ratio
            if tgt.sleeping:
                f[19] = 1.0
        return f

    # Attack (single or AoE)
    targets = [p for p in opp_team if p.alive] if move.is_aoe else [opp_team[act.target_slot]]
    n_t = max(1, len(targets))
    total_dmg = 0.0
    sum_adv = 0.0
    ko_cnt = 0.0
    sum_low = 0.0
    wake_non_ko = 0.0
    applies_poison = 0.0
    poison_sleep = 0.0
    applies_burn = 0.0

    for tgt in targets:
        t_mod = battle.data.type_modifier(move.type, tgt.type)
        sh_mod = tgt.shield.damage_multiplier if tgt.shield is not None else 1.0
        exp_dmg = move.base_damage * t_mod * stam_coef * burn_mult * sh_mod
        eff_dmg = min(tgt.hp, exp_dmg)
        total_dmg += eff_dmg
        sum_adv += (t_mod - 1.0)
        sum_low += (1.0 - tgt.hp_ratio)
        if exp_dmg >= tgt.hp:
            ko_cnt += 1.0
        elif tgt.sleeping:
            wake_non_ko += 1.0
        if "poison" in move.effects and tgt.poison is None:
            applies_poison += tgt.hp_ratio
            if tgt.sleeping:
                poison_sleep += 1.0
        if "burn" in move.effects and tgt.burn is None and not tgt.sleeping:
            applies_burn += tgt.hp_ratio

    f[3] = 1.0
    f[4] = 1.0 if move.is_aoe else 0.0
    f[5] = total_dmg / 100.0
    f[6] = sum_adv / n_t
    f[7] = min(1.5, ko_cnt)
    f[8] = sum_low / n_t
    f[9] = min(1.5, wake_non_ko)
    f[18] = min(1.5, applies_poison)
    f[19] = min(1.0, poison_sleep)
    f[20] = min(1.5, applies_burn)

    ls = float(move.effects.get("lifesteal_ratio", 0.0))
    if ls > 0:
        f[22] = min(actor.max_hp - actor.hp, total_dmg * ls) / 100.0
    rc = float(move.effects.get("recoil_ratio", 0.0))
    if rc > 0:
        f[23] = (total_dmg * rc) / max(1.0, actor.hp)
    return f


def extract_draft_features(draft: DraftManager, player_id: int, pokemon_id: int) -> List[float]:
    """Shared per-candidate feature vector for drafting Pokemon pokemon_id."""
    data = draft.data
    p = data.get_pokemon(pokemon_id)
    own_picks = [data.get_pokemon(pid) for pid in draft.picks[player_id]]
    opp_picks = [
        data.get_pokemon(pid)
        for oid, team in enumerate(draft.picks)
        if oid != player_id
        for pid in team
    ]

    atk_moves = [m for m in p.moves if m.is_attack]
    avg_atk = (sum(m.base_damage for m in atk_moves) / len(atk_moves)) if atk_moves else 0.0
    atk_types = {m.type for m in atk_moves}
    se_union = set()
    for mt in atk_types:
        se_union.update(data.type_chart[mt]["super_effective"])
    weaknesses = data.weaknesses_of(p.type)

    same_type = sum(1 for mate in own_picks if mate.type == p.type)
    covers_own = 0
    for mate in own_picks:
        for w in data.weaknesses_of(mate.type):
            if any(data.type_modifier(mt, w) > 1.0 for mt in atk_types):
                covers_own += 1
    counters_opp = sum(
        1 for op in opp_picks if any(data.type_modifier(mt, op.type) > 1.0 for mt in atk_types)
    )

    return [
        1.0,
        p.hp / 265.0,
        p.speed / 105.0,
        avg_atk / 50.0,
        1.0 if any(m.is_aoe for m in p.moves) else 0.0,
        1.0 if any(m.is_heal for m in p.moves) else 0.0,
        1.0 if any(m.is_shield for m in p.moves) else 0.0,
        1.0 if any("sleep" in m.effects for m in p.moves) else 0.0,
        1.0 if any("poison" in m.effects or "burn" in m.effects for m in p.moves) else 0.0,
        len(se_union) / 6.0,
        len(weaknesses) / 4.0,
        same_type / 2.0,
        covers_own / 3.0,
        counters_opp / 4.0,
    ]

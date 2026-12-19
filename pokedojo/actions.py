"""Discrete(31) action encoding/decoding and per-slot masking for PokeDojo v3.

Action space (31):
  0..20 : Draft Pokemon id 0..20
  21..29: Battle action for currently-selected actor_slot = 21 + move*3 + target
  30    : Individual Rest (or forced sleep-skip when asleep / fainted skip)
"""

from __future__ import annotations

from typing import List, Sequence

from .models import Action, PokemonState

DRAFT_ACTION_COUNT = 21
TEAM_SIZE = 3
BATTLE_ACTION_OFFSET = 21
BATTLE_ACTION_COUNT = 9  # move(3) * target(3)
REST_ACTION_INDEX = 30
TOTAL_ACTION_COUNT = 31

# Observation layout (151 dims):
#   phase_flag (1)
#   draft_availability (21)
#   draft_pick_index (1)
#   draft_own_picks (21)
#   draft_other_picks (21)
#   active_slot_onehot (3)
#   battle_pokemon (6 * 12 = 72)  [own_0, own_1, own_2, opp_0, opp_1, opp_2]
#     each: type_id, speed, hp%, stamina%, cd0, cd1, cd2, alive, burned, poisoned, sleeping, shielded
#   round_features (2)            [round/cap, remaining/cap]
#   actor_move_matchups (3 * 3 = 9)  type_mod(move_m.type, opp_t.type) - 0.5
DRAFT_OBS_DIM = 21 + 1 + 21 + 21  # 64
BATTLE_OBS_DIM = 3 + 72 + 2 + 9   # 86
OBS_DIM = 1 + DRAFT_OBS_DIM + BATTLE_OBS_DIM  # 151


def encode_draft_action(pokemon_id: int) -> int:
    if not (0 <= pokemon_id < DRAFT_ACTION_COUNT):
        raise ValueError(f"Invalid draft pokemon_id: {pokemon_id}")
    return pokemon_id


def encode_slot_action(action: Action) -> int:
    if action.is_rest:
        return REST_ACTION_INDEX
    assert action.move_slot is not None
    assert action.target_slot is not None
    return BATTLE_ACTION_OFFSET + action.move_slot * TEAM_SIZE + action.target_slot


def decode_slot_action(action_index: int, actor_slot: int) -> Action:
    if action_index == REST_ACTION_INDEX:
        return Action.rest(actor_slot=actor_slot)
    if not (BATTLE_ACTION_OFFSET <= action_index < REST_ACTION_INDEX):
        raise ValueError(f"Invalid battle action index: {action_index}")
    offset = action_index - BATTLE_ACTION_OFFSET
    move_slot = offset // TEAM_SIZE
    target_slot = offset % TEAM_SIZE
    return Action.use_move(actor_slot=actor_slot, move_slot=move_slot, target_slot=target_slot)


def compute_draft_mask(available_ids: Sequence[int], pool_size: int = DRAFT_ACTION_COUNT) -> List[bool]:
    mask = [False] * TOTAL_ACTION_COUNT
    for pid in available_ids:
        if 0 <= pid < pool_size:
            mask[pid] = True
    return mask


def compute_slot_mask(
    own_team: Sequence[PokemonState],
    opp_team: Sequence[PokemonState],
    actor_slot: int,
) -> List[bool]:
    """Compute Discrete(31) legality mask for one Pokemon slot choosing its action."""
    mask = [False] * TOTAL_ACTION_COUNT
    actor = own_team[actor_slot]

    # If fainted or asleep, only Rest/Skip (30) is legal.
    if not actor.alive or actor.sleeping:
        mask[REST_ACTION_INDEX] = True
        return mask

    opp_any_alive = any(p.alive for p in opp_team)

    for move_slot, move in enumerate(actor.moves):
        if actor.cooldowns[move_slot] > 0:
            continue
        if actor.stamina < move.stamina_cost:
            continue

        if move.is_aoe:
            if opp_any_alive:
                mask[BATTLE_ACTION_OFFSET + move_slot * TEAM_SIZE + 0] = True
        elif move.is_heal or move.is_shield:
            for target_slot, ally in enumerate(own_team):
                if not ally.alive:
                    continue
                if move.self_only and target_slot != actor_slot:
                    continue
                mask[BATTLE_ACTION_OFFSET + move_slot * TEAM_SIZE + target_slot] = True
        else:
            # single_attack or enemy-targeted status (e.g., sleep)
            for target_slot, enemy in enumerate(opp_team):
                if not enemy.alive:
                    continue
                # Prevent wasting sleep or poison status moves on an already afflicted target.
                if "sleep" in move.effects and enemy.sleeping:
                    continue
                if move.is_status and "poison" in move.effects and enemy.poison is not None:
                    continue
                mask[BATTLE_ACTION_OFFSET + move_slot * TEAM_SIZE + target_slot] = True

    mask[REST_ACTION_INDEX] = True
    return mask


def legal_indices(mask: Sequence[bool]) -> List[int]:
    return [i for i, ok in enumerate(mask) if ok]

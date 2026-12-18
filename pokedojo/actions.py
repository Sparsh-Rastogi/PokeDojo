"""Discrete(27) action encoding/decoding and action masking helpers."""

from __future__ import annotations

from typing import List, Sequence

from .models import Action, PokemonState

DRAFT_ACTION_COUNT = 14
BATTLE_ACTION_OFFSET = 14
BATTLE_ACTION_COUNT = 12  # actor(2) * move(3) * target(2)
REST_ACTION_INDEX = 26
TOTAL_ACTION_COUNT = 27

# Observation layout:
#   phase_flag (1)
#   draft_availability (14)
#   draft_pick_index (1)
#   draft_own_picks (14)
#   draft_other_picks (14)
#   battle_pokemon (4 * 9 = 36)
#   round_features (2)
#   matchup_matrix (4)
OBS_DIM = 1 + 14 + 1 + 14 + 14 + 36 + 2 + 4  # 86


def encode_draft_action(pokemon_id: int) -> int:
    if not (0 <= pokemon_id < DRAFT_ACTION_COUNT):
        raise ValueError(f"Invalid draft pokemon_id: {pokemon_id}")
    return pokemon_id


def encode_battle_action(action: Action) -> int:
    if action.is_rest:
        return REST_ACTION_INDEX
    assert action.actor_slot is not None
    assert action.move_slot is not None
    assert action.target_slot is not None
    return (
        BATTLE_ACTION_OFFSET
        + action.actor_slot * 6
        + action.move_slot * 2
        + action.target_slot
    )


def decode_battle_action(action_index: int) -> Action:
    if action_index == REST_ACTION_INDEX:
        return Action.rest()
    if not (BATTLE_ACTION_OFFSET <= action_index < REST_ACTION_INDEX):
        raise ValueError(f"Invalid battle action index: {action_index}")
    offset = action_index - BATTLE_ACTION_OFFSET
    actor_slot = offset // 6
    rem = offset % 6
    move_slot = rem // 2
    target_slot = rem % 2
    return Action.use_move(actor_slot=actor_slot, move_slot=move_slot, target_slot=target_slot)


def compute_draft_mask(available_ids: Sequence[int], pool_size: int = DRAFT_ACTION_COUNT) -> List[bool]:
    mask = [False] * TOTAL_ACTION_COUNT
    for pid in available_ids:
        if 0 <= pid < pool_size:
            mask[pid] = True
    return mask


def compute_battle_mask(
    own_team: Sequence[PokemonState],
    opp_team: Sequence[PokemonState],
) -> List[bool]:
    """Compute Discrete(27) legality mask for one side in battle."""
    mask = [False] * TOTAL_ACTION_COUNT
    opp_any_alive = any(p.alive for p in opp_team)

    for actor_slot, actor in enumerate(own_team):
        if not actor.alive:
            continue
        for move_slot, move in enumerate(actor.moves):
            if actor.cooldowns[move_slot] > 0:
                continue
            if actor.stamina < move.stamina_cost:
                continue

            if move.is_aoe:
                # AoE ignores target, so only target=0 is valid to avoid duplicates.
                if opp_any_alive:
                    idx = BATTLE_ACTION_OFFSET + actor_slot * 6 + move_slot * 2 + 0
                    mask[idx] = True
            elif move.is_heal:
                for target_slot, ally in enumerate(own_team):
                    if not ally.alive:
                        continue
                    if move.self_only and target_slot != actor_slot:
                        continue
                    idx = BATTLE_ACTION_OFFSET + actor_slot * 6 + move_slot * 2 + target_slot
                    mask[idx] = True
            else:
                for target_slot, enemy in enumerate(opp_team):
                    if not enemy.alive:
                        continue
                    idx = BATTLE_ACTION_OFFSET + actor_slot * 6 + move_slot * 2 + target_slot
                    mask[idx] = True

    # Team Rest is always legal during battle.
    mask[REST_ACTION_INDEX] = True
    return mask


def legal_indices(mask: Sequence[bool]) -> List[int]:
    return [i for i, ok in enumerate(mask) if ok]

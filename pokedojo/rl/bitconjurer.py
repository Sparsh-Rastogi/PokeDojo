"""Hierarchical PPO v3 (`rl_bitconjurer`) for PokeDojo v3.

Key v3 breakthroughs (built directly on v2 forensics):
  - Option-Aware Manager: ManagerActor sees exact per-option tactical summary features
    (best single dmg/KO, best AoE dmg across living foes, best sleep/poison/status value,
    best effective heal/shield value, rest urgency & stamina) with a Residual Linear Skip!
    This eliminates Manager blindness AND fixes the chicken-and-egg collapse where
    SUSTAIN_HEAL_SHIELD (1.0%), CONTROL_STATUS (0.3%), and SPREAD_AOE (0.2%) starved.
  - Anti-Collapse Exploration: soft minimum probability floor on legal options during
    Stage 1a/1b so ALL 5 options and their Worker policies converge cleanly.
  - Strong-Rival Tournament Curriculum: RL-Large + Heuristic appear in nearly every Stage 2/3
    tournament lobby so both Battle AND Draft learn to defeat the Chikorita/Chimchar/Koffing
    core and beat Heuristic on end-of-match HP% tie-breakers.
  - Faster, stronger Draft updates (lr_skip=1e-2, draft_epochs=5, target_kl=0.04) with
    28-dim enriched features (split poison/burn, lifesteal, recoil, shared weaknesses, role ctx).
  - Keeps ALL v2 fixes: decoupled 6-network A/C, per-slot GAE, exact battle.py event schema
    rewards, anti-over-rest + missed-KO penalty, pure-NumPy rollout inference (~24 battles/s).
"""

from __future__ import annotations

import json
import math
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..actions import (
    REST_ACTION_INDEX,
    TOTAL_ACTION_COUNT,
    decode_slot_action,
    legal_indices,
)
from ..battle import Battle
from ..config import GameData
from ..draft import DraftManager
from ..engine import collect_team_actions
from ..models import Action, RoundResult
from ..tournament import Tournament
from .features import (
    ACTION_FEAT_DIM,
    DRAFT_FEAT_DIM,
    STATE_FEAT_DIM,
    extract_action_features,
    extract_draft_features,
    extract_state_features,
)

CHECKPOINT_FORMAT = "pokedojo_hier_ppo_v6"
OPT_DEF_VERSION = 6

# Precomputed immutable Action cache (31 * 3 = 93)
_ACTION_CACHE: Dict[Tuple[int, int], Action] = {}
for _slot in range(3):
    for _idx in range(21, TOTAL_ACTION_COUNT):
        _ACTION_CACHE[(_idx, _slot)] = decode_slot_action(_idx, _slot)


def _fast_decode(action_index: int, actor_slot: int) -> Action:
    return _ACTION_CACHE[(action_index, actor_slot)]


# Tactical options
OPT_AGGRESSIVE_KO = 0
OPT_SPREAD_AOE = 1
OPT_CONTROL_STATUS = 2
OPT_SUSTAIN_HEAL_SHIELD = 3
OPT_CONSERVE_REST = 4
NUM_OPTIONS = 5
OPTION_NAMES = (
    "AGGRESSIVE_KO",
    "SPREAD_AOE",
    "CONTROL_STATUS",
    "SUSTAIN_HEAL_SHIELD",
    "CONSERVE_REST",
)

# Feature dimensions
MANAGER_STATE_DIM = STATE_FEAT_DIM + 10 + 4 + 4  # 32
MANAGER_OPT_FEAT_DIM = 9                         # separates high_st_rest from wake_risk!
WORKER_STATE_DIM = STATE_FEAT_DIM                # 14
WORKER_ACTION_DIM = ACTION_FEAT_DIM + 5          # 29
DRAFT_CTX_DIM = 9
DRAFT_EXTRA_DIM = 5
DRAFT_BASE_EXT_DIM = DRAFT_FEAT_DIM + DRAFT_EXTRA_DIM  # 19
DRAFT_CAND_DIM = DRAFT_CTX_DIM + DRAFT_BASE_EXT_DIM    # 28

# Tuned Reward Configuration (v5 — long-horizon sustain/control + high HP% tie-break wins)
REWARD_CONFIG: Dict[str, Any] = {
    "w_hp": 1.8,
    "w_ko": 0.90,
    "w_self_ko": -0.25,
    "w_heal": 2.00,
    "w_shield_mit": 1.60,
    "p_shield_waste": -0.02,
    "w_stam_diff": 0.12,
    "low_stam_thresh": 25,
    "p_low_stam": -0.03,
    "r_smart_rest": 0.22,
    "rest_smart_thresh": 0.35,
    "p_waste_rest": -0.32,
    "rest_waste_thresh": 0.45,
    "p_missed_ko_rest": -0.40,
    "r_sleep": 0.70,
    "r_burn": 0.36,
    "r_poison": 0.34,
    "r_poison_on_sleep": 0.25,
    "p_wake_early": -0.35,
    "p_focus_scale": -0.05,
    "r_se_hit": 0.08,
    "p_nve_hit": -0.06,
    "p_fizzle": -0.08,
    "p_recoil_low_hp": -0.10,
    "r_win": 3.2,
    "r_loss": -3.2,
    "r_draw": -0.25,
    "w_hp_tiebreak": 1.60,
    "manager_status_weight": 0.95,
    "worker_ext_scale": 0.65,
    "align_clip": (-0.30, 0.45),
    "manager_clip": (-5.5, 5.5),
    "worker_clip": (-5.5, 5.5),
    # Draft & tournament
    "draft_cover_weak": 0.14,
    "draft_counter_opp": 0.08,
    "draft_dup_type": -0.22,
    "draft_role_div": 0.08,
    "draft_sleep_psn_combo": 0.18,
    "tourn_match_win": 0.70,
    "tourn_match_draw": 0.00,
    "tourn_match_loss": -0.70,
    "tourn_hp_tiebreak": 0.55,
    "tourn_rank_bonus": {1: 3.0, 2: 0.9, 3: 0.0, 4: -0.7, 5: -1.6},
    "draft_clip": (-5.5, 6.5),
}


def _clip(x: float, lo: float, hi: float) -> float:
    return lo if x < lo else (hi if x > hi else x)


def _ortho_init(module: nn.Module, gain: float) -> None:
    if isinstance(module, nn.Linear):
        nn.init.orthogonal_(module.weight, gain=gain)
        if module.bias is not None:
            nn.init.zeros_(module.bias)


# ---------------------------------------------------------------------------
# Decoupled Actor & Critic Networks (v3: Option-Aware Manager with Skip!)
# ---------------------------------------------------------------------------

class ManagerActor(nn.Module):
    """Scores each legal tactical option o using its exact utility summary + state context."""

    def __init__(
        self,
        state_dim: int = MANAGER_STATE_DIM,
        opt_feat_dim: int = MANAGER_OPT_FEAT_DIM,
        num_options: int = NUM_OPTIONS,
        enc_dim: int = 32,
    ) -> None:
        super().__init__()
        self.w_skip = nn.Linear(opt_feat_dim, 1, bias=False)
        nn.init.zeros_(self.w_skip.weight)

        self.opt_emb = nn.Embedding(num_options, 8)
        nn.init.normal_(self.opt_emb.weight, 0.0, 0.1)

        self.state_enc = nn.Sequential(
            nn.Linear(state_dim, 48),
            nn.Tanh(),
            nn.Linear(48, enc_dim),
            nn.Tanh(),
        )
        self.mlp = nn.Sequential(
            nn.Linear(enc_dim + opt_feat_dim + 8, 32),
            nn.Tanh(),
            nn.Linear(32, 1),
        )
        g = 5.0 / 3.0
        _ortho_init(self.state_enc[0], g)
        _ortho_init(self.state_enc[2], g)
        _ortho_init(self.mlp[0], g)
        _ortho_init(self.mlp[2], 0.1)

    def forward(self, s_h: torch.Tensor, opt_feats: torch.Tensor, opt_mask: torch.Tensor) -> torch.Tensor:
        """
        s_h: (B, state_dim)
        opt_feats: (B, K, opt_feat_dim)
        opt_mask: (B, K) bool
        """
        skip = self.w_skip(opt_feats).squeeze(-1)  # (B, K)
        h = self.state_enc(s_h).unsqueeze(1).expand(-1, opt_feats.size(1), -1)  # (B, K, enc)
        emb = self.opt_emb.weight.unsqueeze(0).expand(s_h.size(0), -1, -1)      # (B, K, 8)
        resid = self.mlp(torch.cat([h, opt_feats, emb], dim=-1)).squeeze(-1)    # (B, K)
        return (skip + resid).masked_fill(~opt_mask, -1e9)


class ManagerCritic(nn.Module):
    def __init__(self, state_dim: int = MANAGER_STATE_DIM) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, 64),
            nn.Tanh(),
            nn.Linear(64, 32),
            nn.Tanh(),
            nn.Linear(32, 1),
        )
        g = 5.0 / 3.0
        _ortho_init(self.net[0], g)
        _ortho_init(self.net[2], g)
        _ortho_init(self.net[4], 1.0)

    def forward(self, s_h: torch.Tensor) -> torch.Tensor:
        return self.net(s_h).squeeze(-1)


class WorkerActor(nn.Module):
    def __init__(
        self,
        state_dim: int = WORKER_STATE_DIM,
        action_dim: int = WORKER_ACTION_DIM,
        num_options: int = NUM_OPTIONS,
        opt_emb_dim: int = 8,
    ) -> None:
        super().__init__()
        self.w_skip = nn.Linear(action_dim, 1, bias=False)
        nn.init.zeros_(self.w_skip.weight)

        self.opt_bias = nn.Embedding(num_options, action_dim)
        nn.init.zeros_(self.opt_bias.weight)

        self.opt_emb = nn.Embedding(num_options, opt_emb_dim)
        nn.init.normal_(self.opt_emb.weight, 0.0, 0.1)

        self.state_enc = nn.Sequential(
            nn.Linear(state_dim + opt_emb_dim, 48),
            nn.Tanh(),
            nn.Linear(48, 24),
            nn.Tanh(),
        )
        self.mlp = nn.Sequential(
            nn.Linear(24 + action_dim, 32),
            nn.Tanh(),
            nn.Linear(32, 1),
        )
        g = 5.0 / 3.0
        _ortho_init(self.state_enc[0], g)
        _ortho_init(self.state_enc[2], g)
        _ortho_init(self.mlp[0], g)
        _ortho_init(self.mlp[2], 0.1)

    def forward(
        self,
        s_l: torch.Tensor,
        opt_id: torch.Tensor,
        act_feats: torch.Tensor,
        act_valid_mask: torch.Tensor,
    ) -> torch.Tensor:
        skip = self.w_skip(act_feats).squeeze(-1)
        ob = self.opt_bias(opt_id).unsqueeze(1)
        opt_skip = (ob * act_feats).sum(dim=-1)
        emb = self.opt_emb(opt_id)
        h = self.state_enc(torch.cat([s_l, emb], dim=-1))
        h_exp = h.unsqueeze(1).expand(-1, act_feats.size(1), -1)
        resid = self.mlp(torch.cat([h_exp, act_feats], dim=-1)).squeeze(-1)
        return (skip + opt_skip + resid).masked_fill(~act_valid_mask, -1e9)


class WorkerCritic(nn.Module):
    def __init__(self, state_dim: int = WORKER_STATE_DIM, num_options: int = NUM_OPTIONS, opt_emb_dim: int = 8) -> None:
        super().__init__()
        self.opt_emb = nn.Embedding(num_options, opt_emb_dim)
        nn.init.normal_(self.opt_emb.weight, 0.0, 0.1)
        self.net = nn.Sequential(
            nn.Linear(state_dim + opt_emb_dim, 48),
            nn.Tanh(),
            nn.Linear(48, 24),
            nn.Tanh(),
            nn.Linear(24, 1),
        )
        g = 5.0 / 3.0
        _ortho_init(self.net[0], g)
        _ortho_init(self.net[2], g)
        _ortho_init(self.net[4], 1.0)

    def forward(self, s_l: torch.Tensor, opt_id: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([s_l, self.opt_emb(opt_id)], dim=-1)).squeeze(-1)


class DraftActor(nn.Module):
    def __init__(self, cand_dim: int = DRAFT_CAND_DIM) -> None:
        super().__init__()
        self.w_skip = nn.Linear(cand_dim, 1, bias=False)
        nn.init.zeros_(self.w_skip.weight)
        self.mlp = nn.Sequential(
            nn.Linear(cand_dim, 32),
            nn.Tanh(),
            nn.Linear(32, 16),
            nn.Tanh(),
            nn.Linear(16, 1),
        )
        g = 5.0 / 3.0
        _ortho_init(self.mlp[0], g)
        _ortho_init(self.mlp[2], g)
        _ortho_init(self.mlp[4], 0.1)

    def forward(self, cand_feats: torch.Tensor, cand_mask: torch.Tensor) -> torch.Tensor:
        return (self.w_skip(cand_feats).squeeze(-1) + self.mlp(cand_feats).squeeze(-1)).masked_fill(~cand_mask, -1e9)


class DraftCritic(nn.Module):
    def __init__(self, cand_dim: int = DRAFT_CAND_DIM) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(cand_dim, 32),
            nn.Tanh(),
            nn.Linear(32, 1),
        )
        _ortho_init(self.net[0], 5.0 / 3.0)
        _ortho_init(self.net[2], 1.0)

    def forward(self, cand_feats: torch.Tensor, cand_mask: torch.Tensor) -> torch.Tensor:
        m_f = cand_mask.unsqueeze(-1).to(cand_feats.dtype)
        pooled = (cand_feats * m_f).sum(dim=1) / m_f.sum(dim=1).clamp(min=1.0)
        return self.net(pooled).squeeze(-1)


class HierarchicalPPOModel(nn.Module):
    def __init__(self, arch_config: Optional[Dict[str, int]] = None) -> None:
        super().__init__()
        cfg = {
            "manager_state_dim": MANAGER_STATE_DIM,
            "manager_opt_feat_dim": MANAGER_OPT_FEAT_DIM,
            "worker_state_dim": WORKER_STATE_DIM,
            "worker_action_dim": WORKER_ACTION_DIM,
            "draft_cand_dim": DRAFT_CAND_DIM,
            "num_options": NUM_OPTIONS,
        }
        if arch_config:
            cfg.update(arch_config)
        self.arch_config = cfg

        self.manager_actor = ManagerActor(cfg["manager_state_dim"], cfg["manager_opt_feat_dim"], cfg["num_options"])
        self.manager_critic = ManagerCritic(cfg["manager_state_dim"])
        self.worker_actor = WorkerActor(cfg["worker_state_dim"], cfg["worker_action_dim"], cfg["num_options"])
        self.worker_critic = WorkerCritic(cfg["worker_state_dim"], cfg["num_options"])
        self.draft_actor = DraftActor(cfg["draft_cand_dim"])
        self.draft_critic = DraftCritic(cfg["draft_cand_dim"])
        self._np: Dict[str, Any] = {}
        self.sync_numpy()

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def sync_numpy(self) -> None:
        def _lin(layer: nn.Linear) -> Tuple[np.ndarray, Optional[np.ndarray]]:
            return layer.weight.detach().numpy().T.copy(), (
                layer.bias.detach().numpy().copy() if layer.bias is not None else None
            )

        self._np = {
            "m_skip": self.manager_actor.w_skip.weight.detach().numpy()[0].copy(),
            "m_oe": self.manager_actor.opt_emb.weight.detach().numpy().copy(),
            "mse0": _lin(self.manager_actor.state_enc[0]),
            "mse2": _lin(self.manager_actor.state_enc[2]),
            "mmlp0": _lin(self.manager_actor.mlp[0]),
            "mmlp2": _lin(self.manager_actor.mlp[2]),
            "mc0": _lin(self.manager_critic.net[0]),
            "mc2": _lin(self.manager_critic.net[2]),
            "mc4": _lin(self.manager_critic.net[4]),
            "w_skip": self.worker_actor.w_skip.weight.detach().numpy()[0].copy(),
            "w_ob": self.worker_actor.opt_bias.weight.detach().numpy().copy(),
            "w_oe": self.worker_actor.opt_emb.weight.detach().numpy().copy(),
            "wse0": _lin(self.worker_actor.state_enc[0]),
            "wse2": _lin(self.worker_actor.state_enc[2]),
            "wmlp0": _lin(self.worker_actor.mlp[0]),
            "wmlp2": _lin(self.worker_actor.mlp[2]),
            "wc_oe": self.worker_critic.opt_emb.weight.detach().numpy().copy(),
            "wc0": _lin(self.worker_critic.net[0]),
            "wc2": _lin(self.worker_critic.net[2]),
            "wc4": _lin(self.worker_critic.net[4]),
            "d_skip": self.draft_actor.w_skip.weight.detach().numpy()[0].copy(),
            "dm0": _lin(self.draft_actor.mlp[0]),
            "dm2": _lin(self.draft_actor.mlp[2]),
            "dm4": _lin(self.draft_actor.mlp[4]),
            "dc0": _lin(self.draft_critic.net[0]),
            "dc2": _lin(self.draft_critic.net[2]),
        }

    def np_manager(self, s_h: np.ndarray, opt_feats: np.ndarray, opt_mask: np.ndarray, need_val: bool = True) -> Tuple[np.ndarray, float]:
        npw = self._np
        skip = opt_feats @ npw["m_skip"]  # (K,)
        w0, b0 = npw["mse0"]; w2, b2 = npw["mse2"]
        h = np.tanh(s_h @ w0 + b0)
        h = np.tanh(h @ w2 + b2)
        h_rep = np.broadcast_to(h, (NUM_OPTIONS, h.shape[0]))
        mlp_in = np.concatenate([h_rep, opt_feats, npw["m_oe"]], axis=1)
        mw0, mb0 = npw["mmlp0"]; mw2, mb2 = npw["mmlp2"]
        mh = np.tanh(mlp_in @ mw0 + mb0)
        resid = (mh @ mw2 + mb2)[:, 0]
        logits = np.where(opt_mask, skip + resid, -1e9)
        val = 0.0
        if need_val:
            cw0, cb0 = npw["mc0"]; cw2, cb2 = npw["mc2"]; cw4, cb4 = npw["mc4"]
            ch = np.tanh(s_h @ cw0 + cb0)
            ch = np.tanh(ch @ cw2 + cb2)
            val = float((ch @ cw4 + cb4)[0])
        return logits, val

    def np_worker(self, s_l: np.ndarray, opt_id: int, af: np.ndarray, need_val: bool = True) -> Tuple[np.ndarray, float]:
        npw = self._np
        skip = af @ npw["w_skip"]
        opt_skip = af @ npw["w_ob"][opt_id]
        inp = np.concatenate([s_l, npw["w_oe"][opt_id]], axis=0)
        w0, b0 = npw["wse0"]; w2, b2 = npw["wse2"]
        h = np.tanh(inp @ w0 + b0)
        h = np.tanh(h @ w2 + b2)
        h_rep = np.broadcast_to(h, (af.shape[0], h.shape[0]))
        mlp_in = np.concatenate([h_rep, af], axis=1)
        mw0, mb0 = npw["wmlp0"]; mw2, mb2 = npw["wmlp2"]
        mh = np.tanh(mlp_in @ mw0 + mb0)
        logits = skip + opt_skip + (mh @ mw2 + mb2)[:, 0]
        val = 0.0
        if need_val:
            cinp = np.concatenate([s_l, npw["wc_oe"][opt_id]], axis=0)
            cw0, cb0 = npw["wc0"]; cw2, cb2 = npw["wc2"]; cw4, cb4 = npw["wc4"]
            ch = np.tanh(cinp @ cw0 + cb0)
            ch = np.tanh(ch @ cw2 + cb2)
            val = float((ch @ cw4 + cb4)[0])
        return logits, val

    def np_draft(self, cf: np.ndarray, need_val: bool = True) -> Tuple[np.ndarray, float]:
        npw = self._np
        skip = cf @ npw["d_skip"]
        w0, b0 = npw["dm0"]; w2, b2 = npw["dm2"]; w4, b4 = npw["dm4"]
        h = np.tanh(cf @ w0 + b0)
        h = np.tanh(h @ w2 + b2)
        logits = skip + (h @ w4 + b4)[:, 0]
        val = 0.0
        if need_val:
            pooled = cf.mean(axis=0)
            cw0, cb0 = npw["dc0"]; cw2, cb2 = npw["dc2"]
            ch = np.tanh(pooled @ cw0 + cb0)
            val = float((ch @ cw2 + cb2)[0])
        return logits, val

    def save(self, path: Path, metadata: Optional[Dict[str, Any]] = None) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "format": CHECKPOINT_FORMAT,
            "opt_def_version": OPT_DEF_VERSION,
            "arch_config": dict(self.arch_config),
            "state_dict": {
                "manager_actor": self.manager_actor.state_dict(),
                "manager_critic": self.manager_critic.state_dict(),
                "worker_actor": self.worker_actor.state_dict(),
                "worker_critic": self.worker_critic.state_dict(),
                "draft_actor": self.draft_actor.state_dict(),
                "draft_critic": self.draft_critic.state_dict(),
            },
            "metadata": dict(metadata) if metadata else {},
        }
        torch.save(payload, str(path))
        with path.with_suffix(".meta.json").open("w", encoding="utf-8") as f:
            json.dump(
                {
                    "format": CHECKPOINT_FORMAT,
                    "opt_def_version": OPT_DEF_VERSION,
                    "arch_config": dict(self.arch_config),
                    "param_count": self.param_count(),
                    "metadata": dict(metadata) if metadata else {},
                },
                f,
                indent=2,
            )

    @classmethod
    def load(cls, path: Path) -> Tuple["HierarchicalPPOModel", Dict[str, Any]]:
        payload = torch.load(str(path), map_location="cpu", weights_only=True)
        if payload.get("format") != CHECKPOINT_FORMAT:
            raise ValueError(f"Unsupported checkpoint format: {payload.get('format')}")
        model = cls(arch_config=payload.get("arch_config"))
        sd = payload["state_dict"]
        model.manager_actor.load_state_dict(sd["manager_actor"])
        model.manager_critic.load_state_dict(sd["manager_critic"])
        model.worker_actor.load_state_dict(sd["worker_actor"])
        model.worker_critic.load_state_dict(sd["worker_critic"])
        model.draft_actor.load_state_dict(sd["draft_actor"])
        model.draft_critic.load_state_dict(sd["draft_critic"])
        model.eval()
        model.sync_numpy()
        return model, dict(payload.get("metadata", {}))


def _np_log_softmax(logits: np.ndarray) -> np.ndarray:
    m = float(logits.max())
    shifted = np.clip(logits - m, -30.0, 0.0)
    log_sum = math.log(float(np.exp(shifted).sum()) + 1e-12)
    return shifted - log_sum


# ---------------------------------------------------------------------------
# Multi-Slot Coordination & Option Masking
# ---------------------------------------------------------------------------

class RoundPlan:
    def __init__(self, team_size: int = 3) -> None:
        self.key: Optional[Tuple[int, int, int]] = None
        self.team_size = team_size
        self.reset(None)

    def reset(self, key: Optional[Tuple[int, int, int]]) -> None:
        self.key = key
        self.chosen_slots: set[int] = set()
        self.enemy_attack_counts: List[int] = [0] * self.team_size
        self.ally_support_targets: set[int] = set()
        self.enemy_sleep_targets: set[int] = set()
        self.option_counts: List[int] = [0] * NUM_OPTIONS

    def ensure_fresh(self, battle: Battle, side: int, actor_slot: int) -> None:
        key = (side, battle.round_number, id(battle))
        if self.key != key or actor_slot in self.chosen_slots:
            self.reset(key)

    def record(self, battle: Battle, side: int, actor_slot: int, option: int, action_index: int) -> None:
        self.chosen_slots.add(actor_slot)
        self.option_counts[option] += 1
        if action_index == REST_ACTION_INDEX:
            return
        act = _fast_decode(action_index, actor_slot)
        move = battle.teams[side][actor_slot].moves[act.move_slot]
        opp_team = battle.teams[1 - side]
        if move.is_heal or move.is_shield:
            self.ally_support_targets.add(act.target_slot)
        elif move.is_aoe and move.is_attack:
            for ti, enemy in enumerate(opp_team):
                if enemy.alive:
                    self.enemy_attack_counts[ti] += 1
        elif move.is_attack:
            self.enemy_attack_counts[act.target_slot] += 1
        if "sleep" in move.effects:
            if move.is_aoe:
                for ti, enemy in enumerate(opp_team):
                    if enemy.alive:
                        self.enemy_sleep_targets.add(ti)
            else:
                self.enemy_sleep_targets.add(act.target_slot)


def build_option_masks(
    battle: Battle,
    side: int,
    actor_slot: int,
    base_mask: Sequence[bool],
) -> Tuple[List[bool], List[List[int]]]:
    opt_actions: List[List[int]] = [[] for _ in range(NUM_OPTIONS)]
    actor = battle.teams[side][actor_slot]
    for idx in legal_indices(base_mask):
        if idx == REST_ACTION_INDEX:
            opt_actions[OPT_CONSERVE_REST].append(idx)
            continue
        act = _fast_decode(idx, actor_slot)
        move = actor.moves[act.move_slot]
        if move.is_heal or move.is_shield:
            opt_actions[OPT_SUSTAIN_HEAL_SHIELD].append(idx)
        elif move.is_status:
            opt_actions[OPT_CONTROL_STATUS].append(idx)
        elif move.is_attack and move.is_aoe:
            opt_actions[OPT_SPREAD_AOE].append(idx)
        elif move.is_attack:
            opt_actions[OPT_AGGRESSIVE_KO].append(idx)
    return [len(a) > 0 for a in opt_actions], opt_actions


# ---------------------------------------------------------------------------
# Feature Extractors (v3: adds per-option tactical summary matrix!)
# ---------------------------------------------------------------------------

def extract_worker_action_features(
    battle: Battle,
    side: int,
    actor_slot: int,
    action_index: int,
    plan: RoundPlan,
) -> List[float]:
    base = extract_action_features(battle, side, actor_slot, action_index)
    if action_index == REST_ACTION_INDEX:
        return base + [0.0, 0.0, 0.0, 0.0, 0.0]

    act = _fast_decode(action_index, actor_slot)
    own = battle.teams[side]
    opp = battle.teams[1 - side]
    move = own[actor_slot].moves[act.move_slot]

    planned_focus = 0.0
    focus_drop = 0.0
    ally_supported = 0.0
    enemy_sleep_tgt = 0.0
    cd_after = move.cooldown / 3.0

    if move.is_heal or move.is_shield:
        ally_supported = 1.0 if act.target_slot in plan.ally_support_targets else 0.0
    elif move.is_attack:
        if move.is_aoe:
            liv_idx = [i for i, p in enumerate(opp) if p.alive]
            if liv_idx:
                avg_cnt = sum(plan.enemy_attack_counts[i] for i in liv_idx) / len(liv_idx)
                planned_focus = min(1.5, avg_cnt / 2.0)
                k_est = int(round(avg_cnt)) + 1
                focus_drop = 1.0 - battle.cfg.battle.focus_multiplier(k_est)
        else:
            cnt = plan.enemy_attack_counts[act.target_slot]
            planned_focus = min(1.5, cnt / 2.0)
            focus_drop = 1.0 - battle.cfg.battle.focus_multiplier(cnt + 1)

    if "sleep" in move.effects:
        if move.is_aoe:
            enemy_sleep_tgt = 1.0 if any(i in plan.enemy_sleep_targets for i, p in enumerate(opp) if p.alive) else 0.0
        else:
            enemy_sleep_tgt = 1.0 if act.target_slot in plan.enemy_sleep_targets else 0.0

    return base + [planned_focus, focus_drop, ally_supported, enemy_sleep_tgt, cd_after]


def extract_manager_state_and_opt_feats(
    battle: Battle,
    side: int,
    actor_slot: int,
    base_state: Sequence[float],
    opt_actions: Sequence[Sequence[int]],
    plan: RoundPlan,
) -> Tuple[np.ndarray, np.ndarray, bool]:
    """
    Fast O(legal_moves) Manager state (32d) + per-option summary (5 x 9d).
    Skips full 29d Worker feature extraction for unchosen options (~2x faster rollouts!).
    """
    own = battle.teams[side]
    opp = battle.teams[1 - side]
    actor = own[actor_slot]
    max_st = max(1, battle.cfg.stamina.max)
    own_living = [p for p in own if p.alive]
    opp_living = [p for p in opp if p.alive]
    st_ratio = actor.stamina / max_st

    cds = actor.cooldowns
    actor_ctx = [
        actor.hp_ratio,
        st_ratio,
        cds[0] / 3.0 if len(cds) > 0 else 0.0,
        cds[1] / 3.0 if len(cds) > 1 else 0.0,
        cds[2] / 3.0 if len(cds) > 2 else 0.0,
        actor.speed / 105.0,
        1.0 if actor.sleeping else 0.0,
        1.0 if actor.poison is not None else 0.0,
        1.0 if actor.burn is not None else 0.0,
        1.0 if actor.shield is not None else 0.0,
    ]

    st_cfg = battle.cfg.stamina
    stam_coef = st_cfg.coef_base + (actor.stamina / st_cfg.coef_divisor)
    burn_mult = actor.burn.attack_multiplier if actor.burn is not None else 1.0
    n_liv_opp = len(opp_living)

    # [0] best_dmg_or_eff  [1] best_ko       [2] best_type_adv
    # [3] best_heal_or_shd [4] best_status   [5] rest_urgency
    # [6] min_stam_cost    [7] wake_risk     [8] high_st_rest
    opt_feats = np.zeros((NUM_OPTIONS, MANAGER_OPT_FEAT_DIM), dtype=np.float32)
    can_ko_any = False

    if opt_actions[OPT_CONSERVE_REST]:
        opt_feats[OPT_CONSERVE_REST, 5] = max(0.0, 1.0 - st_ratio)
        opt_feats[OPT_CONSERVE_REST, 8] = 1.0 if st_ratio >= 0.45 else 0.0

    for o in (OPT_AGGRESSIVE_KO, OPT_SPREAD_AOE):
        acts = opt_actions[o]
        if not acts:
            continue
        bd = 0.0; bko = 0.0; badv = -1.0; bst = 0.0; mcost = 1.0; mwake = 1.5
        for idx in acts:
            act = _fast_decode(idx, actor_slot)
            mv = actor.moves[act.move_slot]
            cost = mv.stamina_cost / max_st
            if cost < mcost:
                mcost = cost
            tgts = opp_living if mv.is_aoe else (opp[act.target_slot],)
            tot_d = 0.0; ko_c = 0.0; adv_s = 0.0; st_v = 0.0; wk = 0.0
            for tgt in tgts:
                tm = battle.data.type_modifier(mv.type, tgt.type)
                sm = tgt.shield.damage_multiplier if tgt.shield is not None else 1.0
                ed = mv.base_damage * tm * stam_coef * burn_mult * sm
                tot_d += min(tgt.hp, ed)
                adv_s += (tm - 1.0)
                if ed >= tgt.hp:
                    ko_c += 1.0
                elif tgt.sleeping:
                    wk += 1.0
                if "poison" in mv.effects and tgt.poison is None:
                    st_v += tgt.hp_ratio * (1.5 if tgt.sleeping else 1.0)
                if "burn" in mv.effects and tgt.burn is None and not tgt.sleeping:
                    st_v += tgt.hp_ratio
            nd = tot_d / 100.0
            if nd > bd: bd = nd
            if ko_c > bko: bko = ko_c
            avg_adv = adv_s / max(1, len(tgts))
            if avg_adv > badv: badv = avg_adv
            if st_v > bst: bst = st_v
            if wk < mwake: mwake = wk
        if o == OPT_AGGRESSIVE_KO and bko >= 0.99:
            can_ko_any = True
        opt_feats[o, 0] = bd
        opt_feats[o, 1] = min(1.5, bko)
        opt_feats[o, 2] = badv
        opt_feats[o, 4] = min(1.5, bst)
        opt_feats[o, 6] = mcost
        opt_feats[o, 7] = mwake if acts else 0.0

    acts_st = opt_actions[OPT_CONTROL_STATUS]
    if acts_st:
        bst = 0.0; mcost = 1.0
        for idx in acts_st:
            act = _fast_decode(idx, actor_slot)
            mv = actor.moves[act.move_slot]
            cost = mv.stamina_cost / max_st
            if cost < mcost: mcost = cost
            tgt = opp[act.target_slot]
            val = 0.0
            if "sleep" in mv.effects and not tgt.sleeping and tgt.burn is None:
                val += 1.0 + tgt.hp_ratio * (tgt.speed / 105.0)
            if "poison" in mv.effects and tgt.poison is None:
                val += tgt.hp_ratio * (1.5 if tgt.sleeping else 1.0)
            if val > bst: bst = val
        opt_feats[OPT_CONTROL_STATUS, 4] = min(2.0, bst)
        opt_feats[OPT_CONTROL_STATUS, 6] = mcost

    acts_su = opt_actions[OPT_SUSTAIN_HEAL_SHIELD]
    if acts_su:
        bh = 0.0; mcost = 1.0
        for idx in acts_su:
            act = _fast_decode(idx, actor_slot)
            mv = actor.moves[act.move_slot]
            cost = mv.stamina_cost / max_st
            if cost < mcost: mcost = cost
            ally = own[act.target_slot]
            if mv.is_heal:
                eff = min(ally.max_hp - ally.hp, mv.heal_amount) / 100.0
                val = eff + eff * (1.0 - ally.hp_ratio) * 1.5
            else:
                val = (n_liv_opp / 3.0 + (1.0 - ally.hp_ratio)) if ally.shield is None else -1.0
            if val > bh: bh = val
        opt_feats[OPT_SUSTAIN_HEAL_SHIELD, 3] = bh
        opt_feats[OPT_SUSTAIN_HEAL_SHIELD, 6] = mcost

    can_aoe_hit = 1.0 if opt_actions[OPT_SPREAD_AOE] else 0.0
    min_ally_hp = min((p.hp_ratio for p in own_living), default=0.0)
    own_avg_st = (sum(p.stamina for p in own_living) / (len(own_living) * max_st)) if own_living else 0.0
    tact = [1.0 if can_ko_any else 0.0, can_aoe_hit, min_ally_hp, own_avg_st]
    coord = [
        len(plan.chosen_slots) / 2.0,
        plan.option_counts[OPT_CONSERVE_REST] / 2.0,
        plan.option_counts[OPT_SPREAD_AOE] / 2.0,
        plan.option_counts[OPT_SUSTAIN_HEAL_SHIELD] / 2.0,
    ]
    s_h = np.asarray(list(base_state) + actor_ctx + tact + coord, dtype=np.float32)
    return s_h, opt_feats, can_ko_any


def extract_draft_cands_v2(draft: DraftManager, player_id: int, valid_ids: Sequence[int]) -> List[List[float]]:
    data = draft.data
    own_picks = [data.get_pokemon(pid) for pid in draft.picks[player_id]]
    opp_count = sum(len(team) for oid, team in enumerate(draft.picks) if oid != player_id)
    own_weak_set = set()
    for op in own_picks:
        own_weak_set.update(data.weaknesses_of(op.type))

    ctx = [
        draft.pick_index / max(1, len(draft.snake_order) - 1),
        len(own_picks) / max(1, draft.team_size),
        opp_count / 12.0,
        1.0 if any(any(m.is_heal for m in p.moves) for p in own_picks) else 0.0,
        1.0 if any(any(m.is_shield for m in p.moves) for p in own_picks) else 0.0,
        1.0 if any(any(m.is_aoe for m in p.moves) for p in own_picks) else 0.0,
        1.0 if any(any("sleep" in m.effects for m in p.moves) for p in own_picks) else 0.0,
        1.0 if any(any("poison" in m.effects for m in p.moves) for p in own_picks) else 0.0,
        1.0 if any(any("burn" in m.effects for m in p.moves) for p in own_picks) else 0.0,
    ]
    cands: List[List[float]] = []
    for pid in valid_ids:
        base = extract_draft_features(draft, player_id, pid)
        p = data.get_pokemon(pid)
        has_poison = 1.0 if any("poison" in m.effects for m in p.moves) else 0.0
        has_burn = 1.0 if any("burn" in m.effects for m in p.moves) else 0.0
        has_ls = 1.0 if any(float(m.effects.get("lifesteal_ratio", 0.0)) > 0 for m in p.moves) else 0.0
        has_rc = 1.0 if any(float(m.effects.get("recoil_ratio", 0.0)) > 0 for m in p.moves) else 0.0
        shared_wk = sum(1 for w in data.weaknesses_of(p.type) if w in own_weak_set) / 3.0
        cands.append(ctx + base + [has_poison, has_burn, has_ls, has_rc, shared_wk])
    return cands


# ---------------------------------------------------------------------------
# Reward Computation (EXACT battle.py event schema)
# ---------------------------------------------------------------------------

def _snapshot_team_metrics(battle: Battle) -> Dict[str, Any]:
    teams = battle.teams
    max_st = max(1, battle.cfg.stamina.max)
    res: Dict[str, Any] = {}
    for s in (0, 1):
        liv = [p for p in teams[s] if p.alive]
        res[f"hp_{s}"] = [p.hp for p in teams[s]]
        res[f"alive_{s}"] = [p.alive for p in teams[s]]
        res[f"st_{s}"] = [p.stamina for p in teams[s]]
        res[f"mean_st_{s}"] = (sum(p.stamina for p in liv) / (len(liv) * max_st)) if liv else 0.0
        res[f"sleep_{s}"] = [p.sleeping for p in teams[s]]
        res[f"poison_{s}"] = [p.poison is not None for p in teams[s]]
        res[f"burn_{s}"] = [p.burn is not None for p in teams[s]]
        res[f"shield_{s}"] = [p.shield is not None for p in teams[s]]
        sv = 0.0
        for p in liv:
            if p.sleeping:
                sv += REWARD_CONFIG["r_sleep"] * p.hp_ratio * (p.speed / 105.0)
            if p.burn is not None:
                sv += REWARD_CONFIG["r_burn"] * p.hp_ratio
            if p.poison is not None:
                sv += REWARD_CONFIG["r_poison"] * p.hp_ratio
        res[f"stat_val_{s}"] = sv
    return res


def compute_hierarchical_round_rewards(
    battle: Battle,
    pre: Dict[str, Any],
    post: Dict[str, Any],
    res: RoundResult,
    queued0: Sequence[Action],
    slot_options: Dict[int, int],
    slot_can_ko: Dict[int, bool],
) -> Tuple[float, float, Dict[int, float]]:
    rc = REWARD_CONFIG
    own_max = max(1, battle.team_max_hp(0))
    opp_max = max(1, battle.team_max_hp(1))
    max_st = max(1, battle.cfg.stamina.max)
    sh_mult = battle.cfg.battle.shield_multiplier
    own_team = battle.teams[0]
    opp_team = battle.teams[1]

    r_hp = rc["w_hp"] * (res.hp_removed_by_side[1] / opp_max - res.hp_removed_by_side[0] / own_max)
    ko_own = sum(1 for i in range(battle.team_size) if pre["alive_0"][i] and not post["alive_0"][i])
    ko_opp = sum(1 for i in range(battle.team_size) if pre["alive_1"][i] and not post["alive_1"][i])

    healed = [0.0, 0.0]
    healed_by_actor: Dict[str, float] = {}
    shield_prev = [0.0, 0.0]
    shield_hit = [set(), set()]
    recoil_self_ko = 0
    recoil_low_hp_pen = 0.0
    r_stat_events = 0.0
    r_eff = 0.0
    slot_event_bonus: Dict[int, float] = {slot: 0.0 for slot in slot_options}

    name_to_slot0 = {p.name: i for i, p in enumerate(own_team)}
    name_to_slot1 = {p.name: i for i, p in enumerate(opp_team)}

    opp_focus: List[int] = [0] * battle.team_size
    for a in queued0:
        if a.is_rest or not pre["alive_0"][a.actor_slot] or pre["sleep_0"][a.actor_slot]:
            continue
        mv = own_team[a.actor_slot].moves[a.move_slot]
        if mv.is_attack:
            if mv.is_aoe:
                for ti in range(battle.team_size):
                    if pre["alive_1"][ti]:
                        opp_focus[ti] += 1
            elif a.target_slot is not None and pre["alive_1"][a.target_slot]:
                opp_focus[a.target_slot] += 1

    for ti, cnt in enumerate(opp_focus):
        if cnt >= 2 and post["alive_1"][ti]:
            r_eff += rc["p_focus_scale"] * (1.0 - battle.cfg.battle.focus_multiplier(cnt))

    for ev in res.events:
        k = ev.kind; s = ev.side; d = ev.data
        if k == "move":
            if "heal" in d and s in (0, 1):
                amt = float(d["heal"])
                healed[s] += amt
                if s == 0:
                    an = d.get("actor", "")
                    healed_by_actor[an] = healed_by_actor.get(an, 0.0) + amt
            elif "recoil" in d and s == 0:
                dmg = float(d["recoil"])
                idx_p = name_to_slot0.get(d.get("actor", ""))
                if idx_p is not None:
                    pp = own_team[idx_p]
                    if not pp.alive:
                        recoil_self_ko += 1
                    elif pp.hp_ratio < 0.25:
                        recoil_low_hp_pen += rc["p_recoil_low_hp"] * (dmg / max(1, pre["hp_0"][idx_p]))
            elif "damage" in d and s in (0, 1):
                dmg = float(d["damage"])
                if "shielded" in ev.message and sh_mult > 0:
                    def_side = 1 - s
                    shield_prev[def_side] += dmg * (1.0 / sh_mult - 1.0)
                    t_name = d.get("target", "")
                    t_idx = name_to_slot0.get(t_name) if def_side == 0 else name_to_slot1.get(t_name)
                    if t_idx is not None:
                        shield_hit[def_side].add(t_idx)
                if s == 0:
                    tmod = float(d.get("type_mod", 1.0))
                    a_slot = name_to_slot0.get(d.get("actor", ""))
                    if tmod > 1.01:
                        r_eff += rc["r_se_hit"]
                        if a_slot in slot_event_bonus:
                            slot_event_bonus[a_slot] += 0.06
                    elif tmod < 0.99:
                        r_eff += rc["p_nve_hit"]
                        if a_slot in slot_event_bonus:
                            slot_event_bonus[a_slot] -= 0.04
        elif k == "wake" and s == 1 and "from the attack" in ev.message:
            idx_p = name_to_slot1.get(d.get("pokemon", ""))
            if idx_p is not None and post["alive_1"][idx_p]:
                r_stat_events += rc["p_wake_early"]
        elif k == "fizzle" and s == 0:
            r_eff += rc["p_fizzle"]

    for ti in range(battle.team_size):
        if post["alive_1"][ti]:
            hr = opp_team[ti].hp_ratio
            if not pre["sleep_1"][ti] and post["sleep_1"][ti]:
                r_stat_events += rc["r_sleep"] * hr * (opp_team[ti].speed / 105.0)
            if not pre["burn_1"][ti] and post["burn_1"][ti]:
                r_stat_events += rc["r_burn"] * hr
            if not pre["poison_1"][ti] and post["poison_1"][ti]:
                r_stat_events += rc["r_poison"] * hr
                if pre["sleep_1"][ti] or post["sleep_1"][ti]:
                    r_stat_events += rc["r_poison_on_sleep"]
        if post["alive_0"][ti]:
            hr = own_team[ti].hp_ratio
            if not pre["sleep_0"][ti] and post["sleep_0"][ti]:
                r_stat_events -= rc["r_sleep"] * hr * (own_team[ti].speed / 105.0)
            if not pre["burn_0"][ti] and post["burn_0"][ti]:
                r_stat_events -= rc["r_burn"] * hr
            if not pre["poison_0"][ti] and post["poison_0"][ti]:
                r_stat_events -= rc["r_poison"] * hr

    r_ko = rc["w_ko"] * (ko_opp - ko_own) + rc["w_self_ko"] * recoil_self_ko
    r_heal = rc["w_heal"] * (healed[0] / own_max - healed[1] / opp_max)
    unhit_own_shields = sum(
        1 for i in range(battle.team_size) if pre["shield_0"][i] and post["alive_0"][i] and i not in shield_hit[0]
    )
    r_shd = (
        rc["w_shield_mit"] * (shield_prev[0] / own_max - shield_prev[1] / opp_max)
        + rc["p_shield_waste"] * unhit_own_shields
    )

    r_stam_diff = rc["w_stam_diff"] * (
        (post["mean_st_0"] - post["mean_st_1"]) - (pre["mean_st_0"] - pre["mean_st_1"])
    )
    r_stam_ind = 0.0
    for a in queued0:
        slot = a.actor_slot
        if not pre["alive_0"][slot]:
            continue
        pre_rho = pre["st_0"][slot] / max_st
        if a.is_rest and not pre["sleep_0"][slot]:
            if slot_can_ko.get(slot, False):
                r_stam_ind += rc["p_missed_ko_rest"]
                if slot in slot_event_bonus:
                    slot_event_bonus[slot] += rc["p_missed_ko_rest"]
            if pre_rho <= rc["rest_smart_thresh"]:
                r_stam_ind += rc["r_smart_rest"] * (1.0 - pre_rho)
            elif pre_rho >= rc["rest_waste_thresh"]:
                pen = rc["p_waste_rest"] * (0.5 + pre_rho)
                r_stam_ind += pen
                if slot in slot_event_bonus:
                    slot_event_bonus[slot] += pen
        elif not a.is_rest and post["alive_0"][slot] and post["st_0"][slot] < rc["low_stam_thresh"]:
            r_stam_ind += rc["p_low_stam"]

    r_stam = r_stam_diff + r_stam_ind

    slot_align_bonus: Dict[int, float] = {}
    for slot, opt in slot_options.items():
        if slot >= len(queued0):
            slot_align_bonus[slot] = 0.0
            continue
        a = queued0[slot]
        pre_rho = pre["st_0"][slot] / max_st
        ab = slot_event_bonus.get(slot, 0.0)
        if opt == OPT_AGGRESSIVE_KO and not a.is_rest:
            mv = own_team[slot].moves[a.move_slot]
            if ko_opp > 0 and mv.is_attack and not mv.is_aoe:
                ab += 0.20
            elif mv.is_attack and not mv.is_aoe and battle.data.type_modifier(mv.type, opp_team[a.target_slot].type) > 1.0:
                ab += 0.10
        elif opt == OPT_CONTROL_STATUS and not a.is_rest:
            if r_stat_events > 0:
                ab += 0.25
        elif opt == OPT_SUSTAIN_HEAL_SHIELD and not a.is_rest:
            mv = own_team[slot].moves[a.move_slot]
            if mv.is_heal:
                ally = own_team[a.target_slot]
                actor_h = healed_by_actor.get(own_team[slot].name, 0.0)
                if actor_h >= 0.15 * ally.max_hp:
                    ab += 0.28
                elif actor_h <= 0.0:
                    ab -= 0.12
            elif mv.is_shield and shield_prev[0] > 0:
                ab += 0.25
        elif opt == OPT_CONSERVE_REST and a.is_rest:
            if pre_rho <= 0.45 and not slot_can_ko.get(slot, False):
                ab += 0.16
            elif pre_rho >= 0.55:
                ab -= 0.18
        elif opt == OPT_SPREAD_AOE and not a.is_rest:
            mv = own_team[slot].moves[a.move_slot]
            if mv.is_aoe and sum(1 for x in pre["alive_1"] if x) >= 2:
                ab += 0.18
        slot_align_bonus[slot] = _clip(ab, rc["align_clip"][0], rc["align_clip"][1])

    r_term = 0.0
    if res.done:
        if res.is_draw:
            r_term = rc["r_draw"]
        elif res.winner == 0:
            r_term = rc["r_win"] + rc["w_hp_tiebreak"] * (battle.team_hp_pct_sum(0) / 3.0)
        else:
            r_term = rc["r_loss"] - rc["w_hp_tiebreak"] * (battle.team_hp_pct_sum(1) / 3.0)

    r_ext = _clip(
        r_hp + r_ko + r_heal + r_shd + r_stam + r_stat_events + r_eff + recoil_low_hp_pen + r_term,
        -5.0,
        5.0,
    )
    r_stat_adv = (post["stat_val_1"] - post["stat_val_0"]) - (pre["stat_val_1"] - pre["stat_val_0"])
    r_manager = _clip(
        r_hp + r_ko + r_heal + r_shd + r_stam_ind + r_stam_diff + rc["manager_status_weight"] * r_stat_adv + r_term,
        rc["manager_clip"][0],
        rc["manager_clip"][1],
    )
    worker_rewards = {
        slot: _clip(rc["worker_ext_scale"] * r_ext + ab, rc["worker_clip"][0], rc["worker_clip"][1])
        for slot, ab in slot_align_bonus.items()
    }
    return r_ext, r_manager, worker_rewards


def compute_draft_pick_shaping(draft: DraftManager, player_id: int, pokemon_id: int) -> float:
    rc = REWARD_CONFIG
    data = draft.data
    p = data.get_pokemon(pokemon_id)
    own_picks = [data.get_pokemon(pid) for pid in draft.picks[player_id]]
    opp_picks = [data.get_pokemon(pid) for oid, team in enumerate(draft.picks) if oid != player_id for pid in team]
    atk_types = {m.type for m in p.moves if m.is_attack}
    bonus = 0.0
    for mate in own_picks:
        if mate.type == p.type:
            bonus += rc["draft_dup_type"]
        for w in data.weaknesses_of(mate.type):
            if any(data.type_modifier(mt, w) > 1.0 for mt in atk_types):
                bonus += rc["draft_cover_weak"]
                break
    for op in opp_picks:
        if any(data.type_modifier(mt, op.type) > 1.0 for mt in atk_types):
            bonus += rc["draft_counter_opp"]
            break
    own_slp = any(any("sleep" in m.effects for m in om.moves) for om in own_picks)
    own_psn = any(any("poison" in m.effects for m in om.moves) for om in own_picks)
    p_slp = any("sleep" in m.effects for m in p.moves)
    p_psn = any("poison" in m.effects for m in p.moves)
    if (p_slp and own_psn) or (p_psn and own_slp):
        bonus += rc["draft_sleep_psn_combo"]
    if any(m.is_aoe for m in p.moves) and not any(any(m.is_aoe for m in om.moves) for om in own_picks):
        bonus += rc["draft_role_div"]
    if any(m.is_heal for m in p.moves) and not any(any(m.is_heal for m in om.moves) for om in own_picks):
        bonus += rc["draft_role_div"]
    if any(m.is_shield for m in p.moves) and not any(any(m.is_shield for m in om.moves) for om in own_picks):
        bonus += rc["draft_role_div"]
    if p_slp and not own_slp:
        bonus += rc["draft_role_div"]
    return _clip(bonus, -0.35, 0.35)


# ---------------------------------------------------------------------------
# Fast Pure-NumPy Self-Play Wrapper
# ---------------------------------------------------------------------------

class _SnapshotOpponent:
    def __init__(self, np_weights: Dict[str, Any], name: str = "SelfPlay") -> None:
        self.name = name
        self._plan = RoundPlan()
        self._dummy = HierarchicalPPOModel.__new__(HierarchicalPPOModel)
        self._dummy._np = np_weights

    def select_draft_pick(self, draft: DraftManager, player_id: int, mask: Sequence[bool], rng: random.Random) -> int:
        valid = [i for i in legal_indices(mask) if i < draft.data.pool_size]
        if len(valid) <= 1:
            return valid[0]
        cands = np.asarray(extract_draft_cands_v2(draft, player_id, valid), dtype=np.float32)
        logits, _ = self._dummy.np_draft(cands, need_val=False)
        return valid[int(np.argmax(logits))]

    def select_slot_action(
        self, battle: Battle, side: int, actor_slot: int, mask: Sequence[bool], rng: random.Random
    ) -> Action:
        self._plan.ensure_fresh(battle, side, actor_slot)
        valid_all = legal_indices(mask)
        if len(valid_all) <= 1:
            idx = valid_all[0]
            self._plan.record(battle, side, actor_slot, OPT_CONSERVE_REST, idx)
            return _fast_decode(idx, actor_slot)

        opt_mask, opt_actions = build_option_masks(battle, side, actor_slot, mask)
        base_s = extract_state_features(battle, side)
        s_h, opt_feats, _ = extract_manager_state_and_opt_feats(
            battle, side, actor_slot, base_s, opt_actions, self._plan
        )
        m_logits, _ = self._dummy.np_manager(s_h, opt_feats, np.asarray(opt_mask, dtype=bool), need_val=False)
        opt_id = int(np.argmax(m_logits))

        a_valid = opt_actions[opt_id]
        if len(a_valid) == 1:
            idx = a_valid[0]
        else:
            af = np.asarray(
                [extract_worker_action_features(battle, side, actor_slot, i, self._plan) for i in a_valid],
                dtype=np.float32,
            )
            w_logits, _ = self._dummy.np_worker(np.asarray(base_s, dtype=np.float32), opt_id, af, need_val=False)
            idx = a_valid[int(np.argmax(w_logits))]

        self._plan.record(battle, side, actor_slot, opt_id, idx)
        return _fast_decode(idx, actor_slot)


# ---------------------------------------------------------------------------
# GAE Helper & Trainer (v3)
# ---------------------------------------------------------------------------

def _compute_gae(rewards: List[float], values: List[float], dones: List[bool], gamma: float, lam: float) -> Tuple[np.ndarray, np.ndarray]:
    n = len(rewards)
    adv = np.zeros(n, dtype=np.float32)
    last_gae = 0.0
    for t in reversed(range(n)):
        next_val = 0.0 if dones[t] or t == n - 1 else values[t + 1]
        non_term = 0.0 if dones[t] else 1.0
        delta = rewards[t] + gamma * next_val * non_term - values[t]
        last_gae = delta + gamma * lam * non_term * last_gae
        adv[t] = last_gae
    return adv, adv + np.asarray(values, dtype=np.float32)


class BitConjurerTrainer:
    def __init__(
        self,
        data: GameData,
        seed: int = 42,
        budget_sec: float = 120.0,
        opponents_map: Optional[Dict[str, Any]] = None,
    ) -> None:
        torch.set_num_threads(1)
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            pass

        self.data = data
        self.seed = seed
        self.budget_sec = budget_sec
        self.rng = random.Random(seed)
        self.np_rng = np.random.default_rng(seed)
        torch.manual_seed(seed)

        self.model = HierarchicalPPOModel()
        self.opponents_map = opponents_map or {}

        # 6 decoupled optimizers with strong skip learning rates!
        self.opt_ma = torch.optim.AdamW(
            [
                {"params": [self.model.manager_actor.w_skip.weight], "lr": 8e-3, "weight_decay": 0.0},
                {"params": list(self.model.manager_actor.opt_emb.parameters()) + list(self.model.manager_actor.state_enc.parameters()) + list(self.model.manager_actor.mlp.parameters()), "lr": 3e-3, "weight_decay": 1e-5},
            ],
            eps=1e-5,
        )
        self.opt_mc = torch.optim.AdamW(self.model.manager_critic.parameters(), lr=3e-3, eps=1e-5, weight_decay=0.0)

        self.opt_wa = torch.optim.AdamW(
            [
                {"params": [self.model.worker_actor.w_skip.weight, self.model.worker_actor.opt_bias.weight], "lr": 6e-3, "weight_decay": 0.0},
                {"params": list(self.model.worker_actor.opt_emb.parameters()) + list(self.model.worker_actor.state_enc.parameters()) + list(self.model.worker_actor.mlp.parameters()), "lr": 2.5e-3, "weight_decay": 1e-5},
            ],
            eps=1e-5,
        )
        self.opt_wc = torch.optim.AdamW(self.model.worker_critic.parameters(), lr=3e-3, eps=1e-5, weight_decay=0.0)

        self.opt_da = torch.optim.AdamW(
            [
                {"params": [self.model.draft_actor.w_skip.weight], "lr": 1e-2, "weight_decay": 0.0},
                {"params": list(self.model.draft_actor.mlp.parameters()), "lr": 3e-3, "weight_decay": 1e-5},
            ],
            eps=1e-5,
        )
        self.opt_dc = torch.optim.AdamW(self.model.draft_critic.parameters(), lr=3e-3, eps=1e-5, weight_decay=0.0)

        self._all_opts = (
            ("ma", self.opt_ma), ("mc", self.opt_mc),
            ("wa", self.opt_wa), ("wc", self.opt_wc),
            ("da", self.opt_da), ("dc", self.opt_dc),
        )
        self._base_lrs = {k: [g["lr"] for g in opt.param_groups] for k, opt in self._all_opts}

        self.clip_eps = 0.2
        self.gamma_h = 0.995
        self.gamma_l = 0.96
        self.gamma_d = 0.95
        self.gae_lambda = 0.97
        self.actor_grad_clip = 0.5
        self.critic_grad_clip = 1.0
        self.target_kl = 0.04
        self.draft_target_kl = 0.055
        self.minibatch_size = 128
        self.ppo_epochs = 4
        self.draft_epochs = 6

        self._mgr_buf: List[Dict[str, Any]] = []
        self._wrk_buf: List[Dict[str, Any]] = []
        self._drf_buf: List[Dict[str, Any]] = []

        self.self_play_pool: List[_SnapshotOpponent] = []
        self._last_snapshot_t = 0.0

        self.total_battles = 0
        self.total_tournaments = 0
        self.total_updates = 0
        self.recent_rewards: List[float] = []
        self.recent_wins: List[float] = []
        self.recent_tourn_pts: List[float] = []
        self.recent_tourn_wins: List[float] = []
        self.last_diag: Dict[str, float] = {}

    def _lr_scale(self, progress: float) -> float:
        p = max(0.0, min(1.0, progress))
        if p < 0.05:
            return 0.3 + 0.7 * (p / 0.05)
        return 0.25 + 0.75 * 0.5 * (1.0 + math.cos(math.pi * (p - 0.05) / 0.95))

    def _set_schedule(self, progress: float) -> float:
        scale = self._lr_scale(progress)
        for k, opt in self._all_opts:
            for g, base in zip(opt.param_groups, self._base_lrs[k]):
                g["lr"] = base * scale
        return scale

    def _ent_coefs(self, progress: float) -> Tuple[float, float, float]:
        p = max(0.0, min(1.0, progress))
        return (
            0.030 + (0.005 - 0.030) * p,
            0.012 + (0.001 - 0.012) * p,
            0.025 + (0.003 - 0.025) * p,
        )

    def _sample_opponent(self, phase: str) -> Any:
        # Balanced arena curriculum so we beat ALL 5 rivals (never overfit to just RL-Large!)
        probs_table = {
            "1a": [("random", 0.15), ("heuristic", 0.35), ("low", 0.15), ("medium", 0.20), ("large", 0.15)],
            "1b": [("random", 0.05), ("heuristic", 0.25), ("low", 0.05), ("medium", 0.20), ("large", 0.30), ("self", 0.15)],
            "2": [("random", 0.10), ("heuristic", 0.25), ("low", 0.10), ("medium", 0.15), ("large", 0.25), ("self", 0.15)],
            "3": [("random", 0.05), ("heuristic", 0.25), ("low", 0.05), ("medium", 0.20), ("large", 0.30), ("self", 0.15)],
        }
        dist = probs_table[phase]
        r = self.rng.random()
        acc = 0.0
        choice = "large"
        for k, p in dist:
            acc += p
            if r <= acc:
                choice = k
                break
        if choice == "self" and self.self_play_pool:
            return self.rng.choice(self.self_play_pool)
        if choice in self.opponents_map:
            return self.opponents_map[choice]
        return self.opponents_map.get("heuristic", self.opponents_map["random"])

    def _maybe_snapshot(self, elapsed: float) -> None:
        if elapsed >= 22.0 and (elapsed - self._last_snapshot_t) >= 18.0:
            self.model.sync_numpy()
            snap_copy = {k: (v[0].copy(), None if v[1] is None else v[1].copy()) if isinstance(v, tuple) else v.copy() for k, v in self.model._np.items()}
            self.self_play_pool.append(_SnapshotOpponent(snap_copy, f"SelfPlay@{int(elapsed)}s"))
            if len(self.self_play_pool) > 8:
                self.self_play_pool.pop(1)
            self._last_snapshot_t = elapsed

    def _run_battle_episode(
        self,
        team0_ids: Sequence[int],
        team1_ids: Sequence[int],
        opponent: Any,
        opt_floor: float = 0.0,
    ) -> Tuple[Battle, float]:
        battle = Battle.from_ids(self.data, team0_ids, team1_ids, rng=self.rng)
        plan = RoundPlan(battle.team_size)

        mgr_by_slot: List[List[Dict[str, Any]]] = [[] for _ in range(battle.team_size)]
        wrk_by_slot: List[List[Dict[str, Any]]] = [[] for _ in range(battle.team_size)]
        ep_r_ext = 0.0

        while not battle.done:
            pre = _snapshot_team_metrics(battle)
            base_s = extract_state_features(battle, 0)
            base_s_np = np.asarray(base_s, dtype=np.float32)

            queued0: List[Action] = []
            slot_options: Dict[int, int] = {}
            slot_can_ko: Dict[int, bool] = {}
            round_mgr: List[Tuple[int, Dict[str, Any]]] = []
            round_wrk: List[Tuple[int, Dict[str, Any]]] = []

            for slot in range(battle.team_size):
                plan.ensure_fresh(battle, 0, slot)
                mask0 = battle.slot_action_mask(0, slot)
                valid_all = legal_indices(mask0)
                if len(valid_all) <= 1:
                    idx = valid_all[0]
                    queued0.append(_fast_decode(idx, slot))
                    plan.record(battle, 0, slot, OPT_CONSERVE_REST, idx)
                    continue

                opt_mask, opt_actions = build_option_masks(battle, 0, slot, mask0)
                s_h, opt_feats, can_ko = extract_manager_state_and_opt_feats(
                    battle, 0, slot, base_s, opt_actions, plan
                )
                o_m_np = np.asarray(opt_mask, dtype=bool)
                slot_can_ko[slot] = can_ko

                m_logits, m_val = self.model.np_manager(s_h, opt_feats, o_m_np, need_val=True)
                m_logp = _np_log_softmax(m_logits)
                m_probs = np.exp(m_logp)
                if opt_floor > 0.0 and o_m_np.sum() > 1:
                    n_legal = float(o_m_np.sum())
                    m_sample_probs = np.where(o_m_np, (1.0 - opt_floor) * m_probs + opt_floor / n_legal, 0.0)
                    m_sample_probs /= m_sample_probs.sum()
                else:
                    m_sample_probs = m_probs / m_probs.sum()
                opt_id = int(self.np_rng.choice(NUM_OPTIONS, p=m_sample_probs))
                sample_logp = float(m_logp[opt_id])

                if o_m_np.sum() > 1:
                    round_mgr.append((slot, {
                        "s_h": s_h,
                        "opt_feats": opt_feats,
                        "opt_mask": o_m_np,
                        "opt": opt_id,
                        "logp": sample_logp,
                        "val": m_val,
                    }))

                a_valid = opt_actions[opt_id]
                if len(a_valid) == 1:
                    idx = a_valid[0]
                else:
                    af_np = np.asarray(
                        [extract_worker_action_features(battle, 0, slot, i, plan) for i in a_valid],
                        dtype=np.float32,
                    )
                    w_logits, w_val = self.model.np_worker(base_s_np, opt_id, af_np, need_val=True)
                    w_logp = _np_log_softmax(w_logits)
                    w_probs = np.exp(w_logp)
                    w_probs /= w_probs.sum()
                    k = int(self.np_rng.choice(len(a_valid), p=w_probs))
                    idx = a_valid[k]
                    round_wrk.append((slot, {
                        "s_l": base_s_np,
                        "opt": opt_id,
                        "act_feats": af_np,
                        "act_k": k,
                        "logp": float(w_logp[k]),
                        "val": w_val,
                    }))

                queued0.append(_fast_decode(idx, slot))
                slot_options[slot] = opt_id
                plan.record(battle, 0, slot, opt_id, idx)

            queued1 = collect_team_actions(battle, 1, opponent, self.rng)
            res = battle.step_round(queued0, queued1)
            post = _snapshot_team_metrics(battle)

            r_ext, r_mgr, wrk_rewards = compute_hierarchical_round_rewards(
                battle, pre, post, res, queued0, slot_options, slot_can_ko
            )
            ep_r_ext += r_ext

            for slot, rec in round_mgr:
                rec["reward"] = r_mgr
                rec["done"] = res.done
                mgr_by_slot[slot].append(rec)
            for slot, rec in round_wrk:
                rec["reward"] = wrk_rewards.get(slot, r_ext)
                rec["done"] = res.done
                wrk_by_slot[slot].append(rec)

        for slot in range(battle.team_size):
            traj_m = mgr_by_slot[slot]
            if traj_m:
                dones_m = [x["done"] for x in traj_m]
                dones_m[-1] = True
                adv_m, ret_m = _compute_gae([x["reward"] for x in traj_m], [x["val"] for x in traj_m], dones_m, self.gamma_h, self.gae_lambda)
                for i, rec in enumerate(traj_m):
                    rec["adv"] = float(adv_m[i]); rec["ret"] = float(ret_m[i])
                    self._mgr_buf.append(rec)
            traj_w = wrk_by_slot[slot]
            if traj_w:
                dones_w = [x["done"] for x in traj_w]
                dones_w[-1] = True
                adv_w, ret_w = _compute_gae([x["reward"] for x in traj_w], [x["val"] for x in traj_w], dones_w, self.gamma_l, self.gae_lambda)
                for i, rec in enumerate(traj_w):
                    rec["adv"] = float(adv_w[i]); rec["ret"] = float(ret_w[i])
                    self._wrk_buf.append(rec)

        self.total_battles += 1
        self.recent_rewards.append(ep_r_ext)
        if len(self.recent_rewards) > 50:
            self.recent_rewards.pop(0)
        self.recent_wins.append(1.0 if (not battle.is_draw and battle.winner == 0) else 0.0)
        if len(self.recent_wins) > 50:
            self.recent_wins.pop(0)
        return battle, ep_r_ext

    def _run_tournament_episode(self, phase: str) -> None:
        num_players = self.data.config.draft.num_players
        agent_seat = self.rng.randrange(num_players)
        opponents: List[Any] = [None if p == agent_seat else self._sample_opponent(phase) for p in range(num_players)]

        # Sample realistic diverse lobbies (like evaluate_tournament.py!) instead of forcing both rivals every time
        if self.rng.random() < 0.70:
            other_seats = [i for i in range(num_players) if i != agent_seat]
            self.rng.shuffle(other_seats)
            lg = self.opponents_map.get("large")
            he = self.opponents_map.get("heuristic")
            if lg is not None and not any(op is lg for op in opponents):
                opponents[other_seats[0]] = lg
            if he is not None and self.rng.random() < 0.75 and not any(op is he for op in opponents):
                opponents[other_seats[1]] = he

        draft = DraftManager(self.data)
        draft_records: List[Dict[str, Any]] = []

        while not draft.done:
            pid = draft.current_player
            mask = draft.action_mask()
            if pid == agent_seat:
                valid = [i for i in legal_indices(mask) if i < self.data.pool_size]
                if len(valid) == 1:
                    pick = valid[0]
                else:
                    cands_np = np.asarray(extract_draft_cands_v2(draft, pid, valid), dtype=np.float32)
                    logits, val = self.model.np_draft(cands_np, need_val=True)
                    logp = _np_log_softmax(logits)
                    probs = np.exp(logp)
                    probs /= probs.sum()
                    k = int(self.np_rng.choice(len(valid), p=probs))
                    pick = valid[k]
                    shaping = compute_draft_pick_shaping(draft, pid, pick)
                    draft_records.append({
                        "cands": cands_np,
                        "act_k": k,
                        "logp": float(logp[k]),
                        "val": val,
                        "reward": shaping,
                    })
                draft.make_pick(pick)
            else:
                draft.make_pick(opponents[pid].select_draft_pick(draft, pid, mask, self.rng))

        teams = draft.get_all_teams()
        tournament = Tournament(self.data, [f"P{i + 1}" for i in range(num_players)], teams, rng=self.rng)
        rc = REWARD_CONFIG
        match_contrib = 0.0

        for pa, pb in tournament.schedule:
            if pa == agent_seat or pb == agent_seat:
                opp_id = pb if pa == agent_seat else pa
                battle, _ = self._run_battle_episode(teams[agent_seat], teams[opp_id], opponents[opp_id], opt_floor=0.0)
                hp_tb = rc["tourn_hp_tiebreak"] * (battle.team_hp_pct_sum(0) / 3.0)
                if battle.is_draw:
                    match_contrib += rc["tourn_match_draw"] + hp_tb
                elif battle.winner == 0:
                    match_contrib += rc["tourn_match_win"] + hp_tb
                else:
                    match_contrib += rc["tourn_match_loss"] + hp_tb
                if pa == agent_seat:
                    tournament.record_match(pa, pb, battle.winner, battle.is_draw, battle.round_number, battle.team_hp_pct_sum(0), battle.team_hp_pct_sum(1))
                else:
                    rev_w = None if battle.winner is None else (1 - battle.winner)
                    tournament.record_match(pa, pb, rev_w, battle.is_draw, battle.round_number, battle.team_hp_pct_sum(1), battle.team_hp_pct_sum(0))
            else:
                b = Battle.from_ids(self.data, teams[pa], teams[pb], rng=self.rng)
                while not b.done:
                    b.step_round(
                        collect_team_actions(b, 0, opponents[pa], self.rng),
                        collect_team_actions(b, 1, opponents[pb], self.rng),
                    )
                tournament.record_match(pa, pb, b.winner, b.is_draw, b.round_number, b.team_hp_pct_sum(0), b.team_hp_pct_sum(1))

        standings = tournament.standings()
        my_s = next(s for s in standings if s.player_id == agent_seat)
        term_r = _clip(match_contrib + rc["tourn_rank_bonus"].get(my_s.rank, 0.0), rc["draft_clip"][0], rc["draft_clip"][1])

        if draft_records:
            n_p = len(draft_records)
            for i, rec in enumerate(draft_records):
                disc = self.gamma_d ** (n_p - 1 - i)
                ret = rec["reward"] + disc * term_r
                rec["ret"] = float(ret)
                rec["adv"] = float(ret - rec["val"])
                self._drf_buf.append(rec)

        self.total_tournaments += 1
        self.recent_tourn_pts.append(my_s.points)
        if len(self.recent_tourn_pts) > 20:
            self.recent_tourn_pts.pop(0)
        self.recent_tourn_wins.append(1.0 if my_s.rank == 1 else 0.0)
        if len(self.recent_tourn_wins) > 20:
            self.recent_tourn_wins.pop(0)

    def _update_manager(self, c_ent: float) -> Tuple[float, float]:
        buf = self._mgr_buf
        n = len(buf)
        if n < 8:
            self._mgr_buf = []
            return 0.0, 0.0

        s_h = torch.from_numpy(np.stack([x["s_h"] for x in buf]))
        o_f = torch.from_numpy(np.stack([x["opt_feats"] for x in buf]))
        o_m = torch.from_numpy(np.stack([x["opt_mask"] for x in buf]))
        acts = torch.tensor([x["opt"] for x in buf], dtype=torch.long)
        old_logp = torch.tensor([x["logp"] for x in buf], dtype=torch.float32)
        advs = torch.tensor([x["adv"] for x in buf], dtype=torch.float32)
        rets = torch.tensor([x["ret"] for x in buf], dtype=torch.float32)

        kls: List[float] = []
        ents: List[float] = []
        for _ in range(self.ppo_epochs):
            perm = torch.randperm(n)
            ep_kls: List[float] = []
            for start in range(0, n, self.minibatch_size):
                mb = perm[start : start + self.minibatch_size]
                if mb.numel() < 8:
                    continue
                vals = self.model.manager_critic(s_h[mb])
                v_loss = 0.5 * F.mse_loss(vals, rets[mb])
                self.opt_mc.zero_grad()
                v_loss.backward()
                nn.utils.clip_grad_norm_(self.model.manager_critic.parameters(), self.critic_grad_clip)
                self.opt_mc.step()

                logits = self.model.manager_actor(s_h[mb], o_f[mb], o_m[mb])
                log_probs = F.log_softmax(logits, dim=-1)
                new_logp = log_probs.gather(1, acts[mb].unsqueeze(1)).squeeze(1)
                probs = log_probs.exp()
                ent = -(probs * log_probs.clamp(min=-30.0) * o_m[mb].float()).sum(dim=-1).mean()

                mb_adv = advs[mb]
                mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std(unbiased=False) + 1e-8)
                log_ratio = (new_logp - old_logp[mb]).clamp(-10.0, 10.0)
                ratio = log_ratio.exp()
                surr1 = ratio * mb_adv
                surr2 = ratio.clamp(1.0 - self.clip_eps, 1.0 + self.clip_eps) * mb_adv
                a_loss = -torch.min(surr1, surr2).mean() - c_ent * ent
                self.opt_ma.zero_grad()
                a_loss.backward()
                nn.utils.clip_grad_norm_(self.model.manager_actor.parameters(), self.actor_grad_clip)
                self.opt_ma.step()

                kl_val = float(((ratio - 1.0) - log_ratio).mean().item())
                ep_kls.append(kl_val)
                kls.append(kl_val)
                ents.append(float(ent.item()))
            if ep_kls and float(np.mean(ep_kls)) > self.target_kl:
                break

        self._mgr_buf = []
        return (float(np.mean(kls)) if kls else 0.0), (float(np.mean(ents)) if ents else 0.0)

    def _update_worker(self, c_ent: float) -> Tuple[float, float]:
        buf = self._wrk_buf
        n = len(buf)
        if n < 8:
            self._wrk_buf = []
            return 0.0, 0.0

        max_v = max(x["act_feats"].shape[0] for x in buf)
        s_l = torch.from_numpy(np.stack([x["s_l"] for x in buf]))
        opts = torch.tensor([x["opt"] for x in buf], dtype=torch.long)
        acts = torch.tensor([x["act_k"] for x in buf], dtype=torch.long)
        old_logp = torch.tensor([x["logp"] for x in buf], dtype=torch.float32)
        advs = torch.tensor([x["adv"] for x in buf], dtype=torch.float32)
        rets = torch.tensor([x["ret"] for x in buf], dtype=torch.float32)

        af_np = np.zeros((n, max_v, WORKER_ACTION_DIM), dtype=np.float32)
        am_np = np.zeros((n, max_v), dtype=bool)
        for i, x in enumerate(buf):
            L = x["act_feats"].shape[0]
            af_np[i, :L, :] = x["act_feats"]
            am_np[i, :L] = True
        act_feats = torch.from_numpy(af_np)
        act_mask = torch.from_numpy(am_np)

        kls: List[float] = []
        ents: List[float] = []
        for _ in range(self.ppo_epochs):
            perm = torch.randperm(n)
            ep_kls: List[float] = []
            for start in range(0, n, self.minibatch_size):
                mb = perm[start : start + self.minibatch_size]
                if mb.numel() < 8:
                    continue
                vals = self.model.worker_critic(s_l[mb], opts[mb])
                v_loss = 0.5 * F.mse_loss(vals, rets[mb])
                self.opt_wc.zero_grad()
                v_loss.backward()
                nn.utils.clip_grad_norm_(self.model.worker_critic.parameters(), self.critic_grad_clip)
                self.opt_wc.step()

                logits = self.model.worker_actor(s_l[mb], opts[mb], act_feats[mb], act_mask[mb])
                log_probs = F.log_softmax(logits, dim=-1)
                new_logp = log_probs.gather(1, acts[mb].unsqueeze(1)).squeeze(1)
                probs = log_probs.exp()
                ent = -(probs * log_probs.clamp(min=-30.0) * act_mask[mb].float()).sum(dim=-1).mean()

                mb_adv = advs[mb]
                mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std(unbiased=False) + 1e-8)
                log_ratio = (new_logp - old_logp[mb]).clamp(-10.0, 10.0)
                ratio = log_ratio.exp()
                surr1 = ratio * mb_adv
                surr2 = ratio.clamp(1.0 - self.clip_eps, 1.0 + self.clip_eps) * mb_adv
                a_loss = -torch.min(surr1, surr2).mean() - c_ent * ent
                self.opt_wa.zero_grad()
                a_loss.backward()
                nn.utils.clip_grad_norm_(self.model.worker_actor.parameters(), self.actor_grad_clip)
                self.opt_wa.step()

                kl_val = float(((ratio - 1.0) - log_ratio).mean().item())
                ep_kls.append(kl_val)
                kls.append(kl_val)
                ents.append(float(ent.item()))
            if ep_kls and float(np.mean(ep_kls)) > self.target_kl:
                break

        self._wrk_buf = []
        return (float(np.mean(kls)) if kls else 0.0), (float(np.mean(ents)) if ents else 0.0)

    def _update_draft(self, c_ent: float) -> Tuple[float, float]:
        buf = self._drf_buf
        n = len(buf)
        if n < 6:
            return 0.0, 0.0

        max_c = max(x["cands"].shape[0] for x in buf)
        cf_np = np.zeros((n, max_c, DRAFT_CAND_DIM), dtype=np.float32)
        cm_np = np.zeros((n, max_c), dtype=bool)
        for i, x in enumerate(buf):
            L = x["cands"].shape[0]
            cf_np[i, :L, :] = x["cands"]
            cm_np[i, :L] = True
        cand_feats = torch.from_numpy(cf_np)
        cand_mask = torch.from_numpy(cm_np)
        acts = torch.tensor([x["act_k"] for x in buf], dtype=torch.long)
        old_logp = torch.tensor([x["logp"] for x in buf], dtype=torch.float32)
        advs = torch.tensor([x["adv"] for x in buf], dtype=torch.float32)
        rets = torch.tensor([x["ret"] for x in buf], dtype=torch.float32)

        kls: List[float] = []
        ents: List[float] = []
        mb_size = min(32, n)
        for _ in range(self.draft_epochs):
            perm = torch.randperm(n)
            ep_kls: List[float] = []
            for start in range(0, n, mb_size):
                mb = perm[start : start + mb_size]
                if mb.numel() < 4:
                    continue
                vals = self.model.draft_critic(cand_feats[mb], cand_mask[mb])
                v_loss = 0.5 * F.mse_loss(vals, rets[mb])
                self.opt_dc.zero_grad()
                v_loss.backward()
                nn.utils.clip_grad_norm_(self.model.draft_critic.parameters(), self.critic_grad_clip)
                self.opt_dc.step()

                logits = self.model.draft_actor(cand_feats[mb], cand_mask[mb])
                log_probs = F.log_softmax(logits, dim=-1)
                new_logp = log_probs.gather(1, acts[mb].unsqueeze(1)).squeeze(1)
                probs = log_probs.exp()
                ent = -(probs * log_probs.clamp(min=-30.0) * cand_mask[mb].float()).sum(dim=-1).mean()

                mb_adv = advs[mb]
                if mb_adv.numel() >= 6:
                    mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std(unbiased=False) + 1e-8)
                log_ratio = (new_logp - old_logp[mb]).clamp(-10.0, 10.0)
                ratio = log_ratio.exp()
                surr1 = ratio * mb_adv
                surr2 = ratio.clamp(1.0 - self.clip_eps, 1.0 + self.clip_eps) * mb_adv
                a_loss = -torch.min(surr1, surr2).mean() - c_ent * ent
                self.opt_da.zero_grad()
                a_loss.backward()
                nn.utils.clip_grad_norm_(self.model.draft_actor.parameters(), self.actor_grad_clip)
                self.opt_da.step()

                kl_val = float(((ratio - 1.0) - log_ratio).mean().item())
                ep_kls.append(kl_val)
                kls.append(kl_val)
                ents.append(float(ent.item()))
            if ep_kls and float(np.mean(ep_kls)) > self.draft_target_kl:
                break

        self._drf_buf = []
        return (float(np.mean(kls)) if kls else 0.0), (float(np.mean(ents)) if ents else 0.0)

    def _flush_updates(self, progress: float, update_draft: bool = True) -> None:
        self._set_schedule(progress)
        c_h, c_l, c_d = self._ent_coefs(progress)
        kl_m, ent_m = self._update_manager(c_h)
        kl_w, ent_w = self._update_worker(c_l)
        kl_d, ent_d = self._update_draft(c_d) if update_draft else (0.0, 0.0)
        self.model.sync_numpy()
        self.total_updates += 1
        self.last_diag = {
            "kl_m": kl_m, "ent_m": ent_m,
            "kl_w": kl_w, "ent_w": ent_w,
            "kl_d": kl_d, "ent_d": ent_d,
            "m_skip": float(self.model.manager_actor.w_skip.weight.abs().max().item()),
            "w_skip": float(self.model.worker_actor.w_skip.weight.abs().max().item()),
            "d_skip": float(self.model.draft_actor.w_skip.weight.abs().max().item()),
        }

    def train(self, save_path: Path) -> Dict[str, Any]:
        pool_ids = [p.id for p in self.data.pokemon]
        t0 = time.monotonic()
        hard_stop = max(10.0, self.budget_sec - 3.0)
        stage1_end = hard_stop * (38.0 / 117.0)
        stage2_end = hard_stop * (100.0 / 117.0)
        next_log_t = 15.0

        print(
            f"[rl_bitconjurer v5] Option-Aware H-PPO | params={self.model.param_count():,} "
            f"| budget={self.budget_sec:.0f}s (stop={hard_stop:.1f}s) | "
            f"S1=0-{stage1_end:.0f}s S2={stage1_end:.0f}-{stage2_end:.0f}s S3={stage2_end:.0f}-{hard_stop:.0f}s"
        )

        # Stage 1: Battles with strong option exploration floor so ALL 5 options (incl. Heal/Shield & Sleep!) learn cleanly!
        ep_since = 0
        while True:
            elapsed = time.monotonic() - t0
            if elapsed >= stage1_end:
                break
            phase = "1a" if elapsed < stage1_end * 0.45 else "1b"
            floor = 0.25 if phase == "1a" else 0.12
            self._maybe_snapshot(elapsed)
            sample = self.rng.sample(pool_ids, 6)
            self._run_battle_episode(sample[:3], sample[3:], self._sample_opponent(phase), opt_floor=floor)
            ep_since += 1
            if ep_since >= 28 or len(self._wrk_buf) >= 1200:
                self._flush_updates(elapsed / hard_stop, update_draft=False)
                ep_since = 0
            if elapsed >= next_log_t:
                self._log_progress(elapsed, f"Stage{phase}")
                next_log_t += 15.0

        self._flush_updates((time.monotonic() - t0) / hard_stop, update_draft=False)
        self._log_progress(time.monotonic() - t0, "Stage1-DONE")

        # Also add small fast draft warmup buffer cap & sliding replay stability
        best_score = -1e9
        best_sd: Optional[Dict[str, Dict[str, Any]]] = None
        best_t = 0.0

        def _snap_best(score: float, elapsed_now: float) -> None:
            nonlocal best_score, best_sd, best_t
            if score >= best_score:
                best_score = score
                best_t = elapsed_now
                best_sd = {
                    "manager_actor": {k: v.clone() for k, v in self.model.manager_actor.state_dict().items()},
                    "manager_critic": {k: v.clone() for k, v in self.model.manager_critic.state_dict().items()},
                    "worker_actor": {k: v.clone() for k, v in self.model.worker_actor.state_dict().items()},
                    "worker_critic": {k: v.clone() for k, v in self.model.worker_critic.state_dict().items()},
                    "draft_actor": {k: v.clone() for k, v in self.model.draft_actor.state_dict().items()},
                    "draft_critic": {k: v.clone() for k, v in self.model.draft_critic.state_dict().items()},
                }

        def _eval_quick() -> float:
            """Fast deterministic 20-tournament checkpoint eval against the exact arena roster."""
            snap_copy = {k: (v[0].copy(), None if v[1] is None else v[1].copy()) if isinstance(v, tuple) else v.copy() for k, v in self.model._np.items()}
            cand_bot = _SnapshotOpponent(snap_copy, "Cand")
            r_eval = random.Random(2026)
            pool = [
                self.opponents_map.get("random"),
                self.opponents_map.get("heuristic"),
                self.opponents_map.get("low"),
                self.opponents_map.get("medium"),
                self.opponents_map.get("large"),
            ]
            pool = [x for x in pool if x is not None]
            if len(pool) < 4:
                return 0.0
            champs = 0
            pts_sum = 0.0
            n_t = 24
            for _ in range(n_t):
                rivals = r_eval.sample(pool, 4)
                seat = r_eval.randrange(5)
                seated = rivals[:seat] + [cand_bot] + rivals[seat:]
                draft = DraftManager(self.data)
                while not draft.done:
                    pid = draft.current_player
                    draft.make_pick(seated[pid].select_draft_pick(draft, pid, draft.action_mask(), r_eval))
                teams = draft.get_all_teams()
                trn = Tournament(self.data, [f"P{i+1}" for i in range(5)], teams, rng=r_eval)
                for pa, pb in trn.schedule:
                    b = Battle.from_ids(self.data, teams[pa], teams[pb], rng=r_eval)
                    while not b.done:
                        b.step_round(
                            collect_team_actions(b, 0, seated[pa], r_eval),
                            collect_team_actions(b, 1, seated[pb], r_eval),
                        )
                    trn.record_match(pa, pb, b.winner, b.is_draw, b.round_number, b.team_hp_pct_sum(0), b.team_hp_pct_sum(1))
                st = next(s for s in trn.standings() if s.player_id == seat)
                pts_sum += st.points
                if st.rank == 1:
                    champs += 1
            return (champs / n_t) * 100.0 + (pts_sum / n_t) * 5.0

        next_eval_t = stage1_end + 35.0
        # Stage 2: Full tournaments (diverse realistic lobbies!)
        tourn_since = 0
        while True:
            elapsed = time.monotonic() - t0
            if elapsed >= stage2_end:
                break
            self._maybe_snapshot(elapsed)
            self._run_tournament_episode("2")
            tourn_since += 1
            if tourn_since >= 8 or len(self._wrk_buf) >= 1200:
                self._flush_updates(elapsed / hard_stop, update_draft=True)
                tourn_since = 0
            if elapsed >= next_eval_t:
                ev = _eval_quick()
                _snap_best(ev, elapsed)
                print(f"    >> [EVAL @ {elapsed:5.1f}s] quick_score={ev:.1f} (best={best_score:.1f} @ {best_t:.1f}s)")
                next_eval_t += 35.0
            if elapsed >= next_log_t:
                self._log_progress(elapsed, "Stage2")
                next_log_t += 20.0

        self._flush_updates((time.monotonic() - t0) / hard_stop, update_draft=True)
        self._log_progress(time.monotonic() - t0, "Stage2-DONE")

        # Stage 3: Balanced polish
        while True:
            elapsed = time.monotonic() - t0
            if elapsed >= hard_stop:
                break
            self._maybe_snapshot(elapsed)
            self._run_tournament_episode("3")
            for _ in range(3):
                if (time.monotonic() - t0) >= hard_stop:
                    break
                sample = self.rng.sample(pool_ids, 6)
                self._run_battle_episode(sample[:3], sample[3:], self._sample_opponent("3"), opt_floor=0.0)
            self._flush_updates(elapsed / hard_stop, update_draft=True)
            if elapsed >= next_eval_t:
                ev = _eval_quick()
                _snap_best(ev, elapsed)
                print(f"    >> [EVAL @ {elapsed:5.1f}s] quick_score={ev:.1f} (best={best_score:.1f} @ {best_t:.1f}s)")
                next_eval_t += 35.0
            if elapsed >= next_log_t:
                self._log_progress(elapsed, "Stage3")
                next_log_t += 20.0

        if len(self._mgr_buf) >= 8 or len(self._wrk_buf) >= 8 or len(self._drf_buf) >= 6:
            self._flush_updates(1.0, update_draft=True)
        ev_final = _eval_quick()
        _snap_best(ev_final, time.monotonic() - t0)
        print(f"    >> [FINAL EVAL] quick_score={ev_final:.1f} (best={best_score:.1f} @ {best_t:.1f}s)")

        if best_sd is not None:
            self.model.manager_actor.load_state_dict(best_sd["manager_actor"])
            self.model.manager_critic.load_state_dict(best_sd["manager_critic"])
            self.model.worker_actor.load_state_dict(best_sd["worker_actor"])
            self.model.worker_critic.load_state_dict(best_sd["worker_critic"])
            self.model.draft_actor.load_state_dict(best_sd["draft_actor"])
            self.model.draft_critic.load_state_dict(best_sd["draft_critic"])
            self.model.sync_numpy()
            print(f"[rl_bitconjurer v4] Restored best checkpoint from t={best_t:.1f}s (score={best_score:.3f})")

        total_elapsed = round(time.monotonic() - t0, 2)
        metadata = {
            "tier": "bitconjurer",
            "version": 6,
            "algorithm": "Option-Aware Decoupled H-PPO v6 (Fast 9d Manager + Real Eval Selection)",
            "battle_episodes": self.total_battles,
            "tournament_episodes": self.total_tournaments,
            "ppo_updates": self.total_updates,
            "elapsed_sec": total_elapsed,
            "budget_sec": self.budget_sec,
            "seed": self.seed,
            "final_mean_ep_reward": round(float(np.mean(self.recent_rewards)), 3) if self.recent_rewards else 0.0,
            "final_battle_win_rate": round(float(np.mean(self.recent_wins)), 3) if self.recent_wins else 0.0,
            "final_tourn_pts": round(float(np.mean(self.recent_tourn_pts)), 3) if self.recent_tourn_pts else 0.0,
            "final_tourn_win_rate": round(float(np.mean(self.recent_tourn_wins)), 3) if self.recent_tourn_wins else 0.0,
            "self_play_snapshots": len(self.self_play_pool),
            "manager_skip_max": round(float(self.model.manager_actor.w_skip.weight.abs().max().item()), 4),
            "worker_skip_max": round(float(self.model.worker_actor.w_skip.weight.abs().max().item()), 4),
            "draft_skip_max": round(float(self.model.draft_actor.w_skip.weight.abs().max().item()), 4),
        }
        self.model.save(save_path, metadata=metadata)
        self._log_progress(total_elapsed, "SAVED")
        print(f"[rl_bitconjurer v6] Saved checkpoint -> {save_path} ({total_elapsed:.2f}s)")
        return metadata

    def _log_progress(self, elapsed: float, phase: str) -> None:
        mean_r = float(np.mean(self.recent_rewards)) if self.recent_rewards else 0.0
        wr = float(np.mean(self.recent_wins)) * 100.0 if self.recent_wins else 0.0
        t_pts = float(np.mean(self.recent_tourn_pts)) if self.recent_tourn_pts else 0.0
        t_wr = float(np.mean(self.recent_tourn_wins)) * 100.0 if self.recent_tourn_wins else 0.0
        bps = self.total_battles / max(0.01, elapsed)
        d = self.last_diag
        print(
            f"  [{elapsed:5.1f}s | {phase:<11}] B={self.total_battles:4d} ({bps:4.1f}/s) "
            f"T={self.total_tournaments:3d} U={self.total_updates:3d} | "
            f"R={mean_r:+.2f} WR={wr:4.1f}% TP={t_pts:.2f} TW={t_wr:4.1f}% | "
            f"KL={d.get('kl_m', 0):.4f}/{d.get('kl_w', 0):.4f}/{d.get('kl_d', 0):.4f} "
            f"|sk|={d.get('m_skip', 0):.2f}/{d.get('w_skip', 0):.2f}/{d.get('d_skip', 0):.2f}"
        )

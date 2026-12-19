"""Zero-dependency pure-Python Actor-Critic (A2C) for PokeDojo v3.

Uses:
  - Learned State-Value Critic V(s) = w_critic . phi(s)
  - Shared Per-Action Battle Actor pi(a|s) = softmax(w_battle . psi(s, a))
  - Shared Per-Candidate Draft Actor pi(p|d) = softmax(w_draft . xi(d, p))
  - TD(0) advantage delta = r + gamma * V(s') - V(s)

Compact JSON checkpoint (~1 KB) — runs natively in browser JS with zero deps.
"""

from __future__ import annotations

import json
import math
import random
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from ..actions import decode_slot_action, legal_indices
from ..battle import Battle
from ..config import GameData
from ..draft import DraftManager
from ..engine import collect_team_actions
from ..models import Action
from ..tournament import Tournament
from .features import (
    ACTION_FEAT_DIM,
    DRAFT_FEAT_DIM,
    STATE_FEAT_DIM,
    extract_action_features,
    extract_draft_features,
    extract_state_features,
)

CHECKPOINT_FORMAT = "pokedojo_pure_a2c_v1"


def _dot(w: Sequence[float], x: Sequence[float]) -> float:
    return sum(wi * xi for wi, xi in zip(w, x))


def _masked_softmax(scores: Sequence[float]) -> List[float]:
    max_s = max(scores)
    exps = [math.exp(max(-30.0, min(30.0, s - max_s))) for s in scores]
    total = sum(exps) or 1.0
    return [e / total for e in exps]


def _sample_categorical(probs: Sequence[float], rng: random.Random) -> int:
    r = rng.random()
    acc = 0.0
    for i, p in enumerate(probs):
        acc += p
        if r <= acc:
            return i
    return len(probs) - 1


class MaskedPolicy:
    """Shared-weight Actor-Critic policy over compact state/action/draft features."""

    def __init__(self, seed: int = 0, init_scale: float = 0.05, metadata: Optional[Dict] = None) -> None:
        rng = random.Random(seed)
        self.format = CHECKPOINT_FORMAT
        self.w_battle: List[float] = [rng.uniform(-init_scale, init_scale) for _ in range(ACTION_FEAT_DIM)]
        self.w_critic: List[float] = [0.0] * STATE_FEAT_DIM
        self.w_draft: List[float] = [rng.uniform(-init_scale, init_scale) for _ in range(DRAFT_FEAT_DIM)]
        self.metadata: Dict = dict(metadata) if metadata else {}

    def clone(self) -> "MaskedPolicy":
        p = MaskedPolicy.__new__(MaskedPolicy)
        p.format = self.format
        p.w_battle = list(self.w_battle)
        p.w_critic = list(self.w_critic)
        p.w_draft = list(self.w_draft)
        p.metadata = dict(self.metadata)
        return p

    def state_value(self, phi: Sequence[float]) -> float:
        return _dot(self.w_critic, phi)

    def select_battle_with_features(
        self,
        battle: Battle,
        side: int,
        actor_slot: int,
        mask: Sequence[bool],
        rng: random.Random,
        deterministic: bool = False,
    ) -> Tuple[int, List[int], List[float], List[List[float]]]:
        valid = legal_indices(mask)
        feats = [extract_action_features(battle, side, actor_slot, idx) for idx in valid]
        scores = [_dot(self.w_battle, f) for f in feats]
        probs = _masked_softmax(scores)
        k = max(range(len(valid)), key=lambda i: probs[i]) if deterministic else _sample_categorical(probs, rng)
        return valid[k], valid, probs, feats

    def select_draft_with_features(
        self,
        draft: DraftManager,
        player_id: int,
        mask: Sequence[bool],
        rng: random.Random,
        deterministic: bool = False,
    ) -> Tuple[int, List[int], List[float], List[List[float]]]:
        valid = [i for i in legal_indices(mask) if i < draft.data.pool_size]
        feats = [extract_draft_features(draft, player_id, pid) for pid in valid]
        scores = [_dot(self.w_draft, f) for f in feats]
        probs = _masked_softmax(scores)
        k = max(range(len(valid)), key=lambda i: probs[i]) if deterministic else _sample_categorical(probs, rng)
        return valid[k], valid, probs, feats

    def select_battle_action(
        self, battle: Battle, side: int, actor_slot: int, mask: Sequence[bool], rng: random.Random, deterministic: bool = False
    ) -> int:
        return self.select_battle_with_features(battle, side, actor_slot, mask, rng, deterministic)[0]

    def select_draft_pick(
        self, draft: DraftManager, player_id: int, mask: Sequence[bool], rng: random.Random, deterministic: bool = False
    ) -> int:
        return self.select_draft_with_features(draft, player_id, mask, rng, deterministic)[0]

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "format": self.format,
            "state_feat_dim": STATE_FEAT_DIM,
            "action_feat_dim": ACTION_FEAT_DIM,
            "draft_feat_dim": DRAFT_FEAT_DIM,
            "metadata": self.metadata,
            "w_battle": [round(v, 6) for v in self.w_battle],
            "w_critic": [round(v, 6) for v in self.w_critic],
            "w_draft": [round(v, 6) for v in self.w_draft],
        }
        with path.open("w", encoding="utf-8") as f:
            json.dump(payload, f)

    @classmethod
    def load(cls, path: Path) -> "MaskedPolicy":
        with Path(path).open("r", encoding="utf-8") as f:
            payload = json.load(f)
        p = cls.__new__(cls)
        p.format = str(payload.get("format", ""))
        p.w_battle = list(payload.get("w_battle", []))
        p.w_critic = list(payload.get("w_critic", []))
        p.w_draft = list(payload.get("w_draft", []))
        p.metadata = payload.get("metadata", {})
        return p


class PureRLTrainer:
    """TD(0) Actor-Critic trainer with state-feature delta advantage + self-play."""

    def __init__(
        self,
        data: GameData,
        seed: int = 42,
        lr_actor: float = 0.04,
        lr_critic: float = 0.02,
        lr_draft: float = 0.03,
        gamma: float = 0.95,
        entropy_coef: float = 0.01,
    ) -> None:
        self.data = data
        self.rng = random.Random(seed)
        self.policy = MaskedPolicy(seed=seed)
        self.lr_actor = lr_actor
        self.lr_critic = lr_critic
        self.lr_draft = lr_draft
        self.gamma = gamma
        self.entropy_coef = entropy_coef
        self.draft_baseline = 0.0
        self.total_battle_episodes = 0
        self.total_tournament_episodes = 0
        self.checkpoints: List[MaskedPolicy] = []

    def _run_battle_episode(
        self,
        team0_ids: Sequence[int],
        team1_ids: Sequence[int],
        opponent_agent,
        train: bool = True,
        lr_scale: float = 1.0,
    ) -> Tuple[Battle, float]:
        battle = Battle.from_ids(self.data, team0_ids, team1_ids, rng=self.rng)
        own_max = max(1, battle.team_max_hp(0))
        opp_max = max(1, battle.team_max_hp(1))
        rw = self.data.config.rewards
        ep_reward = 0.0

        while not battle.done:
            phi_s = extract_state_features(battle, 0)
            v_s = self.policy.state_value(phi_s)

            queued0: List[Action] = []
            slot_records: List[Tuple[int, List[int], List[float], List[List[float]]]] = []
            for slot in range(battle.team_size):
                mask0 = battle.slot_action_mask(0, slot)
                idx, valid, probs, feats = self.policy.select_battle_with_features(
                    battle, 0, slot, mask0, self.rng, deterministic=False
                )
                queued0.append(decode_slot_action(idx, slot))
                if len(valid) > 1:
                    chosen_k = valid.index(idx)
                    slot_records.append((chosen_k, valid, probs, feats))

            queued1 = collect_team_actions(battle, 1, opponent_agent, self.rng)
            res = battle.step_round(queued0, queued1)

            r = (
                rw.hp_shaping_weight * (res.hp_removed_by_side[1] / opp_max)
                - rw.hp_shaping_weight * (res.hp_removed_by_side[0] / own_max)
            )
            if res.done:
                r += rw.match_draw if res.is_draw else (rw.match_win if res.winner == 0 else rw.match_loss)
            ep_reward += r

            if train:
                v_next = 0.0 if res.done else self.policy.state_value(extract_state_features(battle, 0))
                td_error = max(-6.0, min(6.0, r + self.gamma * v_next - v_s))

                # Update Critic: w_v += lr_c * delta * phi(s)
                c_step = self.lr_critic * lr_scale * td_error
                wc = self.policy.w_critic
                for j, xv in enumerate(phi_s):
                    if xv != 0.0:
                        wc[j] += c_step * xv

                # Update Actor: w_pi += lr_a * delta * (psi(s, a) - E[psi])
                if slot_records:
                    a_step = (self.lr_actor * lr_scale) / len(slot_records)
                    wb = self.policy.w_battle
                    for chosen_k, valid, probs, feats in slot_records:
                        chosen_f = feats[chosen_k]
                        for j in range(ACTION_FEAT_DIM):
                            exp_f = sum(pk * fk[j] for pk, fk in zip(probs, feats))
                            grad = (chosen_f[j] - exp_f) * td_error
                            if self.entropy_coef > 0.0:
                                mean_log = sum(pk * math.log(max(1e-8, pk)) for pk in probs)
                                grad_ent = -self.entropy_coef * sum(
                                    pk * (math.log(max(1e-8, pk)) - mean_log) * fk[j]
                                    for pk, fk in zip(probs, feats)
                                )
                                grad += grad_ent
                            wb[j] += max(-1.0, min(1.0, a_step * grad))

        return battle, ep_reward

    def train_stage1(
        self,
        episodes: int,
        heuristic_agent,
        random_agent,
        heuristic_prob: float = 0.55,
        self_play_prob: float = 0.25,
        snapshot_every: int = 500,
    ) -> None:
        pool_ids = [p.id for p in self.data.pokemon]
        for ep in range(1, episodes + 1):
            sample = self.rng.sample(pool_ids, 6)
            team0, team1 = sample[:3], sample[3:]
            r = self.rng.random()
            if self.checkpoints and r < self_play_prob:
                opp = _PolicyWrapper(self.rng.choice(self.checkpoints))
            elif r < self_play_prob + heuristic_prob:
                opp = heuristic_agent
            else:
                opp = random_agent

            self._run_battle_episode(team0, team1, opp, train=True, lr_scale=1.0)
            self.total_battle_episodes += 1

            if snapshot_every > 0 and ep % snapshot_every == 0:
                self.checkpoints.append(self.policy.clone())
                if len(self.checkpoints) > 10:
                    self.checkpoints.pop(0)

    def train_stage2(
        self,
        tournaments: int,
        heuristic_agent,
        random_agent,
        snapshot_every: int = 100,
    ) -> None:
        rw = self.data.config.rewards
        num_players = self.data.config.draft.num_players

        for ep in range(1, tournaments + 1):
            agent_seat = self.rng.randrange(num_players)
            agents = []
            for p in range(num_players):
                if p == agent_seat:
                    agents.append(None)
                elif self.checkpoints and self.rng.random() < 0.3:
                    agents.append(_PolicyWrapper(self.rng.choice(self.checkpoints)))
                elif self.rng.random() < 0.65:
                    agents.append(heuristic_agent)
                else:
                    agents.append(random_agent)

            draft = DraftManager(self.data)
            draft_records: List[Tuple[int, List[float], List[List[float]]]] = []
            while not draft.done:
                pid = draft.current_player
                mask = draft.action_mask()
                if pid == agent_seat:
                    pick, valid, probs, feats = self.policy.select_draft_with_features(draft, pid, mask, self.rng)
                    draft.make_pick(pick)
                    if len(valid) > 1:
                        draft_records.append((valid.index(pick), probs, feats))
                else:
                    draft.make_pick(agents[pid].select_draft_pick(draft, pid, mask, self.rng))

            teams = draft.get_all_teams()
            tournament = Tournament(self.data, [f"P{i + 1}" for i in range(num_players)], teams, rng=self.rng)
            total_reward = 0.0

            for pa, pb in tournament.schedule:
                if pa == agent_seat or pb == agent_seat:
                    opp_id = pb if pa == agent_seat else pa
                    battle, ep_r = self._run_battle_episode(
                        teams[agent_seat], teams[opp_id], agents[opp_id], train=True, lr_scale=0.5
                    )
                    self.total_battle_episodes += 1
                    total_reward += ep_r
                    if pa == agent_seat:
                        tournament.record_match(pa, pb, battle.winner, battle.is_draw, battle.round_number, battle.team_hp_pct_sum(0), battle.team_hp_pct_sum(1))
                    else:
                        rev_w = None if battle.winner is None else (1 - battle.winner)
                        tournament.record_match(pa, pb, rev_w, battle.is_draw, battle.round_number, battle.team_hp_pct_sum(1), battle.team_hp_pct_sum(0))
                else:
                    battle = Battle.from_ids(self.data, teams[pa], teams[pb], rng=self.rng)
                    while not battle.done:
                        battle.step_round(
                            collect_team_actions(battle, 0, agents[pa], self.rng),
                            collect_team_actions(battle, 1, agents[pb], self.rng),
                        )
                    tournament.record_match(pa, pb, battle.winner, battle.is_draw, battle.round_number, battle.team_hp_pct_sum(0), battle.team_hp_pct_sum(1))

            draft_ret = total_reward * 0.25 + (rw.tournament_win if tournament.winner_id == agent_seat else 0.0)
            self.draft_baseline = 0.95 * self.draft_baseline + 0.05 * draft_ret
            adv = max(-3.0, min(3.0, (draft_ret - self.draft_baseline) / 10.0))
            wd = self.policy.w_draft
            for chosen_k, probs, feats in draft_records:
                chosen_f = feats[chosen_k]
                for j in range(DRAFT_FEAT_DIM):
                    exp_f = sum(pk * fk[j] for pk, fk in zip(probs, feats))
                    wd[j] += self.lr_draft * (chosen_f[j] - exp_f) * adv

            self.total_tournament_episodes += 1
            if snapshot_every > 0 and ep % snapshot_every == 0:
                self.checkpoints.append(self.policy.clone())
                if len(self.checkpoints) > 10:
                    self.checkpoints.pop(0)

    def save_checkpoint(self, path: Path, tier: str, started_at: float) -> None:
        self.policy.metadata = {
            "tier": tier,
            "battle_episodes": self.total_battle_episodes,
            "tournament_episodes": self.total_tournament_episodes,
            "elapsed_sec": round(time.time() - started_at, 2),
        }
        self.policy.save(path)


class _PolicyWrapper:
    def __init__(self, policy: MaskedPolicy) -> None:
        self.policy = policy
        self.name = "SelfPlayCkpt"

    def select_draft_pick(self, draft, player_id, mask, rng):
        return self.policy.select_draft_pick(draft, player_id, mask, rng, deterministic=False)

    def select_slot_action(self, battle, side, actor_slot, mask, rng):
        return decode_slot_action(
            self.policy.select_battle_action(battle, side, actor_slot, mask, rng, deterministic=False),
            actor_slot,
        )

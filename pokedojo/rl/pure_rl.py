"""Pure-Python Masked Linear-Softmax Policy Gradient (REINFORCE + baseline).

Works with ZERO external dependencies so PokeDojo's RL agents (Low/Medium/Large)
can train and play immediately anywhere Python 3.10+ is installed. Uses the exact
same 86-dim observation vector, Discrete(27) action space, masking rules,
reward shaping, and Stage 1 -> Stage 2 curriculum specified in plan.md.
"""

from __future__ import annotations

import json
import math
import random
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from ..actions import (
    BATTLE_ACTION_OFFSET,
    DRAFT_ACTION_COUNT,
    OBS_DIM,
    TOTAL_ACTION_COUNT,
    decode_battle_action,
)
from ..battle import Battle
from ..config import GameData
from ..draft import DraftManager
from ..engine import encode_battle_observation, encode_draft_observation
from ..tournament import Tournament

DRAFT_OBS_SLICE = slice(1, 44)   # 43 dims: availability(14), pick_idx(1), own(14), other(14)
DRAFT_FEAT_DIM = 43
BATTLE_OBS_SLICE = slice(44, 86) # 42 dims: 4*9 pokemon + 2 round + 4 matchup
BATTLE_FEAT_DIM = 42
BATTLE_ACT_COUNT = TOTAL_ACTION_COUNT - BATTLE_ACTION_OFFSET  # 13 (14..26)


def _masked_softmax(logits: Sequence[float], valid_indices: Sequence[int]) -> List[float]:
    max_logit = max(logits[i] for i in valid_indices)
    exps = [math.exp(max(-30.0, min(30.0, logits[i] - max_logit))) for i in valid_indices]
    total = sum(exps) or 1.0
    return [e / total for e in exps]


class MaskedPolicy:
    """Two-head masked softmax policy (draft head + battle head) over the 86-dim obs."""

    def __init__(
        self,
        seed: int = 0,
        init_scale: float = 0.02,
        metadata: Optional[Dict] = None,
    ) -> None:
        rng = random.Random(seed)
        self.w_draft: List[List[float]] = [
            [rng.uniform(-init_scale, init_scale) for _ in range(DRAFT_FEAT_DIM)]
            for _ in range(DRAFT_ACTION_COUNT)
        ]
        self.b_draft: List[float] = [0.0] * DRAFT_ACTION_COUNT

        self.w_battle: List[List[float]] = [
            [rng.uniform(-init_scale, init_scale) for _ in range(BATTLE_FEAT_DIM)]
            for _ in range(BATTLE_ACT_COUNT)
        ]
        self.b_battle: List[float] = [0.0] * BATTLE_ACT_COUNT
        self.metadata: Dict = dict(metadata) if metadata else {}

    def clone(self) -> "MaskedPolicy":
        p = MaskedPolicy.__new__(MaskedPolicy)
        p.w_draft = [list(row) for row in self.w_draft]
        p.b_draft = list(self.b_draft)
        p.w_battle = [list(row) for row in self.w_battle]
        p.b_battle = list(self.b_battle)
        p.metadata = dict(self.metadata)
        return p

    def _draft_logits(self, x: Sequence[float]) -> List[float]:
        out: List[float] = []
        for a in range(DRAFT_ACTION_COUNT):
            w = self.w_draft[a]
            s = self.b_draft[a]
            for j, xv in enumerate(x):
                if xv != 0.0:
                    s += w[j] * xv
            out.append(s)
        return out

    def _battle_logits(self, x: Sequence[float]) -> List[float]:
        out: List[float] = []
        for a in range(BATTLE_ACT_COUNT):
            w = self.w_battle[a]
            s = self.b_battle[a]
            for j, xv in enumerate(x):
                if xv != 0.0:
                    s += w[j] * xv
            out.append(s)
        return out

    def select_action_with_probs(
        self,
        obs: Sequence[float],
        mask: Sequence[bool],
        rng: random.Random,
        deterministic: bool = False,
    ) -> Tuple[int, List[int], List[float]]:
        """Returns (global_action_idx, local_valid_indices, local_probs)."""
        if obs[0] < 0.5:
            x = obs[DRAFT_OBS_SLICE]
            logits = self._draft_logits(x)
            valid_local = [i for i in range(DRAFT_ACTION_COUNT) if mask[i]]
            probs = _masked_softmax(logits, valid_local)
            if deterministic:
                best_k = max(range(len(valid_local)), key=lambda k: probs[k])
                return valid_local[best_k], valid_local, probs
            pick_k = _sample_categorical(probs, rng)
            return valid_local[pick_k], valid_local, probs
        else:
            x = obs[BATTLE_OBS_SLICE]
            logits = self._battle_logits(x)
            valid_local = [i for i in range(BATTLE_ACT_COUNT) if mask[BATTLE_ACTION_OFFSET + i]]
            probs = _masked_softmax(logits, valid_local)
            if deterministic:
                best_k = max(range(len(valid_local)), key=lambda k: probs[k])
                return BATTLE_ACTION_OFFSET + valid_local[best_k], valid_local, probs
            pick_k = _sample_categorical(probs, rng)
            return BATTLE_ACTION_OFFSET + valid_local[pick_k], valid_local, probs

    def select_action(
        self,
        obs: Sequence[float],
        mask: Sequence[bool],
        rng: random.Random,
        deterministic: bool = False,
    ) -> int:
        action, _, _ = self.select_action_with_probs(obs, mask, rng, deterministic=deterministic)
        return action

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "format": "pokedojo_pure_rl_v1",
            "obs_dim": OBS_DIM,
            "metadata": self.metadata,
            "w_draft": [[round(v, 6) for v in row] for row in self.w_draft],
            "b_draft": [round(v, 6) for v in self.b_draft],
            "w_battle": [[round(v, 6) for v in row] for row in self.w_battle],
            "b_battle": [round(v, 6) for v in self.b_battle],
        }
        with path.open("w", encoding="utf-8") as f:
            json.dump(payload, f)

    @classmethod
    def load(cls, path: Path) -> "MaskedPolicy":
        with Path(path).open("r", encoding="utf-8") as f:
            payload = json.load(f)
        p = cls.__new__(cls)
        p.w_draft = payload["w_draft"]
        p.b_draft = payload["b_draft"]
        p.w_battle = payload["w_battle"]
        p.b_battle = payload["b_battle"]
        p.metadata = payload.get("metadata", {})
        return p


def _sample_categorical(probs: Sequence[float], rng: random.Random) -> int:
    r = rng.random()
    acc = 0.0
    for i, p in enumerate(probs):
        acc += p
        if r <= acc:
            return i
    return len(probs) - 1


class PureRLTrainer:
    """Curriculum REINFORCE+Baseline trainer with action masking and self-play."""

    def __init__(
        self,
        data: GameData,
        seed: int = 42,
        lr_battle: float = 0.015,
        lr_draft: float = 0.01,
        gamma: float = 0.99,
        entropy_coef: float = 0.01,
        weight_decay: float = 1e-4,
    ) -> None:
        self.data = data
        self.rng = random.Random(seed)
        self.policy = MaskedPolicy(seed=seed)
        self.lr_battle = lr_battle
        self.lr_draft = lr_draft
        self.gamma = gamma
        self.entropy_coef = entropy_coef
        self.weight_decay = weight_decay
        self.battle_baseline = 0.0
        self.draft_baseline = 0.0
        self.total_battle_episodes = 0
        self.total_tournament_episodes = 0
        self.checkpoints: List[MaskedPolicy] = []

    def _update_head(
        self,
        w_mat: List[List[float]],
        b_vec: List[float],
        trajectory: List[Tuple[Sequence[float], int, List[int], List[float], float]],
        lr: float,
        is_draft: bool,
    ) -> None:
        if not trajectory:
            return

        # Compute discounted returns.
        returns = [0.0] * len(trajectory)
        g = 0.0
        for i in range(len(trajectory) - 1, -1, -1):
            g = trajectory[i][4] + self.gamma * g
            returns[i] = g

        # Normalize against running exponential baseline.
        mean_r = sum(returns) / len(returns)
        if is_draft:
            self.draft_baseline = 0.95 * self.draft_baseline + 0.05 * mean_r
            baseline = self.draft_baseline
        else:
            self.battle_baseline = 0.95 * self.battle_baseline + 0.05 * mean_r
            baseline = self.battle_baseline

        # Scale step by trajectory length to keep update variance bounded.
        scale = lr / math.sqrt(len(trajectory))

        for (x, chosen_local, valid_local, probs, _), ret in zip(trajectory, returns):
            adv = max(-4.0, min(4.0, (ret - baseline) / 10.0))
            if adv == 0.0 and self.entropy_coef == 0.0:
                continue

            # Policy gradient for masked softmax: d log pi(a)/dz_k = (1[k==a] - pi(k))
            for k_idx, a_local in enumerate(valid_local):
                pk = probs[k_idx]
                grad_pg = ((1.0 if a_local == chosen_local else 0.0) - pk) * adv
                # Mild entropy bonus pushes away from premature collapse.
                grad_ent = 0.0
                if self.entropy_coef > 0.0 and len(valid_local) > 1:
                    log_pk = math.log(max(1e-8, pk))
                    mean_log = sum(p * math.log(max(1e-8, p)) for p in probs)
                    grad_ent = -self.entropy_coef * pk * (log_pk - mean_log)

                step = scale * (grad_pg + grad_ent)
                w_row = w_mat[a_local]
                b_vec[a_local] += step
                for j, xv in enumerate(x):
                    if xv != 0.0:
                        w_row[j] += step * xv
                    if self.weight_decay > 0.0:
                        w_row[j] *= (1.0 - self.weight_decay * lr * 0.05)

    def _run_battle_episode(
        self,
        team0_ids: Sequence[int],
        team1_ids: Sequence[int],
        opponent_agent,
        record_trajectory: bool = True,
    ) -> Tuple[Battle, List[Tuple[Sequence[float], int, List[int], List[float], float]]]:
        battle = Battle.from_ids(self.data, team0_ids, team1_ids, rng=self.rng)
        own_max = max(1, battle.team_max_hp(0))
        opp_max = max(1, battle.team_max_hp(1))
        rw = self.data.config.rewards
        traj: List[Tuple[Sequence[float], int, List[int], List[float], float]] = []

        while not battle.done:
            mask0 = battle.action_mask(0)
            mask1 = battle.action_mask(1)
            obs0 = encode_battle_observation(battle, side=0)
            a0_global, valid_local, probs = self.policy.select_action_with_probs(
                obs0, mask0, rng=self.rng, deterministic=False
            )
            a1 = opponent_agent.select_battle_action(battle, side=1, mask=mask1, rng=self.rng)
            res = battle.step(decode_battle_action(a0_global), a1)

            step_reward = (
                rw.hp_shaping_weight * (res.hp_removed_by_side[1] / opp_max)
                - rw.hp_shaping_weight * (res.hp_removed_by_side[0] / own_max)
            )
            if res.done:
                if res.is_draw:
                    step_reward += rw.match_draw
                elif res.winner == 0:
                    step_reward += rw.match_win
                else:
                    step_reward += rw.match_loss

            if record_trajectory:
                traj.append((
                    obs0[BATTLE_OBS_SLICE],
                    a0_global - BATTLE_ACTION_OFFSET,
                    valid_local,
                    probs,
                    step_reward,
                ))

        return battle, traj

    def train_stage1(
        self,
        episodes: int,
        heuristic_agent,
        random_agent,
        heuristic_prob: float = 0.6,
        self_play_prob: float = 0.25,
        snapshot_every: int = 1000,
    ) -> None:
        """Stage 1: single 2v2 battles with random teams."""
        pool_ids = [p.id for p in self.data.pokemon]
        for ep in range(1, episodes + 1):
            sample = self.rng.sample(pool_ids, 4)
            team0, team1 = sample[:2], sample[2:]

            r = self.rng.random()
            if self.checkpoints and r < self_play_prob:
                ckpt = self.rng.choice(self.checkpoints)
                opp = _PolicyWrapper(ckpt)
            elif r < self_play_prob + heuristic_prob:
                opp = heuristic_agent
            else:
                opp = random_agent

            _, traj = self._run_battle_episode(team0, team1, opp, record_trajectory=True)
            self._update_head(self.policy.w_battle, self.policy.b_battle, traj, self.lr_battle, is_draft=False)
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
        snapshot_every: int = 500,
    ) -> None:
        """Stage 2: full 5-player snake draft -> round-robin with randomized seat."""
        rw = self.data.config.rewards
        num_players = self.data.config.draft.num_players

        for ep in range(1, tournaments + 1):
            agent_seat = self.rng.randrange(num_players)
            agents = []
            for p in range(num_players):
                if p == agent_seat:
                    agents.append(None)  # Controlled by self.policy
                elif self.checkpoints and self.rng.random() < 0.3:
                    agents.append(_PolicyWrapper(self.rng.choice(self.checkpoints)))
                elif self.rng.random() < 0.7:
                    agents.append(heuristic_agent)
                else:
                    agents.append(random_agent)

            draft = DraftManager(self.data)
            draft_traj: List[Tuple[Sequence[float], int, List[int], List[float], float]] = []
            while not draft.done:
                pid = draft.current_player
                mask = draft.action_mask()
                if pid == agent_seat:
                    obs = encode_draft_observation(draft, pid)
                    pick_idx, valid_local, probs = self.policy.select_action_with_probs(
                        obs, mask, rng=self.rng, deterministic=False
                    )
                    draft.make_pick(pick_idx)
                    draft_traj.append((obs[DRAFT_OBS_SLICE], pick_idx, valid_local, probs, 0.0))
                else:
                    pick = agents[pid].select_draft_pick(draft, pid, mask, self.rng)
                    draft.make_pick(pick)

            teams = draft.get_all_teams()
            names = [f"P{i + 1}" for i in range(num_players)]
            tournament = Tournament(self.data, names, teams, rng=self.rng)
            agent_match_reward_total = 0.0

            for pa, pb in tournament.schedule:
                if pa == agent_seat or pb == agent_seat:
                    opp_id = pb if pa == agent_seat else pa
                    opp = agents[opp_id]
                    battle, b_traj = self._run_battle_episode(
                        teams[agent_seat], teams[opp_id], opp, record_trajectory=True
                    )
                    self._update_head(
                        self.policy.w_battle, self.policy.b_battle, b_traj, self.lr_battle * 0.6, is_draft=False
                    )
                    self.total_battle_episodes += 1
                    m_ret = sum(step[4] for step in b_traj)
                    agent_match_reward_total += m_ret

                    if pa == agent_seat:
                        tournament.record_match(
                            pa, pb, battle.winner, battle.is_draw,
                            battle.round_number, battle.team_hp_pct_sum(0), battle.team_hp_pct_sum(1)
                        )
                    else:
                        rev_winner = None if battle.winner is None else (1 - battle.winner)
                        tournament.record_match(
                            pa, pb, rev_winner, battle.is_draw,
                            battle.round_number, battle.team_hp_pct_sum(1), battle.team_hp_pct_sum(0)
                        )
                else:
                    # Simulate non-agent match headless.
                    battle = Battle.from_ids(self.data, teams[pa], teams[pb], rng=self.rng)
                    while not battle.done:
                        a0 = agents[pa].select_battle_action(battle, 0, battle.action_mask(0), self.rng)
                        a1 = agents[pb].select_battle_action(battle, 1, battle.action_mask(1), self.rng)
                        battle.step(a0, a1)
                    tournament.record_match(
                        pa, pb, battle.winner, battle.is_draw,
                        battle.round_number, battle.team_hp_pct_sum(0), battle.team_hp_pct_sum(1)
                    )

            won_tournament = tournament.winner_id == agent_seat
            draft_terminal = agent_match_reward_total * 0.25 + (rw.tournament_win if won_tournament else 0.0)
            if draft_traj:
                last = draft_traj[-1]
                draft_traj[-1] = (last[0], last[1], last[2], last[3], draft_terminal)
                self._update_head(
                    self.policy.w_draft, self.policy.b_draft, draft_traj, self.lr_draft, is_draft=True
                )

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
    """Thin adapter exposing MaskedPolicy as a battle/draft opponent during training."""

    def __init__(self, policy: MaskedPolicy) -> None:
        self.policy = policy
        self.name = "SelfPlayCkpt"

    def select_draft_pick(self, draft, player_id, mask, rng):
        obs = encode_draft_observation(draft, player_id)
        return self.policy.select_action(obs, mask, rng=rng, deterministic=False)

    def select_battle_action(self, battle, side, mask, rng):
        obs = encode_battle_observation(battle, side)
        idx = self.policy.select_action(obs, mask, rng=rng, deterministic=False)
        return decode_battle_action(idx)

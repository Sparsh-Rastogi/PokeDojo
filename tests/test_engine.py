"""Update tests for PokeDojo v3 (3v3 queued rounds, focus-fire, sleep/poison/shield, per-move types)."""

from __future__ import annotations

import random
import tempfile
import unittest
from pathlib import Path

from pokedojo.actions import (
    BATTLE_ACTION_OFFSET,
    OBS_DIM,
    REST_ACTION_INDEX,
    TOTAL_ACTION_COUNT,
    decode_slot_action,
    encode_slot_action,
)
from pokedojo.agents import HeuristicBot, RandomAgent, RLAgent
from pokedojo.battle import Battle
from pokedojo.config import load_game_data
from pokedojo.draft import DraftManager
from pokedojo.engine import (
    GameEngine,
    encode_draft_observation,
    encode_slot_observation,
)
from pokedojo.models import Action
from pokedojo.rl.pure_rl import MaskedPolicy, PureRLTrainer
from pokedojo.tournament import Tournament


class TestDataAndTypes(unittest.TestCase):
    def setUp(self) -> None:
        self.data = load_game_data()

    def test_roster_types_and_move_types(self) -> None:
        self.assertEqual(self.data.pool_size, 21)
        self.assertEqual(len(self.data.types), 12)
        self.assertEqual(self.data.get_pokemon(14).name, "Froakie")
        self.assertEqual(self.data.get_pokemon(15).name, "Chikorita")
        self.assertEqual(self.data.get_pokemon(18).name, "Chimchar")
        # Authentic per-move types
        self.assertEqual(self.data.get_pokemon(3).moves[0].type, "Normal")  # Pikachu Quick Attack
        self.assertEqual(self.data.get_pokemon(5).moves[1].type, "Rock")    # Geodude Rock Throw
        self.assertEqual(self.data.get_pokemon(18).moves[1].type, "Fighting")  # Chimchar Mach Punch

    def test_type_chart_precedence(self) -> None:
        # 12x12 matrix matches type_chart and preserves Ghost > Ghost = 1.5x.
        self.assertEqual(len(self.data.type_matrix), 12)
        for row in self.data.type_matrix:
            self.assertEqual(len(row), 12)
        self.assertEqual(self.data.type_modifier("Ghost", "Ghost"), 1.5)
        self.assertEqual(self.data.type_modifier("Psychic", "Ghost"), 0.5)
        self.assertEqual(self.data.type_modifier("Normal", "Ground"), 1.0)
        # Sleep duration is 2 rounds; Pidgey stamina costs reduced to 5/10/17.
        self.assertEqual(self.data.get_pokemon(15).moves[1].effects["sleep"]["duration"], 2)
        self.assertEqual(self.data.get_pokemon(16).moves[1].effects["sleep"]["duration"], 2)
        self.assertEqual([m.stamina_cost for m in self.data.get_pokemon(6).moves], [5, 10, 17])


class TestActionsAndMasking(unittest.TestCase):
    def setUp(self) -> None:
        self.data = load_game_data()

    def test_slot_action_roundtrip(self) -> None:
        for idx in range(BATTLE_ACTION_OFFSET, TOTAL_ACTION_COUNT):
            act = decode_slot_action(idx, actor_slot=1)
            self.assertEqual(encode_slot_action(act), idx)

    def test_aoe_self_only_and_sleep_mask(self) -> None:
        # Koffing (4) AoE, Snorlax (11) self-only heal, Chikorita (15) sleep powder
        b = Battle.from_ids(self.data, [4, 11, 15], [0, 1, 2], rng=random.Random(1))
        m_koffing = b.slot_action_mask(0, 0)
        self.assertTrue(m_koffing[encode_slot_action(Action.use_move(0, 2, 0))])
        self.assertFalse(m_koffing[encode_slot_action(Action.use_move(0, 2, 1))])
        self.assertFalse(m_koffing[encode_slot_action(Action.use_move(0, 2, 2))])

        m_snorlax = b.slot_action_mask(0, 1)
        self.assertFalse(m_snorlax[encode_slot_action(Action.use_move(1, 1, 0))])
        self.assertTrue(m_snorlax[encode_slot_action(Action.use_move(1, 1, 1))])
        self.assertFalse(m_snorlax[encode_slot_action(Action.use_move(1, 1, 2))])

        # Sleeping actor can only Rest/Skip (30).
        b.teams[0][0].sleep_turns = 2
        m_asleep = b.slot_action_mask(0, 0)
        self.assertEqual([i for i, ok in enumerate(m_asleep) if ok], [REST_ACTION_INDEX])

        # Already-sleeping enemy cannot be targeted by Sleep Powder.
        b.teams[1][0].sleep_turns = 2
        m_chik = b.slot_action_mask(0, 2)
        self.assertFalse(m_chik[encode_slot_action(Action.use_move(2, 1, 0))])
        self.assertTrue(m_chik[encode_slot_action(Action.use_move(2, 1, 1))])


class TestDraft(unittest.TestCase):
    def setUp(self) -> None:
        self.data = load_game_data()

    def test_three_round_snake_draft(self) -> None:
        draft = DraftManager(self.data)
        expected = [0, 1, 2, 3, 4, 4, 3, 2, 1, 0, 0, 1, 2, 3, 4]
        seen = []
        for pid in range(15):
            seen.append(draft.current_player)
            draft.make_pick(pid)
        self.assertEqual(seen, expected)
        self.assertTrue(draft.done)
        self.assertEqual(len(draft.available_ids), 6)
        for team in draft.picks:
            self.assertEqual(len(team), 3)


class TestBattleMechanics(unittest.TestCase):
    def setUp(self) -> None:
        self.data = load_game_data()

    def test_stamina_coef_and_regen(self) -> None:
        b = Battle.from_ids(self.data, [0, 1, 2], [11, 1, 2], rng=random.Random(2))
        b.teams[0][0].stamina = 60  # acting with Ember (14): 60-14+5 = 51
        b.teams[0][1].stamina = 60  # resting: 60+20 = 80
        b.teams[0][2].stamina = 60  # sleeping: 60+10 = 70
        b.teams[0][2].sleep_turns = 3
        b.step_round(
            [Action.use_move(0, 0, 0), Action.rest(1), Action.rest(2)],
            [Action.rest(0), Action.rest(1), Action.rest(2)],
        )
        self.assertEqual(b.teams[0][0].stamina, 51)
        self.assertEqual(b.teams[0][1].stamina, 80)
        self.assertEqual(b.teams[0][2].stamina, 70)
        self.assertEqual(b.teams[0][2].sleep_turns, 2)

    def test_focus_fire_multipliers(self) -> None:
        # Compare 1 attacker vs 3 attackers hitting Snorlax (neutral, no crits/variance)
        data = load_game_data()
        # Use fixed deterministic RNG returning 0.5 (no crit, variance = 1.0)
        class FixedRng(random.Random):
            def random(self): return 0.99
            def uniform(self, a, b): return 1.0

        b1 = Battle.from_ids(data, [11, 1, 2], [11, 1, 2], rng=FixedRng())
        r1 = b1.step_round(
            [Action.use_move(0, 0, 0), Action.rest(1), Action.rest(2)],
            [Action.rest(0), Action.rest(1), Action.rest(2)],
        )
        single_dmg = r1.hp_removed_by_side[1]

        b3 = Battle.from_ids(data, [11, 11, 11], [11, 1, 2], rng=FixedRng())
        r3 = b3.step_round(
            [Action.use_move(0, 0, 0), Action.use_move(1, 0, 0), Action.use_move(2, 0, 0)],
            [Action.rest(0), Action.rest(1), Action.rest(2)],
        )
        # 3 Tackle hits each scaled by 0.65
        tackle_dmg = b3.teams[0][0].moves[0].base_damage
        expected_each = max(1, round(tackle_dmg * 0.65))
        self.assertEqual(r3.hp_removed_by_side[1], expected_each * 3)
        self.assertLess(r3.hp_removed_by_side[1], single_dmg * 3)

    def test_rest_dodge_multiplier(self) -> None:
        class FixedRng(random.Random):
            def random(self): return 0.99
            def uniform(self, a, b): return 1.0

        # Snorlax (spd 40) attacks resting Abra (spd 105) -> diff = +65 -> dodge reduces dmg.
        b_fast = Battle.from_ids(self.data, [11, 1, 2], [10, 1, 2], rng=FixedRng())
        tackle_dmg = b_fast.teams[0][0].moves[0].base_damage
        dodge_mod = self.data.config.battle.rest_dodge_multiplier(40, 105)
        self.assertLess(dodge_mod, 1.0)
        res = b_fast.step_round(
            [Action.use_move(0, 0, 0), Action.rest(1), Action.rest(2)],
            [Action.rest(0), Action.rest(1), Action.rest(2)],
        )
        self.assertEqual(res.hp_removed_by_side[1], max(1, round(tackle_dmg * dodge_mod)))
        self.assertTrue(any("dodge" in ev.message for ev in res.events))

        # Slower resting defender clamped at 1.0x (no extra dmg penalty).
        self.assertEqual(self.data.config.battle.rest_dodge_multiplier(105, 40), 1.0)
        self.assertEqual(self.data.config.battle.rest_dodge_multiplier(80, 80), 1.0)

    def test_sleep_burn_wakes_poison_does_not(self) -> None:
        # Chikorita Poison Powder (pure status) must poison AND NOT wake a sleeping target.
        b_p = Battle.from_ids(self.data, [15, 0, 1], [11, 1, 2], rng=random.Random(3))
        b_p.teams[1][0].sleep_turns = 3
        b_p.step_round(
            [Action.use_move(0, 2, 0), Action.rest(1), Action.rest(2)],  # Chikorita Poison Powder
            [Action.rest(0), Action.rest(1), Action.rest(2)],
        )
        self.assertIsNotNone(b_p.teams[1][0].poison)
        self.assertEqual(b_p.teams[1][0].sleep_turns, 2)  # Still asleep (decremented 3 -> 2)!

        # Burn DoT MUST wake a sleeping target.
        from pokedojo.models import BurnStatus
        b_b = Battle.from_ids(self.data, [0, 1, 2], [11, 1, 2], rng=random.Random(5))
        b_b.teams[1][0].sleep_turns = 3
        b_b.teams[1][0].burn = BurnStatus(duration=2, attack_multiplier=0.75, dot_damage=8)
        b_b.step_round([Action.rest(0), Action.rest(1), Action.rest(2)], [Action.rest(0), Action.rest(1), Action.rest(2)])
        self.assertEqual(b_b.teams[1][0].sleep_turns, 0)  # Woken by burn!

    def test_shield_priority_and_halves_damage(self) -> None:
        class FixedRng(random.Random):
            def random(self): return 0.99
            def uniform(self, a, b): return 1.0

        # Slow Cubone (68 spd) Protect vs fast Abra (105 spd) Psychic!
        b = Battle.from_ids(self.data, [19, 1, 2], [10, 1, 2], rng=FixedRng())
        psychic_dmg = b.teams[1][0].moves[2].base_damage
        res = b.step_round(
            [Action.use_move(0, 2, 0), Action.rest(1), Action.rest(2)],  # Protect
            [Action.use_move(0, 2, 0), Action.rest(1), Action.rest(2)],  # Psychic
        )
        self.assertEqual(res.hp_removed_by_side[0], round(psychic_dmg * 0.5))
        self.assertIsNone(b.teams[0][0].shield)  # Expires at end of round

    def test_dead_target_fizzles(self) -> None:
        b = Battle.from_ids(self.data, [10, 13, 14], [11, 1, 2], rng=random.Random(6))
        b.teams[1][0].hp = 1
        res = b.step_round(
            [Action.use_move(0, 0, 0), Action.use_move(1, 0, 0), Action.rest(2)],
            [Action.rest(0), Action.rest(1), Action.rest(2)],
        )
        self.assertTrue(any(ev.kind == "fizzle" and ev.side == 0 for ev in res.events))

    def test_turn_cap_40_and_draw(self) -> None:
        b = Battle.from_ids(self.data, [11, 1, 2], [11, 1, 2], rng=random.Random(7))
        for _ in range(40):
            b.step_round([Action.rest(0), Action.rest(1), Action.rest(2)], [Action.rest(0), Action.rest(1), Action.rest(2)])
        self.assertTrue(b.done)
        self.assertTrue(b.is_draw)


class TestObsTournamentAndRL(unittest.TestCase):
    def setUp(self) -> None:
        self.data = load_game_data()

    def test_obs_and_full_tournament(self) -> None:
        draft = DraftManager(self.data)
        d_obs = encode_draft_observation(draft, 0)
        self.assertEqual(len(d_obs), OBS_DIM)
        self.assertTrue(all(0.0 <= v <= 1.0 for v in d_obs))

        b = Battle.from_ids(self.data, [0, 1, 2], [3, 4, 5], rng=random.Random(1))
        b_obs = encode_slot_observation(b, 0, 0)
        self.assertEqual(len(b_obs), OBS_DIM)
        self.assertTrue(all(0.0 <= v <= 1.0 for v in b_obs))

        engine = GameEngine(self.data, rng=random.Random(42))
        agents = [HeuristicBot(f"Bot{i}") for i in range(5)]
        d, t, s = engine.run_tournament(agents)
        self.assertTrue(d.done and t.done)
        self.assertEqual(len(t.records), 10)
        self.assertEqual(len(s), 5)

    def test_pure_rl_v3_and_old_checkpoint_rejection(self) -> None:
        trainer = PureRLTrainer(self.data, seed=1)
        trainer.train_stage1(5, HeuristicBot(), RandomAgent(), snapshot_every=5)
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "rl_a2c.json"
            trainer.policy.save(p)
            agent = RLAgent("A2C", p, deterministic=True)
            self.assertEqual(agent.backend, "pure_a2c")
            # Old format JSON must fail gracefully.
            p_old = Path(tmp) / "rl_old.json"
            p_old.write_text('{"format":"pokedojo_pure_rl_v3","obs_dim":151,"w_draft":[],"b_draft":[],"w_battle":[],"b_battle":[]}', encoding="utf-8")
            self.assertEqual(RLAgent("Old", p_old).backend, "incompatible_checkpoint")


if __name__ == "__main__":
    unittest.main()

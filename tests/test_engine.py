"""Unit tests for PokeDojo core engine, masking, tournament, and RL modules."""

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
    decode_battle_action,
    encode_battle_action,
)
from pokedojo.agents import HeuristicBot, RandomAgent, RLAgent
from pokedojo.battle import Battle
from pokedojo.config import load_game_data
from pokedojo.draft import DraftManager
from pokedojo.engine import (
    GameEngine,
    encode_battle_observation,
    encode_draft_observation,
)
from pokedojo.models import Action
from pokedojo.rl.pure_rl import MaskedPolicy, PureRLTrainer
from pokedojo.tournament import Tournament


class TestDataAndTypes(unittest.TestCase):
    def setUp(self) -> None:
        self.data = load_game_data()

    def test_roster_and_moves(self) -> None:
        self.assertEqual(self.data.pool_size, 14)
        self.assertEqual(len(self.data.types), 12)
        for p in self.data.pokemon:
            self.assertEqual(len(p.moves), 3)
            self.assertEqual(p.type, self.data.types[p.type_id])

    def test_type_chart_precedence(self) -> None:
        self.assertEqual(self.data.type_modifier("Water", "Fire"), 1.5)
        self.assertEqual(self.data.type_modifier("Fire", "Water"), 0.5)
        self.assertEqual(self.data.type_modifier("Normal", "Water"), 1.0)
        # Ghost > Ghost must stay 1.5x (not overridden by reverse NVE).
        self.assertEqual(self.data.type_modifier("Ghost", "Ghost"), 1.5)
        self.assertEqual(self.data.type_modifier("Psychic", "Ghost"), 0.5)
        self.assertEqual(self.data.type_modifier("Ghost", "Psychic"), 1.5)


class TestActionsAndMasking(unittest.TestCase):
    def setUp(self) -> None:
        self.data = load_game_data()

    def test_battle_action_roundtrip(self) -> None:
        for idx in range(BATTLE_ACTION_OFFSET, TOTAL_ACTION_COUNT):
            act = decode_battle_action(idx)
            self.assertEqual(encode_battle_action(act), idx)

    def test_aoe_and_self_only_masks(self) -> None:
        # Koffing (4) has AoE Poison Gas at slot 2; Snorlax (11) has self_only Slumber at slot 1.
        battle = Battle.from_ids(self.data, [4, 11], [0, 1], rng=random.Random(1))
        mask = battle.action_mask(0)

        # AoE Poison Gas (actor 0, move 2): target=0 valid, target=1 masked out.
        self.assertTrue(mask[encode_battle_action(Action.use_move(0, 2, 0))])
        self.assertFalse(mask[encode_battle_action(Action.use_move(0, 2, 1))])

        # Snorlax Slumber (actor 1, move 1): self target=1 valid, ally target=0 masked out.
        self.assertFalse(mask[encode_battle_action(Action.use_move(1, 1, 0))])
        self.assertTrue(mask[encode_battle_action(Action.use_move(1, 1, 1))])
        self.assertTrue(mask[REST_ACTION_INDEX])

    def test_fainted_and_stamina_and_cooldown_masks(self) -> None:
        battle = Battle.from_ids(self.data, [0, 1], [2, 3], rng=random.Random(2))
        battle.teams[0][0].hp = 0  # Charmander fainted
        battle.teams[0][1].stamina = 12  # Squirtle can only afford Water Gun (10)
        battle.teams[1][0].hp = 0  # Bulbasaur fainted
        mask = battle.action_mask(0)

        for idx in range(14, 20):  # actor 0
            self.assertFalse(mask[idx])
        # Squirtle Water Gun vs fainted target 0 blocked, target 1 valid.
        self.assertFalse(mask[encode_battle_action(Action.use_move(1, 0, 0))])
        self.assertTrue(mask[encode_battle_action(Action.use_move(1, 0, 1))])
        # Squirtle Aqua Ring (24 stam) and Hydro Pump (36 stam) blocked.
        self.assertFalse(mask[encode_battle_action(Action.use_move(1, 1, 1))])
        self.assertFalse(mask[encode_battle_action(Action.use_move(1, 2, 1))])
        self.assertTrue(mask[REST_ACTION_INDEX])


class TestDraft(unittest.TestCase):
    def setUp(self) -> None:
        self.data = load_game_data()

    def test_snake_order_and_legality(self) -> None:
        draft = DraftManager(self.data)
        expected = [0, 1, 2, 3, 4, 4, 3, 2, 1, 0]
        seen = []
        for pid in range(10):
            seen.append(draft.current_player)
            draft.make_pick(pid)
        self.assertEqual(seen, expected)
        self.assertTrue(draft.done)
        self.assertEqual(len(draft.available_ids), 4)
        for team in draft.picks:
            self.assertEqual(len(team), 2)

    def test_duplicate_pick_rejected(self) -> None:
        draft = DraftManager(self.data)
        draft.make_pick(3)
        with self.assertRaises(ValueError):
            draft.make_pick(3)


class TestBattleMechanics(unittest.TestCase):
    def setUp(self) -> None:
        self.data = load_game_data()

    def test_cooldown_blocks_exact_rounds(self) -> None:
        # Charmander Fire Spin (slot 1) has cooldown=1: usable R1, blocked R2, usable R3.
        battle = Battle.from_ids(self.data, [0, 1], [11, 1], rng=random.Random(3))
        battle.step(Action.use_move(0, 1, 0), Action.rest())
        self.assertEqual(battle.teams[0][0].cooldowns[1], 1)
        self.assertFalse(battle.action_mask(0)[encode_battle_action(Action.use_move(0, 1, 0))])

        battle.step(Action.rest(), Action.rest())
        self.assertEqual(battle.teams[0][0].cooldowns[1], 0)
        self.assertTrue(battle.action_mask(0)[encode_battle_action(Action.use_move(0, 1, 0))])

    def test_stamina_regen_acting_idle_rest(self) -> None:
        battle = Battle.from_ids(self.data, [0, 1], [11, 1], rng=random.Random(4))
        # Drain both first so regen doesn't hit 100 cap.
        battle.teams[0][0].stamina = 60
        battle.teams[0][1].stamina = 60
        battle.teams[1][0].stamina = 50
        battle.teams[1][1].stamina = 50

        # Side 0 acts with actor 0 (Ember costs 14): 60 - 14 + 5 = 51; actor 1 idle: 60 + 20 = 80.
        # Side 1 Rests: both 50 + 20 = 70.
        battle.step(Action.use_move(0, 0, 0), Action.rest())
        self.assertEqual(battle.teams[0][0].stamina, 51)
        self.assertEqual(battle.teams[0][1].stamina, 80)
        self.assertEqual(battle.teams[1][0].stamina, 70)
        self.assertEqual(battle.teams[1][1].stamina, 70)

    def test_speed_order_and_fizzle(self) -> None:
        # Abra (spd 105) vs Snorlax (spd 40) with Snorlax at 1 HP.
        battle = Battle.from_ids(self.data, [10, 1], [11, 2], rng=random.Random(5))
        battle.teams[1][0].hp = 1
        res = battle.step(Action.use_move(0, 0, 0), Action.use_move(0, 0, 0))
        self.assertFalse(battle.teams[1][0].alive)
        self.assertTrue(any(ev.kind == "fizzle" and ev.side == 1 for ev in res.events))

    def test_lifesteal_recoil_burn_and_heal_cap(self) -> None:
        # Bulbasaur (2) Leech Seed vs Squirtle (1)
        b1 = Battle.from_ids(self.data, [2, 1], [1, 0], rng=random.Random(6))
        b1.teams[0][0].hp = 60
        b1.step(Action.use_move(0, 1, 0), Action.rest())
        self.assertGreater(b1.teams[0][0].hp, 60)

        # Machop (8) Submission recoil
        b2 = Battle.from_ids(self.data, [8, 1], [11, 0], rng=random.Random(7))
        b2.step(Action.use_move(0, 2, 0), Action.rest())
        self.assertLess(b2.teams[0][0].hp, b2.teams[0][0].max_hp)

        # Vulpix (12) Will-O-Wisp burn
        b3 = Battle.from_ids(self.data, [12, 1], [11, 0], rng=random.Random(8))
        b3.step(Action.use_move(0, 1, 0), Action.rest())
        self.assertIsNotNone(b3.teams[1][0].burn)

        # Heal capped at max HP and unaffected by low stamina coef.
        b4 = Battle.from_ids(self.data, [1, 0], [11, 2], rng=random.Random(9))
        expected_heal = b4.teams[0][0].moves[1].heal_amount
        b4.teams[0][0].hp = 50
        b4.teams[0][0].stamina = b4.teams[0][0].moves[1].stamina_cost
        b4.step(Action.use_move(0, 1, 0), Action.rest())
        self.assertEqual(b4.teams[0][0].hp, 50 + expected_heal)

    def test_turn_cap_and_draw(self) -> None:
        battle = Battle.from_ids(self.data, [11, 1], [11, 1], rng=random.Random(10))
        for _ in range(self.data.config.battle.turn_cap):
            battle.step(Action.rest(), Action.rest())
        self.assertTrue(battle.done)
        self.assertTrue(battle.is_draw)
        self.assertIsNone(battle.winner)


class TestTournamentAndTieBreakers(unittest.TestCase):
    def setUp(self) -> None:
        self.data = load_game_data()

    def test_h2h_and_hp_tiebreakers(self) -> None:
        teams = [(0, 1), (2, 3), (4, 5)]
        t = Tournament(self.data, ["A", "B", "C"], teams, rng=random.Random(1))
        # A beats B, B beats C, C beats A -> all at 1.0 pt, all 1.0 H2H; break by HP%.
        t.record_match(0, 1, battle_winner=0, is_draw=False, rounds=10, hp_pct_a=1.2, hp_pct_b=0.0)
        t.record_match(1, 2, battle_winner=0, is_draw=False, rounds=10, hp_pct_a=1.8, hp_pct_b=0.0)
        t.record_match(2, 0, battle_winner=0, is_draw=False, rounds=10, hp_pct_a=0.9, hp_pct_b=0.0)
        s = t.standings()
        self.assertEqual([x.name for x in s], ["B", "A", "C"])

    def test_full_engine_tournament(self) -> None:
        engine = GameEngine(self.data, rng=random.Random(42))
        agents = [HeuristicBot(f"Bot{i}") for i in range(5)]
        draft, tournament, standings = engine.run_tournament(agents)
        self.assertTrue(draft.done)
        self.assertTrue(tournament.done)
        self.assertEqual(len(tournament.records), 10)
        self.assertEqual(len(standings), 5)


class TestObsAndPureRL(unittest.TestCase):
    def setUp(self) -> None:
        self.data = load_game_data()

    def test_observation_shapes_and_bounds(self) -> None:
        draft = DraftManager(self.data)
        d_obs = encode_draft_observation(draft, 0)
        self.assertEqual(len(d_obs), OBS_DIM)
        self.assertEqual(d_obs[0], 0.0)
        self.assertTrue(all(0.0 <= v <= 1.0 for v in d_obs))

        battle = Battle.from_ids(self.data, [0, 1], [2, 3], rng=random.Random(1))
        b_obs = encode_battle_observation(battle, 0)
        self.assertEqual(len(b_obs), OBS_DIM)
        self.assertEqual(b_obs[0], 1.0)
        self.assertTrue(all(0.0 <= v <= 1.0 for v in b_obs))

    def test_pure_rl_train_save_load(self) -> None:
        trainer = PureRLTrainer(self.data, seed=1)
        heur, rand = HeuristicBot(), RandomAgent()
        trainer.train_stage1(10, heur, rand, snapshot_every=5)
        trainer.train_stage2(2, heur, rand, snapshot_every=2)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "rl_test.json"
            trainer.policy.save(path)
            loaded = MaskedPolicy.load(path)
            self.assertEqual(len(loaded.w_draft), len(trainer.policy.w_draft))
            agent = RLAgent("TestRL", path, deterministic=True)
            self.assertEqual(agent.backend, "pure_rl")


if __name__ == "__main__":
    unittest.main()

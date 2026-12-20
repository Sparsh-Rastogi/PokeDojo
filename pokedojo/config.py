"""Configuration and Pokemon dataset loading for PokeDojo v3."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from .models import Move, PokemonTemplate

DEFAULT_DATA_DIR = Path(__file__).resolve().parent.parent / "data"


@dataclass(frozen=True)
class StaminaConfig:
    max: int = 100
    start: int = 100
    acting_regen: int = 5
    idle_regen: int = 10
    sleep_regen: int = 10
    rest_regen: int = 20
    coef_base: float = 0.2
    coef_divisor: float = 125.0


@dataclass(frozen=True)
class BattleConfig:
    team_size: int = 3
    turn_cap: int = 40
    crit_chance: float = 0.05
    crit_multiplier: float = 1.5
    variance_min: float = 0.9
    variance_max: float = 1.1
    type_super_effective: float = 1.5
    type_neutral: float = 1.0
    type_not_very_effective: float = 0.5
    focus_fire_multipliers: Tuple[float, float, float] = (1.0, 0.85, 0.65)
    shield_multiplier: float = 0.5
    rest_dodge_base: float = 0.0
    rest_dodge_speed_factor: float = 0.006
    rest_dodge_min: float = 0.55
    rest_dodge_max: float = 1.0

    def focus_multiplier(self, attacker_count: int) -> float:
        if attacker_count <= 1:
            return self.focus_fire_multipliers[0]
        if attacker_count == 2:
            return self.focus_fire_multipliers[1]
        return self.focus_fire_multipliers[2]

    def rest_dodge_multiplier(self, attacker_speed: int, defender_speed: int) -> float:
        raw = 1.0 - self.rest_dodge_base - self.rest_dodge_speed_factor * (defender_speed - attacker_speed)
        return max(self.rest_dodge_min, min(self.rest_dodge_max, raw))


@dataclass(frozen=True)
class DraftConfig:
    team_size: int = 3
    num_players: int = 5
    snake_order: Tuple[int, ...] = (0, 1, 2, 3, 4, 4, 3, 2, 1, 0, 0, 1, 2, 3, 4)


@dataclass(frozen=True)
class TournamentConfig:
    win_points: float = 1.0
    draw_points: float = 0.5
    loss_points: float = 0.0


@dataclass(frozen=True)
class RewardConfig:
    hp_shaping_weight: float = 5.0
    match_win: float = 10.0
    match_loss: float = -10.0
    match_draw: float = 0.0
    tournament_win: float = 25.0
    synergy_bonus: float = 0.0


@dataclass(frozen=True)
class GameConfig:
    stamina: StaminaConfig = StaminaConfig()
    battle: BattleConfig = BattleConfig()
    draft: DraftConfig = DraftConfig()
    tournament: TournamentConfig = TournamentConfig()
    rewards: RewardConfig = RewardConfig()


@dataclass(frozen=True)
class GameData:
    types: Tuple[str, ...]
    type_to_id: Dict[str, int]
    type_chart: Dict[str, Dict[str, Tuple[str, ...]]]
    type_matrix: Tuple[Tuple[float, ...], ...]
    pokemon: Tuple[PokemonTemplate, ...]
    pokemon_by_id: Dict[int, PokemonTemplate]
    pokemon_by_slug: Dict[str, PokemonTemplate]
    config: GameConfig

    def type_modifier(self, attack_type: str, defend_type: str) -> float:
        i = self.type_to_id.get(attack_type)
        j = self.type_to_id.get(defend_type)
        if i is None or j is None:
            return self.config.battle.type_neutral
        return self.type_matrix[i][j]

    def weaknesses_of(self, defend_type: str) -> List[str]:
        return [
            atk_type
            for atk_type, entry in self.type_chart.items()
            if defend_type in entry["super_effective"]
        ]

    def resistances_of(self, defend_type: str) -> List[str]:
        return [
            atk_type
            for atk_type, entry in self.type_chart.items()
            if defend_type in entry["not_very_effective"]
        ]

    def get_pokemon(self, pokemon_id: int) -> PokemonTemplate:
        return self.pokemon_by_id[pokemon_id]

    @property
    def pool_size(self) -> int:
        return len(self.pokemon)


def load_config(path: Optional[Path] = None) -> GameConfig:
    cfg_path = Path(path) if path else DEFAULT_DATA_DIR / "config.json"
    with cfg_path.open("r", encoding="utf-8") as f:
        raw = json.load(f)

    st = raw.get("stamina", {})
    bt = raw.get("battle", {})
    dr = raw.get("draft", {})
    tn = raw.get("tournament", {})
    rw = raw.get("rewards", {})

    ff = bt.get("focus_fire_multipliers", {})
    ff_tuple = (
        float(ff.get("1", 1.0)),
        float(ff.get("2", 0.85)),
        float(ff.get("3", 0.65)),
    )

    return GameConfig(
        stamina=StaminaConfig(
            max=int(st.get("max", 100)),
            start=int(st.get("start", 100)),
            acting_regen=int(st.get("acting_regen", 5)),
            idle_regen=int(st.get("idle_regen", 10)),
            sleep_regen=int(st.get("sleep_regen", 10)),
            rest_regen=int(st.get("rest_regen", 20)),
            coef_base=float(st.get("coef_base", 0.2)),
            coef_divisor=float(st.get("coef_divisor", 125.0)),
        ),
        battle=BattleConfig(
            team_size=int(bt.get("team_size", 3)),
            turn_cap=int(bt.get("turn_cap", 40)),
            crit_chance=float(bt.get("crit_chance", 0.05)),
            crit_multiplier=float(bt.get("crit_multiplier", 1.5)),
            variance_min=float(bt.get("variance_min", 0.9)),
            variance_max=float(bt.get("variance_max", 1.1)),
            type_super_effective=float(bt.get("type_super_effective", 1.5)),
            type_neutral=float(bt.get("type_neutral", 1.0)),
            type_not_very_effective=float(bt.get("type_not_very_effective", 0.5)),
            focus_fire_multipliers=ff_tuple,
            shield_multiplier=float(bt.get("shield_multiplier", 0.5)),
            rest_dodge_base=float(bt.get("rest_dodge_base", 0.0)),
            rest_dodge_speed_factor=float(bt.get("rest_dodge_speed_factor", 0.006)),
            rest_dodge_min=float(bt.get("rest_dodge_min", 0.55)),
            rest_dodge_max=float(bt.get("rest_dodge_max", 1.0)),
        ),
        draft=DraftConfig(
            team_size=int(dr.get("team_size", 3)),
            num_players=int(dr.get("num_players", 5)),
            snake_order=tuple(
                int(x) for x in dr.get("snake_order", [0, 1, 2, 3, 4, 4, 3, 2, 1, 0, 0, 1, 2, 3, 4])
            ),
        ),
        tournament=TournamentConfig(
            win_points=float(tn.get("win_points", 1.0)),
            draw_points=float(tn.get("draw_points", 0.5)),
            loss_points=float(tn.get("loss_points", 0.0)),
        ),
        rewards=RewardConfig(
            hp_shaping_weight=float(rw.get("hp_shaping_weight", 5.0)),
            match_win=float(rw.get("match_win", 10.0)),
            match_loss=float(rw.get("match_loss", -10.0)),
            match_draw=float(rw.get("match_draw", 0.0)),
            tournament_win=float(rw.get("tournament_win", 25.0)),
            synergy_bonus=float(rw.get("synergy_bonus", 0.0)),
        ),
    )


def load_game_data(
    pokemon_path: Optional[Path] = None,
    config_path: Optional[Path] = None,
) -> GameData:
    poke_path = Path(pokemon_path) if pokemon_path else DEFAULT_DATA_DIR / "pokemon.json"
    config = load_config(config_path)

    with poke_path.open("r", encoding="utf-8") as f:
        raw = json.load(f)

    types = tuple(raw["types"])
    type_to_id = {name: idx for idx, name in enumerate(types)}
    type_chart = {
        t: {
            "super_effective": tuple(entry.get("super_effective", [])),
            "not_very_effective": tuple(entry.get("not_very_effective", [])),
        }
        for t, entry in raw["type_chart"].items()
    }
    if "type_matrix" in raw:
        type_matrix = tuple(tuple(float(v) for v in row) for row in raw["type_matrix"])
    else:
        type_matrix = tuple(
            tuple(
                config.battle.type_super_effective if dfn in type_chart[atk]["super_effective"]
                else (config.battle.type_not_very_effective if dfn in type_chart[atk]["not_very_effective"]
                      else config.battle.type_neutral)
                for dfn in types
            )
            for atk in types
        )

    pokemon_list: List[PokemonTemplate] = []
    for entry in raw["pokemon"]:
        moves = tuple(
            Move(
                slot=int(m["slot"]),
                id=str(m["id"]),
                name=str(m["name"]),
                type=str(m["type"]),
                category=str(m["category"]),
                target=str(m["target"]),
                base_damage=int(m.get("base_damage", 0)),
                heal_amount=int(m.get("heal_amount", 0)),
                stamina_cost=int(m["stamina_cost"]),
                cooldown=int(m.get("cooldown", 0)),
                effects=dict(m.get("effects", {})),
                description=str(m.get("description", "")),
            )
            for m in sorted(entry["moves"], key=lambda x: x["slot"])
        )
        if len(moves) != 3:
            raise ValueError(f"Pokemon {entry['name']} must have exactly 3 moves, got {len(moves)}")
        pokemon_list.append(
            PokemonTemplate(
                id=int(entry["id"]),
                slug=str(entry["slug"]),
                name=str(entry["name"]),
                type=str(entry["type"]),
                type_id=int(entry["type_id"]),
                hp=int(entry["hp"]),
                speed=int(entry["speed"]),
                role=str(entry.get("role", "")),
                provisional=bool(entry.get("provisional", False)),
                notes=str(entry.get("notes", "")),
                moves=(moves[0], moves[1], moves[2]),
            )
        )

    pokemon_tuple = tuple(sorted(pokemon_list, key=lambda p: p.id))
    return GameData(
        types=types,
        type_to_id=type_to_id,
        type_chart=type_chart,
        type_matrix=type_matrix,
        pokemon=pokemon_tuple,
        pokemon_by_id={p.id: p for p in pokemon_tuple},
        pokemon_by_slug={p.slug: p for p in pokemon_tuple},
        config=config,
    )

"""Data models for PokeDojo v3 (3v3, status effects, per-move types)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass(frozen=True)
class Move:
    slot: int
    id: str
    name: str
    type: str
    category: str  # "single_attack" | "aoe_attack" | "heal" | "shield" | "status"
    target: str    # "enemy" | "all_enemies" | "ally"
    base_damage: int
    heal_amount: int
    stamina_cost: int
    cooldown: int
    effects: Dict[str, Any] = field(default_factory=dict)
    description: str = ""

    @property
    def is_attack(self) -> bool:
        return self.category in ("single_attack", "aoe_attack")

    @property
    def is_aoe(self) -> bool:
        return self.category == "aoe_attack"

    @property
    def is_heal(self) -> bool:
        return self.category == "heal"

    @property
    def is_shield(self) -> bool:
        return self.category == "shield"

    @property
    def is_status(self) -> bool:
        return self.category == "status"

    @property
    def self_only(self) -> bool:
        return bool(self.effects.get("self_only", False))


@dataclass(frozen=True)
class PokemonTemplate:
    id: int
    slug: str
    name: str
    type: str
    type_id: int
    hp: int
    speed: int
    role: str
    provisional: bool
    notes: str
    moves: tuple[Move, Move, Move]


@dataclass
class BurnStatus:
    duration: int
    attack_multiplier: float
    dot_damage: int


@dataclass
class PoisonStatus:
    duration: int
    dot_damage: int


@dataclass
class ShieldStatus:
    duration: int
    damage_multiplier: float


@dataclass
class PokemonState:
    template: PokemonTemplate
    hp: int
    stamina: int
    cooldowns: List[int] = field(default_factory=lambda: [0, 0, 0])
    burn: Optional[BurnStatus] = None
    poison: Optional[PoisonStatus] = None
    sleep_turns: int = 0
    shield: Optional[ShieldStatus] = None

    @classmethod
    def from_template(cls, template: PokemonTemplate, start_stamina: int = 100) -> "PokemonState":
        return cls(
            template=template,
            hp=template.hp,
            stamina=start_stamina,
            cooldowns=[0, 0, 0],
            burn=None,
            poison=None,
            sleep_turns=0,
            shield=None,
        )

    @property
    def id(self) -> int:
        return self.template.id

    @property
    def name(self) -> str:
        return self.template.name

    @property
    def type(self) -> str:
        return self.template.type

    @property
    def type_id(self) -> int:
        return self.template.type_id

    @property
    def max_hp(self) -> int:
        return self.template.hp

    @property
    def speed(self) -> int:
        return self.template.speed

    @property
    def moves(self) -> tuple[Move, Move, Move]:
        return self.template.moves

    @property
    def alive(self) -> bool:
        return self.hp > 0

    @property
    def sleeping(self) -> bool:
        return self.sleep_turns > 0

    @property
    def hp_ratio(self) -> float:
        return self.hp / self.max_hp if self.max_hp > 0 else 0.0

    def clear_statuses(self) -> None:
        self.burn = None
        self.poison = None
        self.sleep_turns = 0
        self.shield = None

    def clone(self) -> "PokemonState":
        return PokemonState(
            template=self.template,
            hp=self.hp,
            stamina=self.stamina,
            cooldowns=list(self.cooldowns),
            burn=(
                BurnStatus(self.burn.duration, self.burn.attack_multiplier, self.burn.dot_damage)
                if self.burn
                else None
            ),
            poison=(
                PoisonStatus(self.poison.duration, self.poison.dot_damage)
                if self.poison
                else None
            ),
            sleep_turns=self.sleep_turns,
            shield=(
                ShieldStatus(self.shield.duration, self.shield.damage_multiplier)
                if self.shield
                else None
            ),
        )


@dataclass(frozen=True)
class Action:
    """Represents a single Pokemon's queued action (move/target or Rest/sleep-skip)."""

    is_rest: bool = False
    actor_slot: Optional[int] = None
    move_slot: Optional[int] = None
    target_slot: Optional[int] = None

    @classmethod
    def rest(cls, actor_slot: Optional[int] = None) -> "Action":
        return cls(is_rest=True, actor_slot=actor_slot)

    @classmethod
    def use_move(cls, actor_slot: int, move_slot: int, target_slot: int = 0) -> "Action":
        return cls(
            is_rest=False,
            actor_slot=actor_slot,
            move_slot=move_slot,
            target_slot=target_slot,
        )


@dataclass
class RoundEvent:
    kind: str  # "move" | "rest" | "sleep" | "wake" | "fizzle" | "burn_dot" | "poison_dot" | "status" | "ko" | "turn_cap"
    side: int  # 0, 1, or -1 for global
    message: str
    data: Dict[str, Any] = field(default_factory=dict)


@dataclass
class RoundResult:
    round_number: int
    events: List[RoundEvent]
    hp_removed_by_side: List[int]  # [hp removed from side 0, hp removed from side 1]
    healed_by_side: List[int]      # [hp healed on side 0, hp healed on side 1]
    done: bool
    winner: Optional[int]          # 0, 1, or None
    is_draw: bool

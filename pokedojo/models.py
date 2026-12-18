"""Data models for PokeDojo."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass(frozen=True)
class Move:
    slot: int
    id: str
    name: str
    type: str
    category: str  # "single_attack" | "aoe_attack" | "heal"
    target: str  # "enemy" | "all_enemies" | "ally"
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
class PokemonState:
    template: PokemonTemplate
    hp: int
    stamina: int
    cooldowns: List[int] = field(default_factory=lambda: [0, 0, 0])
    burn: Optional[BurnStatus] = None

    @classmethod
    def from_template(cls, template: PokemonTemplate, start_stamina: int = 100) -> "PokemonState":
        return cls(
            template=template,
            hp=template.hp,
            stamina=start_stamina,
            cooldowns=[0, 0, 0],
            burn=None,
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
    def hp_ratio(self) -> float:
        return self.hp / self.max_hp if self.max_hp > 0 else 0.0

    def clone(self) -> "PokemonState":
        return PokemonState(
            template=self.template,
            hp=self.hp,
            stamina=self.stamina,
            cooldowns=list(self.cooldowns),
            burn=(
                BurnStatus(
                    duration=self.burn.duration,
                    attack_multiplier=self.burn.attack_multiplier,
                    dot_damage=self.burn.dot_damage,
                )
                if self.burn
                else None
            ),
        )


@dataclass(frozen=True)
class Action:
    """Represents a battle action (either actor/move/target or team Rest)."""

    is_rest: bool = False
    actor_slot: Optional[int] = None
    move_slot: Optional[int] = None
    target_slot: Optional[int] = None

    @classmethod
    def rest(cls) -> "Action":
        return cls(is_rest=True)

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
    kind: str  # "move" | "rest" | "fizzle" | "burn_dot" | "ko" | "regen" | "turn_cap"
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
    winner: Optional[int]          # 0, 1, or None (draw or not done)
    is_draw: bool

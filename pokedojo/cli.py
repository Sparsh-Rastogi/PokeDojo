"""Terminal rendering helpers for PokeDojo v3 CLI."""

from __future__ import annotations

from typing import List, Sequence

from .battle import Battle
from .draft import DraftManager
from .models import PokemonState, RoundResult
from .tournament import MatchRecord, PlayerStanding


def hp_bar(current: int, maximum: int, width: int = 12) -> str:
    if maximum <= 0:
        return "-" * width
    ratio = max(0.0, min(1.0, current / maximum))
    filled = int(round(ratio * width))
    return "#" * filled + "." * (width - filled)


def format_pokemon_line(slot: int, poke: PokemonState) -> str:
    if not poke.alive:
        return f"  [{slot}] {poke.name:<11} ({poke.type:<8})  FAINTED"
    cds = ",".join(str(c) for c in poke.cooldowns)
    statuses = []
    if poke.burn:
        statuses.append(f"BRN({poke.burn.duration})")
    if poke.poison:
        statuses.append(f"PSN({poke.poison.duration})")
    if poke.sleeping:
        statuses.append(f"SLP({poke.sleep_turns})")
    if poke.shield:
        statuses.append("SHD")
    st_str = f" {' '.join(statuses)}" if statuses else ""
    bar = hp_bar(poke.hp, poke.max_hp)
    return (
        f"  [{slot}] {poke.name:<11} ({poke.type:<8}) "
        f"HP [{bar}] {poke.hp:3d}/{poke.max_hp:<3d} "
        f"STM {poke.stamina:3d} SPD {poke.speed:3d} CD[{cds}]{st_str}"
    )


def render_draft_board(draft: DraftManager, highlight_player: int = -1) -> None:
    print("\n" + "=" * 84)
    print(f"SNAKE DRAFT — Pick {draft.pick_index + 1}/{len(draft.snake_order)}")
    order_str = " -> ".join(
        f"[P{pid + 1}]" if idx == draft.pick_index else f"P{pid + 1}"
        for idx, pid in enumerate(draft.snake_order)
    )
    print(f"Order: {order_str}")
    print("-" * 84)
    print(f"{'ID':>2}  {'Name':<12} {'Type':<9} {'HP':>4} {'Spd':>4}  {'Moves'}")
    print("-" * 84)
    for p in draft.data.pokemon:
        if p.id in draft.picked_set:
            continue
        m_parts = []
        for m in p.moves:
            if m.is_heal:
                m_parts.append(f"{m.name}(+{m.heal_amount})")
            elif m.is_shield:
                m_parts.append(f"{m.name}(SHD)")
            elif m.is_status:
                m_parts.append(f"{m.name}(SLP)")
            elif m.is_aoe:
                m_parts.append(f"{m.name}({m.base_damage}*)")
            else:
                m_parts.append(f"{m.name}({m.base_damage})")
        print(f"{p.id:>2}  {p.name:<12} {p.type:<9} {p.hp:>4} {p.speed:>4}  {', '.join(m_parts)}")

    print("-" * 84)
    print("Current Rosters:")
    for pid, team in enumerate(draft.picks):
        marker = " <--" if pid == highlight_player else ""
        names = ", ".join(draft.data.get_pokemon(i).name for i in team) or "(empty)"
        print(f"  P{pid + 1}: {names}{marker}")


def render_battle_state(battle: Battle, perspective: int = 0) -> None:
    opp = 1 - perspective
    print("\n" + "=" * 84)
    print(f"ROUND {battle.round_number + 1}/{battle.cfg.battle.turn_cap}")
    print("OPPONENT TEAM:")
    for slot, poke in enumerate(battle.teams[opp]):
        print(format_pokemon_line(slot, poke))
    print("YOUR TEAM:")
    for slot, poke in enumerate(battle.teams[perspective]):
        print(format_pokemon_line(slot, poke))


def render_round_events(result: RoundResult) -> None:
    print(f"\n--- Round {result.round_number} Log ---")
    for ev in result.events:
        print(f"  * {ev.message}")


def render_match_summary(rec: MatchRecord, names: Sequence[str]) -> None:
    na = names[rec.player_a]
    nb = names[rec.player_b]
    outcome = "DRAW" if rec.is_draw else f"{names[rec.winner]} WINS"
    print(
        f"  {na:<20} vs {nb:<20} -> {outcome:<24} "
        f"({rec.rounds:2d}r | HP% {rec.hp_pct_a / 3 * 100:5.1f}% vs {rec.hp_pct_b / 3 * 100:5.1f}%)"
    )


def render_standings(standings: List[PlayerStanding], draft: DraftManager) -> None:
    print("\n" + "=" * 84)
    print("FINAL TOURNAMENT STANDINGS")
    print("-" * 84)
    print(f"{'#':>2}  {'Player':<22} {'Pts':>4} {'W-D-L':<7} {'HP%':>6}  Team")
    print("-" * 84)
    for s in standings:
        team_names = ", ".join(draft.data.get_pokemon(i).name for i in s.team_ids)
        wdl = f"{s.wins}-{s.draws}-{s.losses}"
        print(
            f"{s.rank:>2}  {s.name:<22} {s.points:>4.1f} {wdl:<7} {s.total_hp_pct / 3 * 100:>5.1f}%  {team_names}"
        )
    print("=" * 84)
    print(f"CHAMPION: {standings[0].name}!")

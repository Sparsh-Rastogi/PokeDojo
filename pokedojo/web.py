"""Minimal zero-dependency local HTTP server and JSON API for PokeDojo v3 (3v3)."""

from __future__ import annotations

import json
import mimetypes
import random
import threading
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlparse

from .actions import REST_ACTION_INDEX, decode_slot_action, legal_indices
from .agents import HeuristicBot, RLAgent, RandomAgent
from .agents.bitconjurer_agent import BitConjurerAgent
from .battle import Battle
from .config import GameData, load_game_data
from .draft import DraftManager
from .engine import collect_team_actions
from .models import PokemonState
from .tournament import Tournament

ROOT_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT_DIR / "models"
INDEX_HTML_PATH = ROOT_DIR / "web" / "index.html"
WEB_DIST_DIR = ROOT_DIR / "web" / "dist"


def _find_model(tier: str) -> Optional[Path]:
    zip_path = MODELS_DIR / f"ppo_{tier}.zip"
    if zip_path.exists():
        try:
            import sb3_contrib  # noqa: F401
            return zip_path
        except ImportError:
            pass
    json_path = MODELS_DIR / f"rl_{tier}.json"
    if json_path.exists():
        return json_path
    return None


def _build_opponent(tier: str):
    if tier == "random":
        return RandomAgent("Random Bot")
    if tier == "heuristic":
        return HeuristicBot("Heuristic Bot")
    if tier == "low":
        return RLAgent("RL-Low", _find_model("low"))
    if tier == "medium":
        return RLAgent("RL-Medium", _find_model("medium"))
    if tier == "large":
        return RLAgent("RL-Large", _find_model("large"))
    if tier == "bitconjurer":
        return BitConjurerAgent("RL-BitConjurer", MODELS_DIR / "rl_bitconjurer.pt", deterministic=False)
    raise ValueError(f"Unknown opponent tier: {tier}")


def _serialize_pokemon_state(p: PokemonState, data: GameData) -> Dict[str, Any]:
    return {
        "id": p.id,
        "name": p.name,
        "type": p.type,
        "hp": p.hp,
        "max_hp": p.max_hp,
        "hp_pct": round(p.hp_ratio * 100, 1),
        "stamina": p.stamina,
        "max_stamina": data.config.stamina.max,
        "speed": p.speed,
        "alive": p.alive,
        "sleeping": p.sleeping,
        "sleep_turns": p.sleep_turns,
        "cooldowns": list(p.cooldowns),
        "burn": {"duration": p.burn.duration, "dot": p.burn.dot_damage} if p.burn else None,
        "poison": {"duration": p.poison.duration, "dot": p.poison.dot_damage} if p.poison else None,
        "shield": {"duration": p.shield.duration} if p.shield else None,
        "moves": [
            {
                "slot": m.slot,
                "name": m.name,
                "type": m.type,
                "category": m.category,
                "target": m.target,
                "base_damage": m.base_damage,
                "heal_amount": m.heal_amount,
                "stamina_cost": m.stamina_cost,
                "cooldown": m.cooldown,
                "effects": m.effects,
                "description": m.description,
            }
            for m in p.moves
        ],
    }


def _serialize_catalog(data: GameData) -> List[Dict[str, Any]]:
    return [
        {
            "id": p.id,
            "name": p.name,
            "type": p.type,
            "hp": p.hp,
            "speed": p.speed,
            "role": p.role,
            "notes": p.notes,
            "super_effective_vs": list(data.type_chart[p.type]["super_effective"]),
            "weak_to": data.weaknesses_of(p.type),
            "moves": [
                {
                    "slot": m.slot,
                    "name": m.name,
                    "type": m.type,
                    "category": m.category,
                    "base_damage": m.base_damage,
                    "heal_amount": m.heal_amount,
                    "stamina_cost": m.stamina_cost,
                    "cooldown": m.cooldown,
                    "effects": m.effects,
                    "description": m.description,
                }
                for m in p.moves
            ],
        }
        for p in data.pokemon
    ]


class WebGameSession:
    """In-memory state controller for the local 3v3 HTML frontend."""

    def __init__(self, data: Optional[GameData] = None) -> None:
        self.data = data if data is not None else load_game_data()
        self.lock = threading.Lock()
        self.rng = random.Random()
        self.screen = "menu"
        self.mode = "tournament"
        self.players: List[Any] = []
        self.player_names: List[str] = []
        self.draft: Optional[DraftManager] = None
        self.tournament: Optional[Tournament] = None
        self.battle: Optional[Battle] = None
        self.battle_log: List[Dict[str, Any]] = []
        self.human_side: int = 0
        self.current_match_pair: Optional[Tuple[int, int]] = None
        self.current_opp_name: str = ""
        self.battle_outcome: Optional[Dict[str, Any]] = None

    def reset_to_menu(self) -> Dict[str, Any]:
        with self.lock:
            self.screen = "menu"
            self.draft = None
            self.tournament = None
            self.battle = None
            self.battle_log = []
            self.battle_outcome = None
            self.current_match_pair = None
            return self._serialize_locked()

    def start_new(self, mode: str, opponent: str = "heuristic", seed: Optional[int] = None) -> Dict[str, Any]:
        with self.lock:
            self.rng = random.Random(seed)
            self.mode = "quick" if mode == "quick" else "tournament"
            self.battle = None
            self.battle_log = []
            self.battle_outcome = None
            self.tournament = None
            self.current_match_pair = None

            if self.mode == "quick":
                opp = _build_opponent(opponent)
                self.players = [None, opp]
                self.player_names = ["You", opp.name]
                self.draft = DraftManager(self.data, snake_order=(0, 1, 1, 0, 0, 1), num_players=2)
            else:
                self.players = [
                    None,
                    HeuristicBot("Heuristic Bot"),
                    RLAgent("RL-Low (P3)", _find_model("low")),
                    RLAgent("RL-Medium (P4)", _find_model("medium")),
                    RLAgent("RL-Large (P5)", _find_model("large")),
                ]
                self.player_names = ["You (P1)", "Heuristic Bot", "RL-Low (P3)", "RL-Medium (P4)", "RL-Large (P5)"]
                self.draft = DraftManager(self.data)

            self.screen = "draft"
            self._advance_ai_draft_locked()
            return self._serialize_locked()

    def draft_pick(self, pokemon_id: int) -> Dict[str, Any]:
        with self.lock:
            if self.screen != "draft" or self.draft is None or self.draft.done:
                raise ValueError("Not currently in draft phase.")
            if self.draft.current_player != 0:
                raise ValueError("It is not your turn to draft.")
            self.draft.make_pick(int(pokemon_id))
            self._advance_ai_draft_locked()
            return self._serialize_locked()

    def _advance_ai_draft_locked(self) -> None:
        assert self.draft is not None
        while not self.draft.done and self.draft.current_player != 0:
            pid = self.draft.current_player
            choice = self.players[pid].select_draft_pick(self.draft, pid, self.draft.action_mask(), self.rng)
            self.draft.make_pick(choice)

        if self.draft.done:
            if self.mode == "quick":
                self._start_battle_locked(0, 1)
            else:
                self.tournament = Tournament(self.data, self.player_names, self.draft.get_all_teams(), rng=self.rng)
                self._advance_tournament_locked()

    def _start_battle_locked(self, pa: int, pb: int) -> None:
        assert self.draft is not None
        self.current_match_pair = (pa, pb)
        self.human_side = 0 if pa == 0 else 1
        opp_id = pb if pa == 0 else pa
        self.current_opp_name = self.player_names[opp_id]
        self.battle = Battle.from_ids(self.data, self.draft.picks[pa], self.draft.picks[pb], rng=self.rng)
        self.battle_log = []
        self.battle_outcome = None
        self.screen = "battle"

    def _advance_tournament_locked(self) -> None:
        assert self.tournament is not None and self.draft is not None
        teams = self.draft.get_all_teams()
        while len(self.tournament.records) < len(self.tournament.schedule):
            pa, pb = self.tournament.schedule[len(self.tournament.records)]
            if pa == 0 or pb == 0:
                self._start_battle_locked(pa, pb)
                return
            b = Battle.from_ids(self.data, teams[pa], teams[pb], rng=self.rng)
            while not b.done:
                q0 = collect_team_actions(b, 0, self.players[pa], self.rng)
                q1 = collect_team_actions(b, 1, self.players[pb], self.rng)
                b.step_round(q0, q1)
            self.tournament.record_match(
                pa, pb, b.winner, b.is_draw,
                b.round_number, b.team_hp_pct_sum(0), b.team_hp_pct_sum(1)
            )
        self.battle = None
        self.screen = "standings"

    def battle_round(self, action_indices: List[int]) -> Dict[str, Any]:
        with self.lock:
            if self.screen != "battle" or self.battle is None or self.battle.done:
                raise ValueError("No active battle round awaiting input.")
            if len(action_indices) != self.battle.team_size:
                raise ValueError(f"Expected {self.battle.team_size} queued actions.")

            side = self.human_side
            opp_side = 1 - side
            opp_id = self.current_match_pair[1] if side == 0 else self.current_match_pair[0]
            human_acts = [decode_slot_action(int(idx), slot) for slot, idx in enumerate(action_indices)]
            opp_acts = collect_team_actions(self.battle, opp_side, self.players[opp_id], self.rng)

            res = self.battle.step_round(human_acts, opp_acts) if side == 0 else self.battle.step_round(opp_acts, human_acts)
            self.battle_log.append({
                "round": res.round_number,
                "events": [{"kind": ev.kind, "side": ev.side, "message": ev.message, "data": ev.data or {}} for ev in res.events],
            })

            if res.done:
                if res.is_draw:
                    outcome_label, human_won = "Draw!", None
                elif res.winner == side:
                    outcome_label, human_won = "Victory!", True
                else:
                    outcome_label, human_won = f"{self.current_opp_name} Wins!", False

                self.battle_outcome = {
                    "label": outcome_label,
                    "is_draw": res.is_draw,
                    "human_won": human_won,
                    "rounds": res.round_number,
                    "own_hp_pct": round(self.battle.team_hp_pct(side) * 100, 1),
                    "opp_hp_pct": round(self.battle.team_hp_pct(opp_side) * 100, 1),
                }
                if self.mode == "tournament" and self.tournament is not None and self.current_match_pair is not None:
                    pa, pb = self.current_match_pair
                    self.tournament.record_match(
                        pa, pb, res.winner, res.is_draw,
                        res.round_number,
                        self.battle.team_hp_pct_sum(0),
                        self.battle.team_hp_pct_sum(1),
                    )
            return self._serialize_locked()

    def tournament_next(self) -> Dict[str, Any]:
        with self.lock:
            if self.mode != "tournament" or self.tournament is None:
                raise ValueError("Not in a tournament.")
            if self.battle is not None and not self.battle.done:
                raise ValueError("Finish the current battle first.")
            self._advance_tournament_locked()
            return self._serialize_locked()

    def get_state(self) -> Dict[str, Any]:
        with self.lock:
            return self._serialize_locked()

    def _serialize_locked(self) -> Dict[str, Any]:
        models_status = {}
        for tier in ("low", "medium", "large"):
            p = _find_model(tier)
            if p is None:
                models_status[tier] = "missing"
            else:
                models_status[tier] = RLAgent(tier, p).backend
        bc_path = MODELS_DIR / "rl_bitconjurer.pt"
        models_status["bitconjurer"] = "hier_ppo_v6" if bc_path.exists() else "missing"

        payload: Dict[str, Any] = {
            "screen": self.screen,
            "mode": self.mode,
            "type_chart": self.data.type_chart,
            "catalog": _serialize_catalog(self.data),
            "player_names": list(self.player_names),
            "config": {
                "team_size": self.data.config.battle.team_size,
                "turn_cap": self.data.config.battle.turn_cap,
                "max_stamina": self.data.config.stamina.max,
                "acting_regen": self.data.config.stamina.acting_regen,
                "sleep_regen": self.data.config.stamina.sleep_regen,
                "rest_regen": self.data.config.stamina.rest_regen,
                "coef_base": self.data.config.stamina.coef_base,
                "coef_divisor": self.data.config.stamina.coef_divisor,
                "shield_multiplier": self.data.config.battle.shield_multiplier,
            },
            "models": models_status,
        }

        if self.draft is not None:
            payload["draft"] = {
                "pick_index": self.draft.pick_index,
                "total_picks": len(self.draft.snake_order),
                "snake_order": list(self.draft.snake_order),
                "current_player": self.draft.current_player,
                "picked_by": {str(pid): player_id for player_id, pid in self.draft.pick_history},
                "picks": [list(t) for t in self.draft.picks],
                "available_ids": self.draft.available_ids,
                "done": self.draft.done,
            }

        if self.battle is not None:
            side = self.human_side
            opp_side = 1 - side
            own_team = self.battle.teams[side]
            opp_team = self.battle.teams[opp_side]
            slot_actions = []
            if not self.battle.done:
                for slot in range(self.battle.team_size):
                    mask = self.battle.slot_action_mask(side, slot)
                    actor = own_team[slot]
                    acts = []
                    for idx in legal_indices(mask):
                        if idx == REST_ACTION_INDEX:
                            acts.append({"action_index": idx, "is_rest": True, "target_name": "", "type_mod": None})
                        else:
                            act = decode_slot_action(idx, slot)
                            move = actor.moves[act.move_slot]
                            type_mod = None
                            if move.is_aoe:
                                tgt_name = "All enemies"
                            elif move.is_heal or move.is_shield:
                                ally = own_team[act.target_slot]
                                tgt_name = f"{ally.name} (self)" if act.target_slot == slot else ally.name
                            elif move.is_status:
                                tgt_name = opp_team[act.target_slot].name
                            else:
                                enemy = opp_team[act.target_slot]
                                tgt_name = enemy.name
                                type_mod = self.data.type_modifier(move.type, enemy.type)
                            acts.append({
                                "action_index": idx,
                                "is_rest": False,
                                "move_slot": act.move_slot,
                                "target_slot": act.target_slot,
                                "target_name": tgt_name,
                                "type_mod": type_mod,
                            })
                    slot_actions.append(acts)

            payload["battle"] = {
                "round_number": self.battle.round_number,
                "turn_cap": self.data.config.battle.turn_cap,
                "opponent_name": self.current_opp_name,
                "own_team": [_serialize_pokemon_state(p, self.data) for p in own_team],
                "opp_team": [_serialize_pokemon_state(p, self.data) for p in opp_team],
                "slot_actions": slot_actions,
                "log": list(self.battle_log),
                "done": self.battle.done,
                "outcome": self.battle_outcome,
            }

        if self.tournament is not None:
            standings = self.tournament.standings()
            payload["tournament"] = {
                "matches_played": len(self.tournament.records),
                "total_matches": len(self.tournament.schedule),
                "done": self.tournament.done,
                "records": [
                    {
                        "name_a": self.player_names[r.player_a],
                        "name_b": self.player_names[r.player_b],
                        "winner_name": "Draw" if r.is_draw else self.player_names[r.winner],
                        "rounds": r.rounds,
                        "hp_pct_a": round(r.hp_pct_a / 3 * 100, 1),
                        "hp_pct_b": round(r.hp_pct_b / 3 * 100, 1),
                    }
                    for r in self.tournament.records
                ],
                "standings": [
                    {
                        "rank": s.rank,
                        "player_id": s.player_id,
                        "name": s.name,
                        "points": s.points,
                        "wins": s.wins,
                        "draws": s.draws,
                        "losses": s.losses,
                        "hp_pct": round(s.total_hp_pct / 3 * 100, 1),
                        "team": [self.data.get_pokemon(pid).name for pid in s.team_ids],
                    }
                    for s in standings
                ],
            }
        return payload


def create_server(host: str = "127.0.0.1", port: int = 8000) -> ThreadingHTTPServer:
    session = WebGameSession()
    dist_root = WEB_DIST_DIR.resolve()
    use_dist = (dist_root / "index.html").exists()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            pass

        def _send_json(self, data: Dict[str, Any], status: int = HTTPStatus.OK) -> None:
            raw = json.dumps(data).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(raw)

        def _send_file(self, path: Path, content_type: Optional[str] = None) -> None:
            raw = path.read_bytes()
            ctype = content_type or mimetypes.guess_type(str(path))[0] or "application/octet-stream"
            if ctype.startswith("text/") or ctype in ("application/javascript", "application/json"):
                ctype = f"{ctype}; charset=utf-8"
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(raw)

        def _read_json(self) -> Dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0"))
            return json.loads(self.rfile.read(length).decode("utf-8")) if length else {}

        def do_GET(self) -> None:
            req_path = urlparse(self.path).path
            if req_path == "/api/state":
                self._send_json(session.get_state())
                return
            if req_path in ("/", "/index.html"):
                target = (dist_root / "index.html") if use_dist else INDEX_HTML_PATH
                self._send_file(target, "text/html")
                return
            if use_dist:
                candidate = (dist_root / req_path.lstrip("/")).resolve()
                if str(candidate).startswith(str(dist_root)) and candidate.is_file():
                    self._send_file(candidate)
                    return
            self._send_json({"error": "Not found"}, status=HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:
            try:
                body = self._read_json()
                if self.path == "/api/new":
                    self._send_json(session.start_new(str(body.get("mode", "tournament")), str(body.get("opponent", "heuristic")), body.get("seed")))
                elif self.path == "/api/draft":
                    self._send_json(session.draft_pick(int(body["pokemon_id"])))
                elif self.path == "/api/battle/round":
                    self._send_json(session.battle_round(list(body["actions"])))
                elif self.path == "/api/tournament/next":
                    self._send_json(session.tournament_next())
                elif self.path == "/api/reset":
                    self._send_json(session.reset_to_menu())
                else:
                    self._send_json({"error": "Not found"}, status=HTTPStatus.NOT_FOUND)
            except (KeyError, ValueError, RuntimeError) as exc:
                self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)

    return ThreadingHTTPServer((host, port), Handler)


def serve(host: str = "127.0.0.1", port: int = 8000, open_browser: bool = True) -> None:
    server = create_server(host=host, port=port)
    url = f"http://{host}:{port}"
    print(f"PokeDojo web UI running at {url}  (Press Ctrl+C to stop)")
    if open_browser:
        threading.Timer(0.4, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        server.server_close()

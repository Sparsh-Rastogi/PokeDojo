/* PokeDojo browser engine (exact port of pokedojo/ Python package).
 * Works in both browsers (window.PokeDojo) and Node.js (module.exports).
 */
(function (root, factory) {
  if (typeof module === "object" && module.exports) {
    module.exports = factory();
  } else {
    root.PokeDojo = factory();
  }
})(typeof self !== "undefined" ? self : this, function () {
  "use strict";

  const DRAFT_ACTION_COUNT = 14;
  const BATTLE_ACTION_OFFSET = 14;
  const REST_ACTION_INDEX = 26;
  const TOTAL_ACTION_COUNT = 27;
  const DRAFT_FEAT_DIM = 43;
  const BATTLE_FEAT_DIM = 42;
  const BATTLE_ACT_COUNT = TOTAL_ACTION_COUNT - BATTLE_ACTION_OFFSET; // 13
  const OBS_DIM = 86;

  // --- Data helpers ---
  function buildGameData(pokemonJson, configJson) {
    const types = pokemonJson.types.slice();
    const typeChart = pokemonJson.type_chart;
    const pokemon = pokemonJson.pokemon
      .slice()
      .sort((a, b) => a.id - b.id)
      .map((p) => ({
        ...p,
        moves: p.moves
          .slice()
          .sort((a, b) => a.slot - b.slot)
          .map((m) => ({
            ...m,
            base_damage: m.base_damage || 0,
            heal_amount: m.heal_amount || 0,
            cooldown: m.cooldown || 0,
            effects: m.effects || {},
            isAttack: m.category === "single_attack" || m.category === "aoe_attack",
            isAoE: m.category === "aoe_attack",
            isHeal: m.category === "heal",
            selfOnly: Boolean(m.effects && m.effects.self_only),
          })),
      }));

    const pokemonById = {};
    for (const p of pokemon) pokemonById[p.id] = p;

    const cfg = {
      stamina: {
        max: 100, start: 100, acting_regen: 5, idle_regen: 20, rest_regen: 20,
        coef_base: 0.5, coef_divisor: 200.0, ...(configJson.stamina || {}),
      },
      battle: {
        turn_cap: 30, crit_chance: 0.05, crit_multiplier: 1.5,
        variance_min: 0.9, variance_max: 1.1,
        type_super_effective: 1.5, type_neutral: 1.0, type_not_very_effective: 0.5,
        ...(configJson.battle || {}),
      },
      draft: {
        team_size: 2, num_players: 5,
        snake_order: [0, 1, 2, 3, 4, 4, 3, 2, 1, 0],
        ...(configJson.draft || {}),
      },
      tournament: {
        win_points: 1.0, draw_points: 0.5, loss_points: 0.0,
        ...(configJson.tournament || {}),
      },
    };

    return {
      types,
      typeChart,
      pokemon,
      pokemonById,
      poolSize: pokemon.length,
      config: cfg,
      typeModifier(atkType, defType) {
        const entry = typeChart[atkType];
        if (!entry) return cfg.battle.type_neutral;
        if (entry.super_effective.includes(defType)) return cfg.battle.type_super_effective;
        if (entry.not_very_effective.includes(defType)) return cfg.battle.type_not_very_effective;
        return cfg.battle.type_neutral;
      },
      weaknessesOf(defType) {
        return Object.keys(typeChart).filter((atk) =>
          typeChart[atk].super_effective.includes(defType)
        );
      },
      getPokemon(id) {
        return pokemonById[id];
      },
    };
  }

  // --- Action encoding & masking ---
  function encodeBattleAction(act) {
    if (act.isRest) return REST_ACTION_INDEX;
    return BATTLE_ACTION_OFFSET + act.actorSlot * 6 + act.moveSlot * 2 + act.targetSlot;
  }

  function decodeBattleAction(idx) {
    if (idx === REST_ACTION_INDEX) {
      return { isRest: true, actorSlot: null, moveSlot: null, targetSlot: null };
    }
    const off = idx - BATTLE_ACTION_OFFSET;
    const actorSlot = Math.floor(off / 6);
    const rem = off % 6;
    return {
      isRest: false,
      actorSlot,
      moveSlot: Math.floor(rem / 2),
      targetSlot: rem % 2,
    };
  }

  function computeDraftMask(availableIds, poolSize = DRAFT_ACTION_COUNT) {
    const mask = new Array(TOTAL_ACTION_COUNT).fill(false);
    for (const id of availableIds) {
      if (id >= 0 && id < poolSize) mask[id] = true;
    }
    return mask;
  }

  function computeBattleMask(ownTeam, oppTeam) {
    const mask = new Array(TOTAL_ACTION_COUNT).fill(false);
    const oppAnyAlive = oppTeam.some((p) => p.hp > 0);
    for (let actorSlot = 0; actorSlot < ownTeam.length; actorSlot++) {
      const actor = ownTeam[actorSlot];
      if (actor.hp <= 0) continue;
      for (let moveSlot = 0; moveSlot < actor.moves.length; moveSlot++) {
        const move = actor.moves[moveSlot];
        if (actor.cooldowns[moveSlot] > 0) continue;
        if (actor.stamina < move.stamina_cost) continue;
        if (move.isAoE) {
          if (oppAnyAlive) mask[BATTLE_ACTION_OFFSET + actorSlot * 6 + moveSlot * 2] = true;
        } else if (move.isHeal) {
          for (let tgt = 0; tgt < ownTeam.length; tgt++) {
            if (ownTeam[tgt].hp <= 0) continue;
            if (move.selfOnly && tgt !== actorSlot) continue;
            mask[BATTLE_ACTION_OFFSET + actorSlot * 6 + moveSlot * 2 + tgt] = true;
          }
        } else {
          for (let tgt = 0; tgt < oppTeam.length; tgt++) {
            if (oppTeam[tgt].hp <= 0) continue;
            mask[BATTLE_ACTION_OFFSET + actorSlot * 6 + moveSlot * 2 + tgt] = true;
          }
        }
      }
    }
    mask[REST_ACTION_INDEX] = true;
    return mask;
  }

  function legalIndices(mask) {
    const out = [];
    for (let i = 0; i < mask.length; i++) if (mask[i]) out.push(i);
    return out;
  }

  // --- DraftManager ---
  class DraftManager {
    constructor(data, snakeOrder = null, numPlayers = null) {
      this.data = data;
      this.snakeOrder = snakeOrder ? snakeOrder.slice() : data.config.draft.snake_order.slice();
      this.numPlayers = numPlayers !== null ? numPlayers : data.config.draft.num_players;
      this.reset();
    }
    reset() {
      this.pickIndex = 0;
      this.pickedSet = new Set();
      this.picks = Array.from({ length: this.numPlayers }, () => []);
      this.pickHistory = [];
    }
    get done() {
      return this.pickIndex >= this.snakeOrder.length;
    }
    get currentPlayer() {
      return this.done ? null : this.snakeOrder[this.pickIndex];
    }
    get availableIds() {
      return this.data.pokemon.map((p) => p.id).filter((id) => !this.pickedSet.has(id));
    }
    actionMask() {
      if (this.done) return new Array(TOTAL_ACTION_COUNT).fill(false);
      return computeDraftMask(this.availableIds, this.data.poolSize);
    }
    makePick(pokemonId) {
      if (this.done) throw new Error("Draft is already complete.");
      if (!this.data.pokemonById[pokemonId]) throw new Error(`Unknown pokemon_id: ${pokemonId}`);
      if (this.pickedSet.has(pokemonId)) throw new Error(`Pokemon ${pokemonId} already drafted.`);
      const playerId = this.snakeOrder[this.pickIndex];
      this.picks[playerId].push(pokemonId);
      this.pickedSet.add(pokemonId);
      this.pickHistory.push([playerId, pokemonId]);
      this.pickIndex += 1;
      return playerId;
    }
    getAllTeams() {
      return this.picks.map((t) => t.slice());
    }
  }

  // --- Battle ---
  function createPokemonState(template, startStamina) {
    return {
      template,
      id: template.id,
      name: template.name,
      type: template.type,
      type_id: template.type_id,
      hp: template.hp,
      max_hp: template.hp,
      stamina: startStamina,
      speed: template.speed,
      moves: template.moves,
      cooldowns: [0, 0, 0],
      burn: null,
    };
  }

  class Battle {
    constructor(data, team0Ids, team1Ids, rng = Math.random) {
      this.data = data;
      this.cfg = data.config;
      this.rng = rng;
      const startSt = this.cfg.stamina.start;
      this.teams = [
        team0Ids.map((id) => createPokemonState(data.getPokemon(id), startSt)),
        team1Ids.map((id) => createPokemonState(data.getPokemon(id), startSt)),
      ];
      this.roundNumber = 0;
      this.done = false;
      this.winner = null;
      this.isDraw = false;
    }
    actionMask(side) {
      if (this.done) return new Array(TOTAL_ACTION_COUNT).fill(false);
      return computeBattleMask(this.teams[side], this.teams[1 - side]);
    }
    teamHpPctSum(side) {
      return this.teams[side].reduce((acc, p) => acc + (p.max_hp > 0 ? p.hp / p.max_hp : 0), 0);
    }
    teamHpPct(side) {
      return this.teamHpPctSum(side) / this.teams[side].length;
    }
    _sideAlive(side) {
      return this.teams[side].some((p) => p.hp > 0);
    }
    step(action0, action1) {
      if (this.done) throw new Error("Battle is already finished.");
      const act0 = typeof action0 === "number" ? decodeBattleAction(action0) : action0;
      const act1 = typeof action1 === "number" ? decodeBattleAction(action1) : action1;
      const mask0 = this.actionMask(0);
      const mask1 = this.actionMask(1);
      if (!mask0[encodeBattleAction(act0)]) throw new Error("Illegal action for side 0");
      if (!mask1[encodeBattleAction(act1)]) throw new Error("Illegal action for side 1");

      this.roundNumber += 1;
      const events = [];
      const rested = [act0.isRest, act1.isRest];
      const actedSlot = [null, null];

      const entries = [[0, act0], [1, act1]];
      const moveEntries = entries.filter(([, a]) => !a.isRest);
      const restEntries = entries.filter(([, a]) => a.isRest);

      if (moveEntries.length === 2) {
        const spd0 = this.teams[0][moveEntries[0][1].actorSlot].speed;
        const spd1 = this.teams[1][moveEntries[1][1].actorSlot].speed;
        if (spd1 > spd0 || (spd0 === spd1 && this.rng() < 0.5)) {
          moveEntries.reverse();
        }
      }

      for (const [side, act] of moveEntries) {
        const actor = this.teams[side][act.actorSlot];
        if (actor.hp <= 0) {
          events.push({ kind: "fizzle", side, message: `${actor.name} fainted before it could act!` });
          continue;
        }
        actedSlot[side] = act.actorSlot;
        const move = actor.moves[act.moveSlot];
        actor.stamina = Math.max(0, actor.stamina - move.stamina_cost);
        if (move.cooldown > 0) actor.cooldowns[act.moveSlot] = move.cooldown + 1;

        if (move.isHeal) {
          this._resolveHeal(side, actor, move, act.targetSlot, events);
        } else {
          this._resolveAttack(side, actor, move, act.targetSlot, events);
        }
      }

      for (const [side] of restEntries) {
        events.push({
          kind: "rest",
          side,
          message: `Team ${side + 1} rested (+${this.cfg.stamina.rest_regen} stamina to active Pokemon).`,
        });
      }

      // End-of-round burn DoT
      for (const side of [0, 1]) {
        for (const poke of this.teams[side]) {
          if (poke.hp > 0 && poke.burn !== null) {
            const dot = Math.min(poke.hp, poke.burn.dot_damage);
            poke.hp -= dot;
            events.push({ kind: "burn_dot", side, message: `${poke.name} took ${dot} burn damage.` });
            if (poke.hp <= 0) {
              poke.burn = null;
              events.push({ kind: "ko", side, message: `${poke.name} fainted from burn!` });
            } else {
              poke.burn.duration -= 1;
              if (poke.burn.duration <= 0) poke.burn = null;
            }
          }
        }
      }

      // End-of-round stamina regen & cooldown tick
      const stCfg = this.cfg.stamina;
      for (const side of [0, 1]) {
        for (let slot = 0; slot < this.teams[side].length; slot++) {
          const poke = this.teams[side][slot];
          if (poke.hp <= 0) continue;
          let regen;
          if (rested[side]) regen = stCfg.rest_regen;
          else if (actedSlot[side] === slot) regen = stCfg.acting_regen;
          else regen = stCfg.idle_regen;
          poke.stamina = Math.min(stCfg.max, poke.stamina + regen);
          for (let m = 0; m < 3; m++) {
            if (poke.cooldowns[m] > 0) poke.cooldowns[m] -= 1;
          }
        }
      }

      // Win / Draw / Turn cap check
      const alive0 = this._sideAlive(0);
      const alive1 = this._sideAlive(1);
      if (!alive0 && !alive1) {
        this.done = true; this.isDraw = true; this.winner = null;
      } else if (!alive0) {
        this.done = true; this.winner = 1;
      } else if (!alive1) {
        this.done = true; this.winner = 0;
      } else if (this.roundNumber >= this.cfg.battle.turn_cap) {
        this.done = true;
        const pct0 = this.teamHpPctSum(0);
        const pct1 = this.teamHpPctSum(1);
        if (Math.abs(pct0 - pct1) <= 1e-9) {
          this.isDraw = true; this.winner = null;
          events.push({ kind: "turn_cap", side: -1, message: `Turn cap (${this.cfg.battle.turn_cap}) reached — Draw! (${(pct0 * 50).toFixed(1)}% vs ${(pct1 * 50).toFixed(1)}%)` });
        } else if (pct0 > pct1) {
          this.winner = 0;
          events.push({ kind: "turn_cap", side: -1, message: `Turn cap (${this.cfg.battle.turn_cap}) reached — Team 1 wins on HP%! (${(pct0 * 50).toFixed(1)}% vs ${(pct1 * 50).toFixed(1)}%)` });
        } else {
          this.winner = 1;
          events.push({ kind: "turn_cap", side: -1, message: `Turn cap (${this.cfg.battle.turn_cap}) reached — Team 2 wins on HP%! (${(pct1 * 50).toFixed(1)}% vs ${(pct0 * 50).toFixed(1)}%)` });
        }
      }

      return {
        round_number: this.roundNumber,
        events,
        done: this.done,
        winner: this.winner,
        is_draw: this.isDraw,
      };
    }

    _resolveHeal(side, actor, move, targetSlot, events) {
      const ally = this.teams[side][targetSlot];
      if (ally.hp <= 0) {
        events.push({ kind: "fizzle", side, message: `${actor.name}'s ${move.name} had no living target.` });
        return;
      }
      const gain = Math.min(ally.max_hp - ally.hp, move.heal_amount);
      ally.hp += gain;
      events.push({ kind: "move", side, message: `${actor.name} used ${move.name} on ${ally.name} (+${gain} HP).` });
    }

    _resolveAttack(side, actor, move, targetSlot, events) {
      const opp = 1 - side;
      const targets = move.isAoE
        ? this.teams[opp].filter((p) => p.hp > 0)
        : [this.teams[opp][targetSlot]];
      if (!targets.length || !targets.some((t) => t.hp > 0)) {
        events.push({ kind: "fizzle", side, message: `${actor.name}'s ${move.name} had no living target.` });
        return;
      }

      const preStamina = actor.stamina + move.stamina_cost;
      const stCfg = this.cfg.stamina;
      const btCfg = this.cfg.battle;
      const staminaCoef = stCfg.coef_base + preStamina / stCfg.coef_divisor;
      const burnMult = actor.burn !== null ? actor.burn.attack_multiplier : 1.0;

      let totalRemoved = 0;
      for (const target of targets) {
        if (target.hp <= 0) continue;
        const typeMod = this.data.typeModifier(move.type, target.type);
        const isCrit = this.rng() < btCfg.crit_chance;
        const critMod = isCrit ? btCfg.crit_multiplier : 1.0;
        const variance = btCfg.variance_min + this.rng() * (btCfg.variance_max - btCfg.variance_min);
        const raw = move.base_damage * typeMod * critMod * variance * burnMult * staminaCoef;
        const dmg = Math.max(1, Math.round(raw));
        const removed = Math.min(target.hp, dmg);
        target.hp -= removed;
        totalRemoved += removed;

        const tags = [];
        if (typeMod > 1.01) tags.push("super effective");
        else if (typeMod < 0.99) tags.push("not very effective");
        if (isCrit) tags.push("CRIT");
        const tagStr = tags.length ? ` (${tags.join(", ")})` : "";
        events.push({ kind: "move", side, message: `${actor.name} used ${move.name} on ${target.name} for ${removed} dmg${tagStr}.` });

        if (target.hp <= 0) {
          target.burn = null;
          events.push({ kind: "ko", side: opp, message: `${target.name} fainted!` });
        } else if (move.effects && move.effects.burn) {
          const b = move.effects.burn;
          target.burn = {
            duration: b.duration,
            attack_multiplier: b.attack_multiplier,
            dot_damage: b.dot_damage,
          };
          events.push({ kind: "status", side: opp, message: `${target.name} was burned!` });
        }
      }

      const lifesteal = Number((move.effects && move.effects.lifesteal_ratio) || 0);
      if (lifesteal > 0 && totalRemoved > 0 && actor.hp > 0) {
        const gain = Math.min(actor.max_hp - actor.hp, Math.max(1, Math.round(totalRemoved * lifesteal)));
        if (gain > 0) {
          actor.hp += gain;
          events.push({ kind: "move", side, message: `${actor.name} drained ${gain} HP!` });
        }
      }

      const recoilRatio = Number((move.effects && move.effects.recoil_ratio) || 0);
      if (recoilRatio > 0 && totalRemoved > 0 && actor.hp > 0) {
        const recoil = Math.min(actor.hp, Math.max(1, Math.round(totalRemoved * recoilRatio)));
        actor.hp -= recoil;
        events.push({ kind: "move", side, message: `${actor.name} took ${recoil} recoil damage!` });
        if (actor.hp <= 0) {
          actor.burn = null;
          events.push({ kind: "ko", side, message: `${actor.name} fainted from recoil!` });
        }
      }
    }
  }

  // --- Tournament ---
  class Tournament {
    constructor(data, playerNames, teams, rng = Math.random) {
      this.data = data;
      this.cfg = data.config.tournament;
      this.playerNames = playerNames.slice();
      this.numPlayers = playerNames.length;
      this.teams = teams.map((t) => t.slice());
      this.rng = rng;
      this.schedule = [];
      for (let i = 0; i < this.numPlayers; i++) {
        for (let j = i + 1; j < this.numPlayers; j++) {
          this.schedule.push([i, j]);
        }
      }
      this.records = [];
      this.h2h = {};
    }
    get done() {
      return this.records.length >= this.schedule.length;
    }
    recordMatch(pa, pb, battleWinner, isDraw, rounds, hpPctA, hpPctB) {
      let winnerId = null;
      let ptsA = this.cfg.draw_points;
      let ptsB = this.cfg.draw_points;
      if (!isDraw && battleWinner !== null) {
        if (battleWinner === 0) {
          winnerId = pa; ptsA = this.cfg.win_points; ptsB = this.cfg.loss_points;
        } else {
          winnerId = pb; ptsA = this.cfg.loss_points; ptsB = this.cfg.win_points;
        }
      }
      const kAB = `${pa},${pb}`;
      const kBA = `${pb},${pa}`;
      this.h2h[kAB] = (this.h2h[kAB] || 0) + ptsA;
      this.h2h[kBA] = (this.h2h[kBA] || 0) + ptsB;
      const rec = {
        player_a: pa,
        player_b: pb,
        winner: winnerId,
        is_draw: isDraw || battleWinner === null,
        rounds,
        hp_pct_a: hpPctA,
        hp_pct_b: hpPctB,
      };
      this.records.push(rec);
      return rec;
    }
    standings() {
      const stats = Array.from({ length: this.numPlayers }, () => ({
        points: 0, wins: 0, draws: 0, losses: 0, hp_pct: 0,
      }));
      for (const r of this.records) {
        stats[r.player_a].hp_pct += r.hp_pct_a;
        stats[r.player_b].hp_pct += r.hp_pct_b;
        if (r.is_draw) {
          stats[r.player_a].points += this.cfg.draw_points;
          stats[r.player_b].points += this.cfg.draw_points;
          stats[r.player_a].draws += 1;
          stats[r.player_b].draws += 1;
        } else if (r.winner === r.player_a) {
          stats[r.player_a].points += this.cfg.win_points;
          stats[r.player_a].wins += 1;
          stats[r.player_b].losses += 1;
        } else {
          stats[r.player_b].points += this.cfg.win_points;
          stats[r.player_b].wins += 1;
          stats[r.player_a].losses += 1;
        }
      }

      const byPts = new Map();
      for (let pid = 0; pid < this.numPlayers; pid++) {
        const key = Math.round(stats[pid].points * 1e6);
        if (!byPts.has(key)) byPts.set(key, []);
        byPts.get(key).push(pid);
      }

      const ordered = [];
      for (const key of Array.from(byPts.keys()).sort((a, b) => b - a)) {
        const group = byPts.get(key);
        if (group.length === 1) {
          ordered.push(group[0]);
          continue;
        }
        const byH2H = new Map();
        for (const p of group) {
          let h = 0;
          for (const q of group) if (q !== p) h += this.h2h[`${p},${q}`] || 0;
          const hKey = Math.round(h * 1e6);
          if (!byH2H.has(hKey)) byH2H.set(hKey, []);
          byH2H.get(hKey).push(p);
        }
        for (const hKey of Array.from(byH2H.keys()).sort((a, b) => b - a)) {
          const sg = byH2H.get(hKey);
          if (sg.length === 1) {
            ordered.push(sg[0]);
            continue;
          }
          const tieRand = {};
          for (const p of sg) tieRand[p] = this.rng();
          sg.sort((a, b) => {
            const diff = Math.round(stats[b].hp_pct * 1e9) - Math.round(stats[a].hp_pct * 1e9);
            if (diff !== 0) return diff;
            return tieRand[b] - tieRand[a];
          });
          ordered.push(...sg);
        }
      }

      return ordered.map((pid, idx) => ({
        rank: idx + 1,
        player_id: pid,
        name: this.playerNames[pid],
        points: stats[pid].points,
        wins: stats[pid].wins,
        draws: stats[pid].draws,
        losses: stats[pid].losses,
        total_hp_pct: stats[pid].hp_pct,
        team_ids: this.teams[pid],
      }));
    }
  }

  // --- Observation encoding (matches pokedojo/engine.py exactly) ---
  function encodeDraftObservation(draft, playerId) {
    const obs = new Array(OBS_DIM).fill(0.0);
    obs[0] = 0.0;
    const ownSet = new Set(draft.picks[playerId]);
    for (let pid = 0; pid < 14; pid++) {
      obs[1 + pid] = draft.pickedSet.has(pid) ? 0.0 : 1.0;
    }
    obs[15] = draft.pickIndex / Math.max(1, draft.snakeOrder.length);
    for (const pid of ownSet) obs[16 + pid] = 1.0;
    for (const pid of draft.pickedSet) {
      if (!ownSet.has(pid)) obs[30 + pid] = 1.0;
    }
    return obs;
  }

  function encodeBattleObservation(battle, side) {
    const obs = new Array(OBS_DIM).fill(0.0);
    obs[0] = 1.0;
    const ownTeam = battle.teams[side];
    const oppTeam = battle.teams[1 - side];
    const maxSt = Math.max(1, battle.cfg.stamina.max);
    const turnCap = Math.max(1, battle.cfg.battle.turn_cap);
    const nTypesM1 = Math.max(1, battle.data.types.length - 1);

    let off = 44;
    for (const poke of [ownTeam[0], ownTeam[1], oppTeam[0], oppTeam[1]]) {
      obs[off + 0] = poke.type_id / nTypesM1;
      obs[off + 1] = poke.speed / 110.0;
      obs[off + 2] = poke.max_hp > 0 ? poke.hp / poke.max_hp : 0.0;
      obs[off + 3] = poke.stamina / maxSt;
      obs[off + 4] = Math.min(1.0, poke.cooldowns[0] / 4.0);
      obs[off + 5] = Math.min(1.0, poke.cooldowns[1] / 4.0);
      obs[off + 6] = Math.min(1.0, poke.cooldowns[2] / 4.0);
      obs[off + 7] = poke.hp > 0 ? 1.0 : 0.0;
      obs[off + 8] = poke.burn !== null ? 1.0 : 0.0;
      off += 9;
    }
    obs[80] = Math.min(1.0, battle.roundNumber / turnCap);
    obs[81] = Math.max(0.0, (turnCap - battle.roundNumber) / turnCap);

    let mIdx = 82;
    for (const ownP of ownTeam) {
      for (const oppP of oppTeam) {
        const mod = battle.data.typeModifier(ownP.type, oppP.type);
        obs[mIdx++] = Math.max(0.0, Math.min(1.0, mod - 0.5));
      }
    }
    return obs;
  }

  // --- Agents ---
  function randChoice(arr, rng) {
    return arr[Math.floor(rng() * arr.length)];
  }

  function maskedSoftmax(logits, valid) {
    let maxL = -Infinity;
    for (const i of valid) if (logits[i] > maxL) maxL = logits[i];
    const exps = valid.map((i) => Math.exp(Math.max(-30, Math.min(30, logits[i] - maxL))));
    const sum = exps.reduce((a, b) => a + b, 0) || 1;
    return exps.map((e) => e / sum);
  }

  class RandomAgent {
    constructor(name = "Random Bot") { this.name = name; }
    selectDraftPick(draft, playerId, mask, rng) {
      const choices = legalIndices(mask).filter((i) => i < draft.data.poolSize);
      return randChoice(choices, rng);
    }
    selectBattleAction(battle, side, mask, rng) {
      return decodeBattleAction(randChoice(legalIndices(mask), rng));
    }
  }

  class HeuristicBot {
    constructor(name = "Heuristic Bot") { this.name = name; }
    _baseRating(data, p) {
      let offScore = 0, utilScore = 0;
      for (const m of p.moves) {
        if (m.isAoE) {
          offScore = Math.max(offScore, (m.base_damage * 1.75) / Math.max(1, 1 + 0.35 * m.cooldown));
        } else if (m.isAttack) {
          offScore += 0.35 * (m.base_damage / Math.max(1, 1 + 0.25 * m.cooldown));
        } else if (m.isHeal) {
          utilScore += m.heal_amount * 0.45;
        }
        if (m.effects && m.effects.burn) utilScore += 10.0;
        if (m.effects && Number(m.effects.lifesteal_ratio || 0) > 0) utilScore += 6.0;
      }
      const se = data.typeChart[p.type].super_effective.length;
      const wk = data.weaknessesOf(p.type).length;
      return p.hp * 0.32 + p.speed * 0.24 + offScore + utilScore + (se * 3.0 - wk * 2.5);
    }
    selectDraftPick(draft, playerId, mask, rng) {
      const data = draft.data;
      const candidates = legalIndices(mask).filter((i) => i < data.poolSize);
      const ownPicks = draft.picks[playerId].map((id) => data.getPokemon(id));
      const oppPicks = [];
      for (let oid = 0; oid < draft.picks.length; oid++) {
        if (oid === playerId) continue;
        for (const id of draft.picks[oid]) oppPicks.push(data.getPokemon(id));
      }
      let bestId = candidates[0], bestScore = -1e9;
      for (const cid of candidates) {
        const cand = data.getPokemon(cid);
        let score = this._baseRating(data, cand);
        if (ownPicks.length) {
          const partner = ownPicks[0];
          if (cand.type === partner.type) score -= 14.0;
          const cw = new Set(data.weaknessesOf(cand.type));
          const pw = data.weaknessesOf(partner.type);
          let shared = 0;
          for (const w of pw) {
            if (cw.has(w)) shared += 1;
            if (data.typeModifier(cand.type, w) > 1.0) score += 5.0;
          }
          score -= shared * 4.5;
        }
        for (const opp of oppPicks) {
          if (data.typeModifier(cand.type, opp.type) > 1.0) score += 3.0;
          if (data.typeModifier(opp.type, cand.type) > 1.0) score -= 2.5;
        }
        score += rng() * 0.5;
        if (score > bestScore) { bestScore = score; bestId = cid; }
      }
      return bestId;
    }
    selectBattleAction(battle, side, mask, rng) {
      const data = battle.data;
      const stCfg = battle.cfg.stamina;
      const ownTeam = battle.teams[side];
      const oppTeam = battle.teams[1 - side];
      const valid = legalIndices(mask);
      let bestAct = decodeBattleAction(REST_ACTION_INDEX);
      let bestScore = -1e9;

      const bothLow = ownTeam.every((p) => p.hp <= 0 || p.stamina < 24);
      const maxOwnSt = ownTeam.reduce((mx, p) => (p.hp > 0 ? Math.max(mx, p.stamina) : mx), 0);

      for (const idx of valid) {
        if (idx === REST_ACTION_INDEX) {
          let score = bothLow ? 18.0 : 4.0;
          if (maxOwnSt < 20) score += 12.0;
          score += rng() * 0.25;
          if (score > bestScore) { bestScore = score; bestAct = decodeBattleAction(idx); }
          continue;
        }
        const act = decodeBattleAction(idx);
        const actor = ownTeam[act.actorSlot];
        const move = actor.moves[act.moveSlot];
        const stamCoef = stCfg.coef_base + actor.stamina / stCfg.coef_divisor;
        const burnMult = actor.burn !== null ? actor.burn.attack_multiplier : 1.0;

        const partner = ownTeam[1 - act.actorSlot];
        let rotAdj = 0;
        if (partner.hp > 0) {
          rotAdj = Math.max(-8, Math.min(8, (actor.stamina - partner.stamina) * 0.14));
          if (actor.stamina < 35 && partner.stamina >= 60) rotAdj -= 7.0;
        }

        let score = 0;
        if (move.isHeal) {
          const ally = ownTeam[act.targetSlot];
          const missing = ally.max_hp - ally.hp;
          const actualHeal = Math.min(missing, move.heal_amount);
          const ratio = ally.max_hp > 0 ? ally.hp / ally.max_hp : 0;
          if (actualHeal <= 0) score = -50.0;
          else if (ratio <= 0.45) score = 16.0 + actualHeal * 1.15;
          else if (ratio <= 0.65) score = 6.0 + actualHeal * 0.85;
          else score = actualHeal * 0.35 - 10.0;
          score += rotAdj - move.stamina_cost * 0.15;
        } else {
          const targets = move.isAoE ? oppTeam.filter((p) => p.hp > 0) : [oppTeam[act.targetSlot]];
          let totalEv = 0, koBonus = 0;
          for (const tgt of targets) {
            const tm = data.typeModifier(move.type, tgt.type);
            const expDmg = move.base_damage * tm * stamCoef * burnMult;
            totalEv += Math.min(tgt.hp, expDmg);
            const tgtRatio = tgt.max_hp > 0 ? tgt.hp / tgt.max_hp : 0;
            if (expDmg >= tgt.hp) koBonus += 22.0;
            else if (tgtRatio < 0.35) koBonus += 6.0;
          }
          let util = 0;
          if (move.effects && move.effects.burn) {
            for (const tgt of targets) {
              if (tgt.burn === null && tgt.hp / tgt.max_hp > 0.35) util += 14.0;
            }
          }
          const ls = Number((move.effects && move.effects.lifesteal_ratio) || 0);
          if (ls > 0) util += Math.min(actor.max_hp - actor.hp, totalEv * ls) * 0.85;
          const rc = Number((move.effects && move.effects.recoil_ratio) || 0);
          if (rc > 0) {
            const actorRatio = actor.max_hp > 0 ? actor.hp / actor.max_hp : 0;
            util -= totalEv * rc * (actorRatio < 0.4 ? 1.2 : 0.55);
          }
          const costPenalty = move.stamina_cost * (koBonus > 0 ? 0.08 : 0.22);
          score = totalEv * 1.15 + koBonus + util + rotAdj + actor.speed * 0.03 - costPenalty;
        }
        score += rng() * 0.25;
        if (score > bestScore) { bestScore = score; bestAct = act; }
      }
      return bestAct;
    }
  }

  class RLAgent {
    constructor(name, policyJson, deterministic = false) {
      this.name = name;
      this.policy = policyJson;
      this.deterministic = deterministic;
    }
    _logits(wMat, bVec, x) {
      const out = new Array(wMat.length);
      for (let a = 0; a < wMat.length; a++) {
        const w = wMat[a];
        let s = bVec[a];
        for (let j = 0; j < x.length; j++) {
          if (x[j] !== 0) s += w[j] * x[j];
        }
        out[a] = s;
      }
      return out;
    }
    _pick(obs, mask, rng) {
      if (obs[0] < 0.5) {
        const x = obs.slice(1, 1 + DRAFT_FEAT_DIM);
        const logits = this._logits(this.policy.w_draft, this.policy.b_draft, x);
        const valid = [];
        for (let i = 0; i < DRAFT_ACTION_COUNT; i++) if (mask[i]) valid.push(i);
        const probs = maskedSoftmax(logits, valid);
        return this._sample(valid, probs, rng);
      }
      const x = obs.slice(44, 44 + BATTLE_FEAT_DIM);
      const logits = this._logits(this.policy.w_battle, this.policy.b_battle, x);
      const valid = [];
      for (let i = 0; i < BATTLE_ACT_COUNT; i++) if (mask[BATTLE_ACTION_OFFSET + i]) valid.push(i);
      const probs = maskedSoftmax(logits, valid);
      return BATTLE_ACTION_OFFSET + this._sample(valid, probs, rng);
    }
    _sample(valid, probs, rng) {
      if (this.deterministic) {
        let bk = 0;
        for (let k = 1; k < probs.length; k++) if (probs[k] > probs[bk]) bk = k;
        return valid[bk];
      }
      const r = rng();
      let acc = 0;
      for (let k = 0; k < probs.length; k++) {
        acc += probs[k];
        if (r <= acc) return valid[k];
      }
      return valid[valid.length - 1];
    }
    selectDraftPick(draft, playerId, mask, rng) {
      return this._pick(encodeDraftObservation(draft, playerId), mask, rng);
    }
    selectBattleAction(battle, side, mask, rng) {
      return decodeBattleAction(this._pick(encodeBattleObservation(battle, side), mask, rng));
    }
  }

  return {
    DRAFT_ACTION_COUNT,
    BATTLE_ACTION_OFFSET,
    REST_ACTION_INDEX,
    TOTAL_ACTION_COUNT,
    OBS_DIM,
    buildGameData,
    encodeBattleAction,
    decodeBattleAction,
    computeDraftMask,
    computeBattleMask,
    legalIndices,
    DraftManager,
    Battle,
    Tournament,
    encodeDraftObservation,
    encodeBattleObservation,
    RandomAgent,
    HeuristicBot,
    RLAgent,
  };
});

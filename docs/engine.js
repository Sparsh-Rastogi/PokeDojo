/* PokeDojo v3 browser engine (3v3 simultaneous queue, 21 Pokemon, Discrete(31)).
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

  const DRAFT_ACTION_COUNT = 21;
  const TEAM_SIZE = 3;
  const BATTLE_ACTION_OFFSET = 21;
  const BATTLE_ACTION_COUNT = 9;
  const REST_ACTION_INDEX = 30;
  const TOTAL_ACTION_COUNT = 31;
  const DRAFT_OBS_DIM = 64;
  const BATTLE_OBS_DIM = 86;
  const BATTLE_ACT_COUNT = TOTAL_ACTION_COUNT - BATTLE_ACTION_OFFSET; // 10
  const OBS_DIM = 151;

  function buildGameData(pokemonJson, configJson) {
    const types = pokemonJson.types.slice();
    const typeToId = {};
    types.forEach((name, idx) => { typeToId[name] = idx; });
    const typeChart = pokemonJson.type_chart;
    const typeMatrix = pokemonJson.type_matrix || types.map((atk) =>
      types.map((dfn) => {
        const entry = typeChart[atk];
        if (entry && entry.super_effective.includes(dfn)) return 1.5;
        if (entry && entry.not_very_effective.includes(dfn)) return 0.5;
        return 1.0;
      })
    );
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
            isShield: m.category === "shield",
            isStatus: m.category === "status",
            selfOnly: Boolean(m.effects && m.effects.self_only),
          })),
      }));

    const pokemonById = {};
    for (const p of pokemon) pokemonById[p.id] = p;

    const btRaw = configJson.battle || {};
    const ffRaw = btRaw.focus_fire_multipliers || {};
    const ff = [Number(ffRaw["1"] ?? 1.0), Number(ffRaw["2"] ?? 0.85), Number(ffRaw["3"] ?? 0.65)];

    const cfg = {
      stamina: {
        max: 100, start: 100, acting_regen: 5, idle_regen: 10, sleep_regen: 10, rest_regen: 20,
        coef_base: 0.2, coef_divisor: 125.0, ...(configJson.stamina || {}),
      },
      battle: {
        team_size: 3, turn_cap: 40, crit_chance: 0.05, crit_multiplier: 1.5,
        variance_min: 0.9, variance_max: 1.1,
        type_super_effective: 1.5, type_neutral: 1.0, type_not_very_effective: 0.5,
        shield_multiplier: 0.5,
        rest_dodge_base: 0.0,
        rest_dodge_speed_factor: 0.006,
        rest_dodge_min: 0.55,
        rest_dodge_max: 1.0,
        ...btRaw,
        focus_fire_multipliers: ff,
        focusMultiplier(count) {
          if (count <= 1) return ff[0];
          if (count === 2) return ff[1];
          return ff[2];
        },
        restDodgeMultiplier(atkSpeed, defSpeed) {
          const base = Number(this.rest_dodge_base ?? 0.0);
          const factor = Number(this.rest_dodge_speed_factor ?? 0.006);
          const lo = Number(this.rest_dodge_min ?? 0.55);
          const hi = Number(this.rest_dodge_max ?? 1.0);
          const raw = 1.0 - base - factor * (defSpeed - atkSpeed);
          return Math.max(lo, Math.min(hi, raw));
        },
      },
      draft: {
        team_size: 3, num_players: 5,
        snake_order: [0, 1, 2, 3, 4, 4, 3, 2, 1, 0, 0, 1, 2, 3, 4],
        ...(configJson.draft || {}),
      },
      tournament: {
        win_points: 1.0, draw_points: 0.5, loss_points: 0.0,
        ...(configJson.tournament || {}),
      },
    };

    return {
      types,
      typeToId,
      typeChart,
      typeMatrix,
      pokemon,
      pokemonById,
      poolSize: pokemon.length,
      config: cfg,
      typeModifier(atkType, defType) {
        const i = typeToId[atkType];
        const j = typeToId[defType];
        if (i === undefined || j === undefined) return cfg.battle.type_neutral;
        return typeMatrix[i][j];
      },
      weaknessesOf(defType) {
        return Object.keys(typeChart).filter((atk) => typeChart[atk].super_effective.includes(defType));
      },
      getPokemon(id) {
        return pokemonById[id];
      },
    };
  }

  function encodeSlotAction(act) {
    if (act.isRest) return REST_ACTION_INDEX;
    return BATTLE_ACTION_OFFSET + act.moveSlot * TEAM_SIZE + act.targetSlot;
  }

  function decodeSlotAction(idx, actorSlot) {
    if (idx === REST_ACTION_INDEX) {
      return { isRest: true, actorSlot, moveSlot: null, targetSlot: null };
    }
    const off = idx - BATTLE_ACTION_OFFSET;
    return {
      isRest: false,
      actorSlot,
      moveSlot: Math.floor(off / TEAM_SIZE),
      targetSlot: off % TEAM_SIZE,
    };
  }

  function computeDraftMask(availableIds, poolSize = DRAFT_ACTION_COUNT) {
    const mask = new Array(TOTAL_ACTION_COUNT).fill(false);
    for (const id of availableIds) if (id >= 0 && id < poolSize) mask[id] = true;
    return mask;
  }

  function computeSlotMask(ownTeam, oppTeam, actorSlot) {
    const mask = new Array(TOTAL_ACTION_COUNT).fill(false);
    const actor = ownTeam[actorSlot];
    if (actor.hp <= 0 || actor.sleep_turns > 0) {
      mask[REST_ACTION_INDEX] = true;
      return mask;
    }
    const oppAnyAlive = oppTeam.some((p) => p.hp > 0);
    for (let moveSlot = 0; moveSlot < actor.moves.length; moveSlot++) {
      const move = actor.moves[moveSlot];
      if (actor.cooldowns[moveSlot] > 0) continue;
      if (actor.stamina < move.stamina_cost) continue;
      if (move.isAoE) {
        if (oppAnyAlive) mask[BATTLE_ACTION_OFFSET + moveSlot * TEAM_SIZE] = true;
      } else if (move.isHeal || move.isShield) {
        for (let tgt = 0; tgt < ownTeam.length; tgt++) {
          if (ownTeam[tgt].hp <= 0) continue;
          if (move.selfOnly && tgt !== actorSlot) continue;
          mask[BATTLE_ACTION_OFFSET + moveSlot * TEAM_SIZE + tgt] = true;
        }
      } else {
        for (let tgt = 0; tgt < oppTeam.length; tgt++) {
          const enemy = oppTeam[tgt];
          if (enemy.hp <= 0) continue;
          if (move.effects.sleep && enemy.sleep_turns > 0) continue;
          if (move.isStatus && move.effects.poison && enemy.poison !== null) continue;
          mask[BATTLE_ACTION_OFFSET + moveSlot * TEAM_SIZE + tgt] = true;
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
    get done() { return this.pickIndex >= this.snakeOrder.length; }
    get currentPlayer() { return this.done ? null : this.snakeOrder[this.pickIndex]; }
    get availableIds() { return this.data.pokemon.map((p) => p.id).filter((id) => !this.pickedSet.has(id)); }
    actionMask() {
      if (this.done) return new Array(TOTAL_ACTION_COUNT).fill(false);
      return computeDraftMask(this.availableIds, this.data.poolSize);
    }
    makePick(pokemonId) {
      if (this.done) throw new Error("Draft complete.");
      if (!this.data.pokemonById[pokemonId]) throw new Error(`Unknown pokemon_id: ${pokemonId}`);
      if (this.pickedSet.has(pokemonId)) throw new Error(`Already drafted: ${pokemonId}`);
      const playerId = this.snakeOrder[this.pickIndex];
      this.picks[playerId].push(pokemonId);
      this.pickedSet.add(pokemonId);
      this.pickHistory.push([playerId, pokemonId]);
      this.pickIndex += 1;
      return playerId;
    }
    getAllTeams() { return this.picks.map((t) => t.slice()); }
  }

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
      poison: null,
      sleep_turns: 0,
      shield: null,
    };
  }

  function clearStatuses(p) {
    p.burn = null; p.poison = null; p.sleep_turns = 0; p.shield = null;
  }

  class Battle {
    constructor(data, team0Ids, team1Ids, rng = Math.random) {
      this.data = data;
      this.cfg = data.config;
      this.teamSize = data.config.battle.team_size;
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
    slotActionMask(side, actorSlot) {
      if (this.done) return new Array(TOTAL_ACTION_COUNT).fill(false);
      return computeSlotMask(this.teams[side], this.teams[1 - side], actorSlot);
    }
    teamHpPctSum(side) {
      return this.teams[side].reduce((a, p) => a + (p.max_hp > 0 ? p.hp / p.max_hp : 0), 0);
    }
    teamHpPct(side) {
      return this.teamHpPctSum(side) / this.teams[side].length;
    }
    _sideAlive(side) { return this.teams[side].some((p) => p.hp > 0); }

    stepRound(actions0, actions1) {
      if (this.done) throw new Error("Battle finished.");
      const queued = [[], []];
      for (const [side, rawList] of [[0, actions0], [1, actions1]]) {
        for (let slot = 0; slot < this.teamSize; slot++) {
          const raw = rawList[slot];
          const act = typeof raw === "number" ? decodeSlotAction(raw, slot) : { ...raw, actorSlot: slot };
          const mask = this.slotActionMask(side, slot);
          if (!mask[encodeSlotAction(act)]) throw new Error(`Illegal action side=${side} slot=${slot}`);
          queued[side].push(act);
        }
      }

      this.roundNumber += 1;
      const events = [];
      const slotOutcome = [
        new Array(this.teamSize).fill("idle"),
        new Array(this.teamSize).fill("idle"),
      ];
      const sleptAtStart = [
        this.teams[0].map((p) => p.hp > 0 && p.sleep_turns > 0),
        this.teams[1].map((p) => p.hp > 0 && p.sleep_turns > 0),
      ];
      const restingThisRound = [
        this.teams[0].map((p, s) => p.hp > 0 && !sleptAtStart[0][s] && queued[0][s].isRest),
        this.teams[1].map((p, s) => p.hp > 0 && !sleptAtStart[1][s] && queued[1][s].isRest),
      ];

      // Focus-fire counts across ALL queued attacks (single + AoE).
      const targetAttackCount = {};
      for (const side of [0, 1]) {
        const opp = 1 - side;
        for (let slot = 0; slot < this.teamSize; slot++) {
          const act = queued[side][slot];
          const actor = this.teams[side][slot];
          if (actor.hp <= 0 || sleptAtStart[side][slot] || act.isRest) continue;
          const move = actor.moves[act.moveSlot];
          if (!move.isAttack) continue;
          if (move.isAoE) {
            for (let t = 0; t < this.teamSize; t++) {
              if (this.teams[opp][t].hp > 0) {
                const k = `${opp},${t}`;
                targetAttackCount[k] = (targetAttackCount[k] || 0) + 1;
              }
            }
          } else if (this.teams[opp][act.targetSlot].hp > 0) {
            const k = `${opp},${act.targetSlot}`;
            targetAttackCount[k] = (targetAttackCount[k] || 0) + 1;
          }
        }
      }

      const shields = [], normals = [], rests = [];
      for (const side of [0, 1]) {
        for (let slot = 0; slot < this.teamSize; slot++) {
          const actor = this.teams[side][slot];
          if (actor.hp <= 0) continue;
          if (sleptAtStart[side][slot]) {
            slotOutcome[side][slot] = "slept";
            events.push({ kind: "sleep", side, message: `${actor.name} is fast asleep!` });
            continue;
          }
          const act = queued[side][slot];
          if (act.isRest) {
            slotOutcome[side][slot] = "rested";
            rests.push([side, slot]);
            continue;
          }
          const entry = { side, slot, act, spd: actor.speed, tie: this.rng() };
          if (actor.moves[act.moveSlot].isShield) shields.push(entry);
          else normals.push(entry);
        }
      }
      const bySpd = (a, b) => (b.spd - a.spd) || (b.tie - a.tie);
      shields.sort(bySpd);
      normals.sort(bySpd);

      for (const { side, slot, act } of shields.concat(normals)) {
        const actor = this.teams[side][slot];
        if (actor.hp <= 0) {
          events.push({ kind: "fizzle", side, message: `${actor.name} fainted before it could act!` });
          continue;
        }
        slotOutcome[side][slot] = "acted";
        const move = actor.moves[act.moveSlot];
        const preSt = actor.stamina;
        actor.stamina = Math.max(0, actor.stamina - move.stamina_cost);
        if (move.cooldown > 0) actor.cooldowns[act.moveSlot] = move.cooldown + 1;

        if (move.isShield) {
          const ally = this.teams[side][act.targetSlot];
          if (ally.hp <= 0) {
            events.push({ kind: "fizzle", side, message: `${actor.name}'s ${move.name} had no living target.` });
          } else {
            const sh = move.effects.shield || {};
            ally.shield = {
              duration: sh.duration || 1,
              damage_multiplier: sh.damage_multiplier ?? this.cfg.battle.shield_multiplier,
            };
            events.push({ kind: "status", side, message: `${actor.name} shielded ${ally.name} with ${move.name}!` });
          }
        } else if (move.isHeal) {
          const ally = this.teams[side][act.targetSlot];
          if (ally.hp <= 0) {
            events.push({ kind: "fizzle", side, message: `${actor.name}'s ${move.name} had no living target.` });
          } else {
            const gain = Math.min(ally.max_hp - ally.hp, move.heal_amount);
            ally.hp += gain;
            events.push({ kind: "move", side, message: `${actor.name} used ${move.name} on ${ally.name} (+${gain} HP).` });
          }
        } else if (move.isStatus) {
          const opp = 1 - side;
          const target = this.teams[opp][act.targetSlot];
          if (target.hp <= 0) {
            events.push({ kind: "fizzle", side, message: `${actor.name}'s ${move.name} fizzled!` });
          } else {
            if (move.effects.sleep) {
              if (target.sleep_turns > 0) {
                events.push({ kind: "status", side: opp, message: `${target.name} is already asleep!` });
              } else {
                const dur = move.effects.sleep.duration || 2;
                target.sleep_turns = dur;
                events.push({ kind: "status", side: opp, message: `${actor.name} used ${move.name} — ${target.name} fell asleep (${dur}r)!` });
              }
            }
            if (move.effects.poison) {
              const ps = move.effects.poison;
              target.poison = { duration: ps.duration, dot_damage: ps.dot_damage };
              events.push({ kind: "status", side: opp, message: `${actor.name} used ${move.name} — ${target.name} was poisoned!` });
            }
          }
        } else {
          this._resolveAttack(side, actor, move, act.targetSlot, preSt, targetAttackCount, restingThisRound, events);
        }
      }

      for (const [side, slot] of rests) {
        const poke = this.teams[side][slot];
        if (poke.hp > 0) events.push({ kind: "rest", side, message: `${poke.name} rested (+${this.cfg.stamina.rest_regen} stamina).` });
      }

      // End-of-round DoT: burn wakes sleepers, poison does NOT.
      for (const side of [0, 1]) {
        for (const poke of this.teams[side]) {
          if (poke.hp > 0 && poke.burn !== null) {
            const dot = Math.min(poke.hp, poke.burn.dot_damage);
            poke.hp -= dot;
            events.push({ kind: "burn_dot", side, message: `${poke.name} took ${dot} burn damage.` });
            if (poke.hp <= 0) {
              clearStatuses(poke);
              events.push({ kind: "ko", side, message: `${poke.name} fainted from burn!` });
            } else {
              if (poke.sleep_turns > 0) {
                poke.sleep_turns = 0;
                events.push({ kind: "wake", side, message: `${poke.name} woke up from the burn!` });
              }
              poke.burn.duration -= 1;
              if (poke.burn.duration <= 0) poke.burn = null;
            }
          }
          if (poke.hp > 0 && poke.poison !== null) {
            const dot = Math.min(poke.hp, poke.poison.dot_damage);
            poke.hp -= dot;
            events.push({ kind: "poison_dot", side, message: `${poke.name} took ${dot} poison damage.` });
            if (poke.hp <= 0) {
              clearStatuses(poke);
              events.push({ kind: "ko", side, message: `${poke.name} fainted from poison!` });
            } else {
              poke.poison.duration -= 1;
              if (poke.poison.duration <= 0) poke.poison = null;
            }
          }
        }
      }

      // End-of-round regen, cooldowns, sleep tick, shield expiry.
      const stCfg = this.cfg.stamina;
      for (const side of [0, 1]) {
        for (let slot = 0; slot < this.teamSize; slot++) {
          const poke = this.teams[side][slot];
          if (poke.hp <= 0) continue;
          const out = slotOutcome[side][slot];
          const regen = out === "rested" ? stCfg.rest_regen
            : out === "slept" ? stCfg.sleep_regen
            : out === "acted" ? stCfg.acting_regen
            : stCfg.idle_regen;
          poke.stamina = Math.min(stCfg.max, poke.stamina + regen);
          for (let m = 0; m < 3; m++) if (poke.cooldowns[m] > 0) poke.cooldowns[m] -= 1;
          if (sleptAtStart[side][slot] && poke.sleep_turns > 0) {
            poke.sleep_turns -= 1;
            if (poke.sleep_turns === 0) events.push({ kind: "wake", side, message: `${poke.name} woke up!` });
          }
          if (poke.shield !== null) {
            poke.shield.duration -= 1;
            if (poke.shield.duration <= 0) poke.shield = null;
          }
        }
      }

      const alive0 = this._sideAlive(0);
      const alive1 = this._sideAlive(1);
      if (!alive0 && !alive1) { this.done = true; this.isDraw = true; this.winner = null; }
      else if (!alive0) { this.done = true; this.winner = 1; }
      else if (!alive1) { this.done = true; this.winner = 0; }
      else if (this.roundNumber >= this.cfg.battle.turn_cap) {
        this.done = true;
        const p0 = this.teamHpPct(0) * 100;
        const p1 = this.teamHpPct(1) * 100;
        if (Math.abs(p0 - p1) <= 1e-6) {
          this.isDraw = true; this.winner = null;
          events.push({ kind: "turn_cap", side: -1, message: `Turn cap (${this.cfg.battle.turn_cap}) — Draw! (${p0.toFixed(1)}% vs ${p1.toFixed(1)}%)` });
        } else if (p0 > p1) {
          this.winner = 0;
          events.push({ kind: "turn_cap", side: -1, message: `Turn cap (${this.cfg.battle.turn_cap}) — Team 1 wins on HP%! (${p0.toFixed(1)}% vs ${p1.toFixed(1)}%)` });
        } else {
          this.winner = 1;
          events.push({ kind: "turn_cap", side: -1, message: `Turn cap (${this.cfg.battle.turn_cap}) — Team 2 wins on HP%! (${p1.toFixed(1)}% vs ${p0.toFixed(1)}%)` });
        }
      }
      return { round_number: this.roundNumber, events, done: this.done, winner: this.winner, is_draw: this.isDraw };
    }

    _resolveAttack(side, actor, move, targetSlot, preStamina, targetAttackCount, restingThisRound, events) {
      const opp = 1 - side;
      const pairs = move.isAoE
        ? this.teams[opp].map((p, s) => [s, p]).filter(([, p]) => p.hp > 0)
        : (this.teams[opp][targetSlot].hp > 0 ? [[targetSlot, this.teams[opp][targetSlot]]] : []);
      if (!pairs.length) {
        events.push({ kind: "fizzle", side, message: `${actor.name}'s ${move.name} fizzled!` });
        return;
      }

      const stCfg = this.cfg.stamina;
      const btCfg = this.cfg.battle;
      const stamCoef = stCfg.coef_base + preStamina / stCfg.coef_divisor;
      const burnMult = actor.burn !== null ? actor.burn.attack_multiplier : 1.0;

      let totalRemoved = 0;
      for (const [tSlot, target] of pairs) {
        if (target.hp <= 0) continue;
        const typeMod = this.data.typeModifier(move.type, target.type);
        const isCrit = this.rng() < btCfg.crit_chance;
        const critMod = isCrit ? btCfg.crit_multiplier : 1.0;
        const variance = btCfg.variance_min + this.rng() * (btCfg.variance_max - btCfg.variance_min);
        const focusMod = btCfg.focusMultiplier(targetAttackCount[`${opp},${tSlot}`] || 1);
        const shieldMod = target.shield !== null ? target.shield.damage_multiplier : 1.0;
        const dodgeMod = restingThisRound[opp][tSlot]
          ? btCfg.restDodgeMultiplier(actor.speed, target.speed)
          : 1.0;
        const dmg = Math.max(1, Math.round(move.base_damage * typeMod * critMod * variance * burnMult * stamCoef * focusMod * shieldMod * dodgeMod));
        const removed = Math.min(target.hp, dmg);
        target.hp -= removed;
        totalRemoved += removed;

        const tags = [];
        if (typeMod > 1.01) tags.push("SE");
        else if (typeMod < 0.99) tags.push("NVE");
        if (isCrit) tags.push("CRIT");
        if (shieldMod < 0.99) tags.push("shielded");
        if (dodgeMod < 0.99) tags.push(`dodge ×${dodgeMod.toFixed(2)}`);
        if (focusMod < 0.99) tags.push(`focus ×${focusMod.toFixed(2)}`);
        events.push({
          kind: "move", side,
          message: `${actor.name} used ${move.name} on ${target.name} for ${removed} dmg${tags.length ? ` (${tags.join(", ")})` : ""}.`,
        });

        if (target.hp <= 0) {
          clearStatuses(target);
          events.push({ kind: "ko", side: opp, message: `${target.name} fainted!` });
          continue;
        }
        if (target.sleep_turns > 0) {
          target.sleep_turns = 0;
          events.push({ kind: "wake", side: opp, message: `${target.name} woke up from the attack!` });
        }
        if (move.effects.burn) {
          const b = move.effects.burn;
          target.burn = { duration: b.duration, attack_multiplier: b.attack_multiplier, dot_damage: b.dot_damage };
          events.push({ kind: "status", side: opp, message: `${target.name} was burned!` });
        }
        if (move.effects.poison) {
          const ps = move.effects.poison;
          target.poison = { duration: ps.duration, dot_damage: ps.dot_damage };
          events.push({ kind: "status", side: opp, message: `${target.name} was poisoned!` });
        }
      }

      const ls = Number(move.effects.lifesteal_ratio || 0);
      if (ls > 0 && totalRemoved > 0 && actor.hp > 0) {
        const gain = Math.min(actor.max_hp - actor.hp, Math.max(1, Math.round(totalRemoved * ls)));
        if (gain > 0) { actor.hp += gain; events.push({ kind: "move", side, message: `${actor.name} drained ${gain} HP!` }); }
      }
      const rc = Number(move.effects.recoil_ratio || 0);
      if (rc > 0 && totalRemoved > 0 && actor.hp > 0) {
        const recoil = Math.min(actor.hp, Math.max(1, Math.round(totalRemoved * rc)));
        actor.hp -= recoil;
        events.push({ kind: "move", side, message: `${actor.name} took ${recoil} recoil damage!` });
        if (actor.hp <= 0) { clearStatuses(actor); events.push({ kind: "ko", side, message: `${actor.name} fainted from recoil!` }); }
      }
    }
  }

  class Tournament {
    constructor(data, playerNames, teams, rng = Math.random) {
      this.data = data;
      this.cfg = data.config.tournament;
      this.playerNames = playerNames.slice();
      this.numPlayers = playerNames.length;
      this.teams = teams.map((t) => t.slice());
      this.rng = rng;
      this.schedule = [];
      for (let i = 0; i < this.numPlayers; i++)
        for (let j = i + 1; j < this.numPlayers; j++)
          this.schedule.push([i, j]);
      this.records = [];
      this.h2h = {};
    }
    get done() { return this.records.length >= this.schedule.length; }
    recordMatch(pa, pb, battleWinner, isDraw, rounds, hpPctA, hpPctB) {
      let winnerId = null, ptsA = this.cfg.draw_points, ptsB = this.cfg.draw_points;
      if (!isDraw && battleWinner !== null) {
        if (battleWinner === 0) { winnerId = pa; ptsA = this.cfg.win_points; ptsB = this.cfg.loss_points; }
        else { winnerId = pb; ptsA = this.cfg.loss_points; ptsB = this.cfg.win_points; }
      }
      this.h2h[`${pa},${pb}`] = (this.h2h[`${pa},${pb}`] || 0) + ptsA;
      this.h2h[`${pb},${pa}`] = (this.h2h[`${pb},${pa}`] || 0) + ptsB;
      const rec = { player_a: pa, player_b: pb, winner: winnerId, is_draw: isDraw || battleWinner === null, rounds, hp_pct_a: hpPctA, hp_pct_b: hpPctB };
      this.records.push(rec);
      return rec;
    }
    standings() {
      const stats = Array.from({ length: this.numPlayers }, () => ({ points: 0, wins: 0, draws: 0, losses: 0, hp_pct: 0 }));
      for (const r of this.records) {
        stats[r.player_a].hp_pct += r.hp_pct_a;
        stats[r.player_b].hp_pct += r.hp_pct_b;
        if (r.is_draw) {
          stats[r.player_a].points += this.cfg.draw_points; stats[r.player_b].points += this.cfg.draw_points;
          stats[r.player_a].draws += 1; stats[r.player_b].draws += 1;
        } else if (r.winner === r.player_a) {
          stats[r.player_a].points += this.cfg.win_points; stats[r.player_a].wins += 1; stats[r.player_b].losses += 1;
        } else {
          stats[r.player_b].points += this.cfg.win_points; stats[r.player_b].wins += 1; stats[r.player_a].losses += 1;
        }
      }
      const byPts = new Map();
      for (let pid = 0; pid < this.numPlayers; pid++) {
        const k = Math.round(stats[pid].points * 1e6);
        if (!byPts.has(k)) byPts.set(k, []);
        byPts.get(k).push(pid);
      }
      const ordered = [];
      for (const k of Array.from(byPts.keys()).sort((a, b) => b - a)) {
        const grp = byPts.get(k);
        if (grp.length === 1) { ordered.push(grp[0]); continue; }
        const byH2H = new Map();
        for (const p of grp) {
          let h = 0;
          for (const q of grp) if (q !== p) h += this.h2h[`${p},${q}`] || 0;
          const hk = Math.round(h * 1e6);
          if (!byH2H.has(hk)) byH2H.set(hk, []);
          byH2H.get(hk).push(p);
        }
        for (const hk of Array.from(byH2H.keys()).sort((a, b) => b - a)) {
          const sg = byH2H.get(hk);
          if (sg.length === 1) { ordered.push(sg[0]); continue; }
          const tr = {}; for (const p of sg) tr[p] = this.rng();
          sg.sort((a, b) => (Math.round(stats[b].hp_pct * 1e9) - Math.round(stats[a].hp_pct * 1e9)) || (tr[b] - tr[a]));
          ordered.push(...sg);
        }
      }
      return ordered.map((pid, idx) => ({
        rank: idx + 1, player_id: pid, name: this.playerNames[pid],
        points: stats[pid].points, wins: stats[pid].wins, draws: stats[pid].draws, losses: stats[pid].losses,
        total_hp_pct: stats[pid].hp_pct, team_ids: this.teams[pid],
      }));
    }
  }

  function encodeDraftObservation(draft, playerId) {
    const obs = new Array(OBS_DIM).fill(0);
    obs[0] = 0;
    const ownSet = new Set(draft.picks[playerId]);
    for (let pid = 0; pid < DRAFT_ACTION_COUNT; pid++) obs[1 + pid] = draft.pickedSet.has(pid) ? 0 : 1;
    obs[22] = draft.pickIndex / Math.max(1, draft.snakeOrder.length);
    for (const pid of ownSet) if (pid < DRAFT_ACTION_COUNT) obs[23 + pid] = 1;
    for (const pid of draft.pickedSet) if (!ownSet.has(pid) && pid < DRAFT_ACTION_COUNT) obs[44 + pid] = 1;
    return obs;
  }

  function encodeSlotObservation(battle, side, actorSlot) {
    const obs = new Array(OBS_DIM).fill(0);
    obs[0] = 1;
    obs[65 + actorSlot] = 1;
    const ownTeam = battle.teams[side];
    const oppTeam = battle.teams[1 - side];
    const maxSt = Math.max(1, battle.cfg.stamina.max);
    const turnCap = Math.max(1, battle.cfg.battle.turn_cap);
    const nTypesM1 = Math.max(1, battle.data.types.length - 1);

    let off = 68;
    for (const poke of [...ownTeam, ...oppTeam]) {
      obs[off + 0] = poke.type_id / nTypesM1;
      obs[off + 1] = poke.speed / 110;
      obs[off + 2] = poke.max_hp > 0 ? poke.hp / poke.max_hp : 0;
      obs[off + 3] = poke.stamina / maxSt;
      obs[off + 4] = Math.min(1, poke.cooldowns[0] / 4);
      obs[off + 5] = Math.min(1, poke.cooldowns[1] / 4);
      obs[off + 6] = Math.min(1, poke.cooldowns[2] / 4);
      obs[off + 7] = poke.hp > 0 ? 1 : 0;
      obs[off + 8] = poke.burn !== null ? 1 : 0;
      obs[off + 9] = poke.poison !== null ? 1 : 0;
      obs[off + 10] = poke.sleep_turns > 0 ? 1 : 0;
      obs[off + 11] = poke.shield !== null ? 1 : 0;
      off += 12;
    }
    obs[140] = Math.min(1, battle.roundNumber / turnCap);
    obs[141] = Math.max(0, (turnCap - battle.roundNumber) / turnCap);
    let mIdx = 142;
    for (const move of ownTeam[actorSlot].moves) {
      for (const oppP of oppTeam) {
        obs[mIdx++] = move.isAttack ? Math.max(0, Math.min(1, battle.data.typeModifier(move.type, oppP.type) - 0.5)) : 0.5;
      }
    }
    return obs;
  }

  function collectTeamActions(battle, side, agent, rng = Math.random) {
    const q = [];
    for (let slot = 0; slot < battle.teamSize; slot++) {
      const mask = battle.slotActionMask(side, slot);
      const act = agent.selectSlotAction(battle, side, slot, mask, rng);
      q.push(typeof act === "number" ? decodeSlotAction(act, slot) : act);
    }
    return q;
  }

  function randChoice(arr, rng) { return arr[Math.floor(rng() * arr.length)]; }

  function maskedSoftmax(logits, valid) {
    let maxL = -Infinity;
    for (const i of valid) if (logits[i] > maxL) maxL = logits[i];
    const exps = valid.map((i) => Math.exp(Math.max(-30, Math.min(30, logits[i] - maxL))));
    const sum = exps.reduce((a, b) => a + b, 0) || 1;
    return exps.map((e) => e / sum);
  }

  class RandomAgent {
    constructor(name = "Random Bot") { this.name = name; }
    selectDraftPick(draft, playerId, mask, rng) { return randChoice(legalIndices(mask).filter((i) => i < draft.data.poolSize), rng); }
    selectSlotAction(battle, side, actorSlot, mask, rng) { return decodeSlotAction(randChoice(legalIndices(mask), rng), actorSlot); }
  }

  class HeuristicBot {
    constructor(name = "Heuristic Bot") { this.name = name; }
    _baseRating(data, p) {
      let off = 0, util = 0;
      for (const m of p.moves) {
        if (m.isAoE) off = Math.max(off, (m.base_damage * 2.1) / Math.max(1, 1 + 0.35 * m.cooldown));
        else if (m.isAttack) off += 0.35 * (m.base_damage / Math.max(1, 1 + 0.25 * m.cooldown));
        else if (m.isHeal) util += m.heal_amount * 0.38;
        else if (m.isShield) util += 12;
        if (m.effects.burn) util += 12;
        if (m.effects.poison) util += 13;
        if (m.effects.sleep) util += 18;
        if (Number(m.effects.lifesteal_ratio || 0) > 0) util += 7;
      }
      const se = new Set();
      for (const m of p.moves) if (m.isAttack) for (const t of data.typeChart[m.type].super_effective) se.add(t);
      const wk = data.weaknessesOf(p.type).length;
      return p.hp * 0.22 + p.speed * 0.26 + off + util + (se.size * 2.6 - wk * 2.2);
    }
    selectDraftPick(draft, playerId, mask, rng) {
      const data = draft.data;
      const cands = legalIndices(mask).filter((i) => i < data.poolSize);
      const own = draft.picks[playerId].map((id) => data.getPokemon(id));
      const opps = [];
      for (let o = 0; o < draft.picks.length; o++) if (o !== playerId) for (const id of draft.picks[o]) opps.push(data.getPokemon(id));
      let best = cands[0], bestS = -1e9;
      for (const cid of cands) {
        const c = data.getPokemon(cid);
        let s = this._baseRating(data, c);
        const cw = new Set(data.weaknessesOf(c.type));
        const cat = c.moves.filter((m) => m.isAttack).map((m) => m.type);
        for (const p of own) {
          if (c.type === p.type) s -= 10;
          for (const w of data.weaknessesOf(p.type)) {
            if (cw.has(w)) s -= 3;
            if (cat.some((mt) => data.typeModifier(mt, w) > 1)) s += 3.5;
          }
        }
        for (const op of opps) {
          if (cat.some((mt) => data.typeModifier(mt, op.type) > 1)) s += 2.2;
          if (data.typeModifier(op.type, c.type) > 1) s -= 1.8;
        }
        s += rng() * 0.5;
        if (s > bestS) { bestS = s; best = cid; }
      }
      return best;
    }
    selectSlotAction(battle, side, actorSlot, mask, rng) {
      const data = battle.data;
      const stCfg = battle.cfg.stamina;
      const ownTeam = battle.teams[side];
      const oppTeam = battle.teams[1 - side];
      const actor = ownTeam[actorSlot];
      if (actor.hp <= 0 || actor.sleep_turns > 0) return decodeSlotAction(REST_ACTION_INDEX, actorSlot);

      const stamCoef = stCfg.coef_base + actor.stamina / stCfg.coef_divisor;
      const burnMult = actor.burn !== null ? actor.burn.attack_multiplier : 1;
      const livingOpps = oppTeam.filter((p) => p.hp > 0).length;
      let bestAct = decodeSlotAction(REST_ACTION_INDEX, actorSlot), bestScore = -1e9;

      for (const idx of legalIndices(mask)) {
        if (idx === REST_ACTION_INDEX) {
          let sc = actor.stamina < 25 ? 32 : actor.stamina < 40 ? 21 : actor.stamina < 55 ? 10 : 1;
          sc += rng() * 0.3;
          if (sc > bestScore) { bestScore = sc; bestAct = decodeSlotAction(idx, actorSlot); }
          continue;
        }
        const act = decodeSlotAction(idx, actorSlot);
        const move = actor.moves[act.moveSlot];
        let sc = 0;
        if (move.isShield) {
          const ally = ownTeam[act.targetSlot];
          const hr = ally.hp / ally.max_hp;
          sc = ally.shield ? -30 : (hr >= 0.2 && hr <= 0.78 ? 22 + (1 - hr) * 18 : (livingOpps >= 2 ? 14 : 6));
          sc -= move.stamina_cost * 0.15;
        } else if (move.isHeal) {
          const ally = ownTeam[act.targetSlot];
          const hr = ally.hp / ally.max_hp;
          const ah = Math.min(ally.max_hp - ally.hp, move.heal_amount);
          sc = ah <= 0 ? -50 : (hr <= 0.45 ? 18 + ah * 0.95 : (hr <= 0.7 ? 6 + ah * 0.65 : ah * 0.25 - 12));
          sc -= move.stamina_cost * 0.15;
        } else if (move.isStatus) {
          const tgt = oppTeam[act.targetSlot];
          const hr = tgt.hp / tgt.max_hp;
          if (move.effects.sleep && tgt.sleep_turns <= 0 && hr > 0.3) {
            sc = 32 + tgt.speed * 0.15 + hr * 12 + (tgt.burn ? -18 : 0) + (tgt.poison ? 10 : 0) - move.stamina_cost * 0.18;
          } else if (move.effects.poison && !tgt.poison && hr > 0.25) {
            sc = 26 + hr * 10 + (tgt.sleep_turns > 0 ? 14 : 0) - move.stamina_cost * 0.18;
          } else sc = -40;
        } else {
          const targets = move.isAoE ? oppTeam.filter((p) => p.hp > 0) : [oppTeam[act.targetSlot]];
          let ev = 0, ko = 0, util = 0, wake = 0;
          for (const tgt of targets) {
            const tm = data.typeModifier(move.type, tgt.type);
            const sm = tgt.shield ? tgt.shield.damage_multiplier : 1;
            const dmg = move.base_damage * tm * stamCoef * burnMult * sm;
            ev += Math.min(tgt.hp, dmg);
            if (dmg >= tgt.hp) ko += 24;
            else if (tgt.hp / tgt.max_hp < 0.35) ko += 6;
            if (tgt.sleep_turns > 0 && dmg < tgt.hp) wake += 18;
            if (move.effects.burn && !tgt.burn && tgt.hp / tgt.max_hp > 0.35) util += 14 + (tgt.sleep_turns > 0 ? -12 : 0);
            if (move.effects.poison && !tgt.poison && tgt.hp / tgt.max_hp > 0.3) util += 18 + (tgt.sleep_turns > 0 ? 10 : 0);
          }
          const ls = Number(move.effects.lifesteal_ratio || 0);
          if (ls > 0) util += Math.min(actor.max_hp - actor.hp, ev * ls) * 0.75;
          const rc = Number(move.effects.recoil_ratio || 0);
          if (rc > 0) util -= ev * rc * (actor.hp / actor.max_hp < 0.4 ? 1.2 : 0.55);
          sc = ev * 1.1 + ko + util - wake - move.stamina_cost * (ko > 0 ? 0.08 : 0.25);
        }
        sc += rng() * 0.3;
        if (sc > bestScore) { bestScore = sc; bestAct = act; }
      }
      return bestAct;
    }
  }

  const A2C_FORMAT = "pokedojo_pure_a2c_v1";

  function extractStateFeatures(battle, side) {
    const own = battle.teams[side], opp = battle.teams[1 - side];
    const maxSt = Math.max(1, battle.cfg.stamina.max);
    const turnCap = Math.max(1, battle.cfg.battle.turn_cap);
    const ownHpPct = battle.teamHpPct(side), oppHpPct = battle.teamHpPct(1 - side);
    const ownLiv = own.filter((p) => p.hp > 0), oppLiv = opp.filter((p) => p.hp > 0);
    const ownSt = ownLiv.length ? ownLiv.reduce((a, p) => a + p.stamina, 0) / (ownLiv.length * maxSt) : 0;
    const oppSt = oppLiv.length ? oppLiv.reduce((a, p) => a + p.stamina, 0) / (oppLiv.length * maxSt) : 0;
    return [
      1, ownHpPct - oppHpPct, (ownLiv.length - oppLiv.length) / 3, ownSt - oppSt,
      oppLiv.filter((p) => p.sleep_turns > 0).length / 3,
      oppLiv.filter((p) => p.poison !== null).length / 3,
      oppLiv.filter((p) => p.burn !== null).length / 3,
      ownLiv.filter((p) => p.sleep_turns > 0).length / 3,
      ownLiv.filter((p) => p.poison !== null).length / 3,
      ownLiv.filter((p) => p.burn !== null).length / 3,
      ownLiv.filter((p) => p.shield !== null).length / 3,
      oppLiv.filter((p) => p.shield !== null).length / 3,
      ownHpPct, Math.min(1, battle.roundNumber / turnCap),
    ];
  }

  function extractActionFeatures(battle, side, actorSlot, actionIndex) {
    const f = new Array(25).fill(0);
    const own = battle.teams[side], opp = battle.teams[1 - side];
    const actor = own[actorSlot];
    const maxSt = Math.max(1, battle.cfg.stamina.max);
    const stRatio = actor.stamina / maxSt;
    if (actionIndex === REST_ACTION_INDEX) {
      f[0] = 1; f[1] = Math.max(0, 1 - stRatio); f[2] = stRatio < 0.35 ? 1 : 0;
      const livOppList = opp.filter((p) => p.hp > 0);
      if (livOppList.length) {
        const avgOppSpeed = livOppList.reduce((a, p) => a + p.speed, 0) / livOppList.length;
        f[24] = Math.max(0, Math.min(1, (actor.speed - avgOppSpeed) / 65));
      }
      return f;
    }
    const act = decodeSlotAction(actionIndex, actorSlot);
    const move = actor.moves[act.moveSlot];
    const stCfg = battle.cfg.stamina;
    const stamCoef = stCfg.coef_base + actor.stamina / stCfg.coef_divisor;
    const burnMult = actor.burn !== null ? actor.burn.attack_multiplier : 1;
    const livOpps = opp.filter((p) => p.hp > 0).length;
    f[21] = move.stamina_cost / maxSt;

    if (move.isHeal) {
      const ally = own[act.targetSlot];
      const eh = Math.min(ally.max_hp - ally.hp, move.heal_amount);
      f[10] = 1; f[11] = eh / 100; f[12] = (eh / 100) * (1 - ally.hp / ally.max_hp);
      return f;
    }
    if (move.isShield) {
      const ally = own[act.targetSlot];
      f[13] = 1;
      if (ally.shield === null) { f[14] = livOpps / 3; f[15] = 1 - ally.hp / ally.max_hp; }
      else f[14] = -1;
      return f;
    }
    if (move.isStatus) {
      const tgt = opp[act.targetSlot];
      const hr = tgt.hp / tgt.max_hp;
      if (move.effects.sleep && tgt.sleep_turns <= 0 && tgt.burn === null) { f[16] = 1; f[17] = hr * (tgt.speed / 105); }
      if (move.effects.poison && tgt.poison === null) { f[18] = hr; if (tgt.sleep_turns > 0) f[19] = 1; }
      return f;
    }

    const targets = move.isAoE ? opp.filter((p) => p.hp > 0) : [opp[act.targetSlot]];
    const nT = Math.max(1, targets.length);
    let totD = 0, sumAdv = 0, ko = 0, sumLow = 0, wake = 0, apPsn = 0, psnSlp = 0, apBrn = 0;
    for (const tgt of targets) {
      const tMod = battle.data.typeModifier(move.type, tgt.type);
      const shMod = tgt.shield !== null ? tgt.shield.damage_multiplier : 1;
      const expD = move.base_damage * tMod * stamCoef * burnMult * shMod;
      const hr = tgt.hp / tgt.max_hp;
      totD += Math.min(tgt.hp, expD);
      sumAdv += tMod - 1;
      sumLow += 1 - hr;
      if (expD >= tgt.hp) ko += 1;
      else if (tgt.sleep_turns > 0) wake += 1;
      if (move.effects.poison && tgt.poison === null) { apPsn += hr; if (tgt.sleep_turns > 0) psnSlp += 1; }
      if (move.effects.burn && tgt.burn === null && tgt.sleep_turns <= 0) apBrn += hr;
    }
    f[3] = 1; f[4] = move.isAoE ? 1 : 0; f[5] = totD / 100; f[6] = sumAdv / nT;
    f[7] = Math.min(1.5, ko); f[8] = sumLow / nT; f[9] = Math.min(1.5, wake);
    f[18] = Math.min(1.5, apPsn); f[19] = Math.min(1, psnSlp); f[20] = Math.min(1.5, apBrn);
    const ls = Number(move.effects.lifesteal_ratio || 0);
    if (ls > 0) f[22] = Math.min(actor.max_hp - actor.hp, totD * ls) / 100;
    const rc = Number(move.effects.recoil_ratio || 0);
    if (rc > 0) f[23] = (totD * rc) / Math.max(1, actor.hp);
    return f;
  }

  function extractDraftFeatures(draft, playerId, pokemonId) {
    const data = draft.data;
    const p = data.getPokemon(pokemonId);
    const own = draft.picks[playerId].map((id) => data.getPokemon(id));
    const opps = [];
    for (let o = 0; o < draft.picks.length; o++) if (o !== playerId) for (const id of draft.picks[o]) opps.push(data.getPokemon(id));
    const atks = p.moves.filter((m) => m.isAttack);
    const avgAtk = atks.length ? atks.reduce((a, m) => a + m.base_damage, 0) / atks.length : 0;
    const atkTypes = Array.from(new Set(atks.map((m) => m.type)));
    const seUnion = new Set();
    for (const mt of atkTypes) for (const t of data.typeChart[mt].super_effective) seUnion.add(t);
    const wks = data.weaknessesOf(p.type);
    const sameType = own.filter((m) => m.type === p.type).length;
    let coversOwn = 0;
    for (const mate of own) for (const w of data.weaknessesOf(mate.type)) if (atkTypes.some((mt) => data.typeModifier(mt, w) > 1)) coversOwn += 1;
    const countersOpp = opps.filter((op) => atkTypes.some((mt) => data.typeModifier(mt, op.type) > 1)).length;
    return [
      1, p.hp / 265, p.speed / 105, avgAtk / 50,
      p.moves.some((m) => m.isAoE) ? 1 : 0,
      p.moves.some((m) => m.isHeal) ? 1 : 0,
      p.moves.some((m) => m.isShield) ? 1 : 0,
      p.moves.some((m) => m.effects.sleep) ? 1 : 0,
      p.moves.some((m) => m.effects.poison || m.effects.burn) ? 1 : 0,
      seUnion.size / 6, wks.length / 4, sameType / 2, coversOwn / 3, countersOpp / 4,
    ];
  }

  function dot(w, x) { let s = 0; for (let i = 0; i < w.length; i++) s += w[i] * x[i]; return s; }

  class RLAgent {
    constructor(name, policyJson, deterministic = false) {
      this.name = name;
      this.policy = policyJson;
      this.deterministic = deterministic;
      this.compatible = Boolean(policyJson && policyJson.format === A2C_FORMAT && policyJson.w_battle && policyJson.w_battle.length === 25);
    }
    _sampleScores(valid, scores, rng) {
      let maxS = -Infinity; for (const s of scores) if (s > maxS) maxS = s;
      const exps = scores.map((s) => Math.exp(Math.max(-30, Math.min(30, s - maxS))));
      const sum = exps.reduce((a, b) => a + b, 0) || 1;
      const probs = exps.map((e) => e / sum);
      if (this.deterministic) {
        let bk = 0; for (let k = 1; k < probs.length; k++) if (probs[k] > probs[bk]) bk = k;
        return valid[bk];
      }
      const r = rng(); let acc = 0;
      for (let k = 0; k < probs.length; k++) { acc += probs[k]; if (r <= acc) return valid[k]; }
      return valid[valid.length - 1];
    }
    selectDraftPick(draft, playerId, mask, rng) {
      const valid = legalIndices(mask).filter((i) => i < draft.data.poolSize);
      if (!this.compatible) return randChoice(valid, rng);
      const scores = valid.map((pid) => dot(this.policy.w_draft, extractDraftFeatures(draft, playerId, pid)));
      return this._sampleScores(valid, scores, rng);
    }
    selectSlotAction(battle, side, actorSlot, mask, rng) {
      const valid = legalIndices(mask);
      if (!this.compatible) return decodeSlotAction(randChoice(valid, rng), actorSlot);
      const scores = valid.map((idx) => dot(this.policy.w_battle, extractActionFeatures(battle, side, actorSlot, idx)));
      return decodeSlotAction(this._sampleScores(valid, scores, rng), actorSlot);
    }
  }

  const HIER_PPO_FORMAT = "pokedojo_hier_ppo_v6";
  const OPT_AGG_KO = 0;
  const OPT_AOE = 1;
  const OPT_CTRL = 2;
  const OPT_SUSTAIN = 3;
  const OPT_REST = 4;
  const NUM_OPTS = 5;

  function _matVecTanh(x, pair) {
    const W = pair[0], b = pair[1];
    const out = new Array(W[0].length);
    for (let j = 0; j < W[0].length; j++) {
      let s = b ? b[j] : 0;
      for (let i = 0; i < x.length; i++) s += x[i] * W[i][j];
      out[j] = Math.tanh(s);
    }
    return out;
  }

  function _matVecLin(x, pair) {
    const W = pair[0], b = pair[1];
    const out = new Array(W[0].length);
    for (let j = 0; j < W[0].length; j++) {
      let s = b ? b[j] : 0;
      for (let i = 0; i < x.length; i++) s += x[i] * W[i][j];
      out[j] = s;
    }
    return out;
  }

  class _BCRoundPlan {
    constructor() { this.key = null; this.reset(null); }
    reset(key) {
      this.key = key;
      this.chosen = new Set();
      this.enemyAtk = [0, 0, 0];
      this.allySup = new Set();
      this.enemySlp = new Set();
      this.optCnt = [0, 0, 0, 0, 0];
    }
    ensureFresh(battle, side, slot) {
      const key = `${side}:${battle.roundNumber}:${battle}`;
      if (this.key !== key || this.chosen.has(slot)) this.reset(key);
    }
    record(battle, side, slot, opt, idx) {
      this.chosen.add(slot);
      this.optCnt[opt] += 1;
      if (idx === REST_ACTION_INDEX) return;
      const act = decodeSlotAction(idx, slot);
      const mv = battle.teams[side][slot].moves[act.moveSlot];
      const opp = battle.teams[1 - side];
      if (mv.isHeal || mv.isShield) this.allySup.add(act.targetSlot);
      else if (mv.isAoE && mv.isAttack) {
        for (let i = 0; i < opp.length; i++) if (opp[i].hp > 0) this.enemyAtk[i] += 1;
      } else if (mv.isAttack) {
        this.enemyAtk[act.targetSlot] += 1;
      }
      if (mv.effects && mv.effects.sleep) {
        if (mv.isAoE) { for (let i = 0; i < opp.length; i++) if (opp[i].hp > 0) this.enemySlp.add(i); }
        else this.enemySlp.add(act.targetSlot);
      }
    }
  }

  function _bcBuildOptionMasks(battle, side, actorSlot, baseMask) {
    const optActs = [[], [], [], [], []];
    const actor = battle.teams[side][actorSlot];
    for (const idx of legalIndices(baseMask)) {
      if (idx === REST_ACTION_INDEX) { optActs[OPT_REST].push(idx); continue; }
      const act = decodeSlotAction(idx, actorSlot);
      const mv = actor.moves[act.moveSlot];
      if (mv.isHeal || mv.isShield) optActs[OPT_SUSTAIN].push(idx);
      else if (mv.isStatus) optActs[OPT_CTRL].push(idx);
      else if (mv.isAttack && mv.isAoE) optActs[OPT_AOE].push(idx);
      else if (mv.isAttack) optActs[OPT_AGG_KO].push(idx);
    }
    return [optActs.map((a) => a.length > 0), optActs];
  }

  function _bcExtractWorkerActionFeats(battle, side, actorSlot, idx, plan) {
    const base = extractActionFeatures(battle, side, actorSlot, idx).slice(0, 24);
    if (idx === REST_ACTION_INDEX) return base.concat([0, 0, 0, 0, 0]);
    const act = decodeSlotAction(idx, actorSlot);
    const own = battle.teams[side], opp = battle.teams[1 - side];
    const mv = own[actorSlot].moves[act.moveSlot];
    let pFocus = 0, fDrop = 0, aSup = 0, eSlp = 0;
    const cdAfter = (mv.cooldown || 0) / 3;
    if (mv.isHeal || mv.isShield) {
      aSup = plan.allySup.has(act.targetSlot) ? 1 : 0;
    } else if (mv.isAttack) {
      if (mv.isAoE) {
        const liv = [];
        for (let i = 0; i < opp.length; i++) if (opp[i].hp > 0) liv.push(i);
        if (liv.length) {
          const avg = liv.reduce((a, i) => a + plan.enemyAtk[i], 0) / liv.length;
          pFocus = Math.min(1.5, avg / 2);
          fDrop = 1 - battle.cfg.battle.focusMultiplier(Math.round(avg) + 1);
        }
      } else {
        const cnt = plan.enemyAtk[act.targetSlot];
        pFocus = Math.min(1.5, cnt / 2);
        fDrop = 1 - battle.cfg.battle.focusMultiplier(cnt + 1);
      }
    }
    if (mv.effects && mv.effects.sleep) {
      if (mv.isAoE) eSlp = opp.some((p, i) => p.hp > 0 && plan.enemySlp.has(i)) ? 1 : 0;
      else eSlp = plan.enemySlp.has(act.targetSlot) ? 1 : 0;
    }
    return base.concat([pFocus, fDrop, aSup, eSlp, cdAfter]);
  }

  function _bcExtractManagerAndOptFeats(battle, side, actorSlot, baseS, optActs, plan) {
    const own = battle.teams[side], opp = battle.teams[1 - side];
    const actor = own[actorSlot];
    const maxSt = Math.max(1, battle.cfg.stamina.max);
    const ownLiv = own.filter((p) => p.hp > 0);
    const oppLiv = opp.filter((p) => p.hp > 0);
    const stRatio = actor.stamina / maxSt;
    const cds = actor.cooldowns || [0, 0, 0];
    const actorCtx = [
      actor.hp / actor.max_hp, stRatio,
      (cds[0] || 0) / 3, (cds[1] || 0) / 3, (cds[2] || 0) / 3,
      actor.speed / 105,
      actor.sleep_turns > 0 ? 1 : 0,
      actor.poison !== null ? 1 : 0,
      actor.burn !== null ? 1 : 0,
      actor.shield !== null ? 1 : 0,
    ];
    const stCfg = battle.cfg.stamina;
    const stamCoef = stCfg.coef_base + actor.stamina / stCfg.coef_divisor;
    const burnMult = actor.burn !== null ? actor.burn.attack_multiplier : 1;
    const nLivOpp = oppLiv.length;

    const optFeats = Array.from({ length: NUM_OPTS }, () => new Array(9).fill(0));
    let canKoAny = false;

    if (optActs[OPT_REST].length) {
      optFeats[OPT_REST][5] = Math.max(0, 1 - stRatio);
      optFeats[OPT_REST][8] = stRatio >= 0.45 ? 1 : 0;
    }
    for (const o of [OPT_AGG_KO, OPT_AOE]) {
      const acts = optActs[o];
      if (!acts.length) continue;
      let bd = 0, bko = 0, badv = -1, bst = 0, mcost = 1, mwake = 1.5;
      for (const idx of acts) {
        const act = decodeSlotAction(idx, actorSlot);
        const mv = actor.moves[act.moveSlot];
        const cost = mv.stamina_cost / maxSt;
        if (cost < mcost) mcost = cost;
        const tgts = mv.isAoE ? oppLiv : [opp[act.targetSlot]];
        let totD = 0, koC = 0, advS = 0, stV = 0, wk = 0;
        for (const tgt of tgts) {
          const tm = battle.data.typeModifier(mv.type, tgt.type);
          const sm = tgt.shield ? tgt.shield.damage_multiplier : 1;
          const ed = mv.base_damage * tm * stamCoef * burnMult * sm;
          const hr = tgt.hp / tgt.max_hp;
          totD += Math.min(tgt.hp, ed);
          advS += tm - 1;
          if (ed >= tgt.hp) koC += 1;
          else if (tgt.sleep_turns > 0) wk += 1;
          if (mv.effects.poison && !tgt.poison) stV += hr * (tgt.sleep_turns > 0 ? 1.5 : 1);
          if (mv.effects.burn && !tgt.burn && tgt.sleep_turns <= 0) stV += hr;
        }
        const nd = totD / 100;
        if (nd > bd) bd = nd;
        if (koC > bko) bko = koC;
        const avgAdv = advS / Math.max(1, tgts.length);
        if (avgAdv > badv) badv = avgAdv;
        if (stV > bst) bst = stV;
        if (wk < mwake) mwake = wk;
      }
      if (o === OPT_AGG_KO && bko >= 0.99) canKoAny = true;
      optFeats[o][0] = bd; optFeats[o][1] = Math.min(1.5, bko); optFeats[o][2] = badv;
      optFeats[o][4] = Math.min(1.5, bst); optFeats[o][6] = mcost; optFeats[o][7] = mwake;
    }
    if (optActs[OPT_CTRL].length) {
      let bst = 0, mcost = 1;
      for (const idx of optActs[OPT_CTRL]) {
        const act = decodeSlotAction(idx, actorSlot);
        const mv = actor.moves[act.moveSlot];
        const cost = mv.stamina_cost / maxSt;
        if (cost < mcost) mcost = cost;
        const tgt = opp[act.targetSlot];
        const hr = tgt.hp / tgt.max_hp;
        let val = 0;
        if (mv.effects.sleep && tgt.sleep_turns <= 0 && !tgt.burn) val += 1 + hr * (tgt.speed / 105);
        if (mv.effects.poison && !tgt.poison) val += hr * (tgt.sleep_turns > 0 ? 1.5 : 1);
        if (val > bst) bst = val;
      }
      optFeats[OPT_CTRL][4] = Math.min(2, bst); optFeats[OPT_CTRL][6] = mcost;
    }
    if (optActs[OPT_SUSTAIN].length) {
      let bh = 0, mcost = 1;
      for (const idx of optActs[OPT_SUSTAIN]) {
        const act = decodeSlotAction(idx, actorSlot);
        const mv = actor.moves[act.moveSlot];
        const cost = mv.stamina_cost / maxSt;
        if (cost < mcost) mcost = cost;
        const ally = own[act.targetSlot];
        const hr = ally.hp / ally.max_hp;
        let val = 0;
        if (mv.isHeal) {
          const eff = Math.min(ally.max_hp - ally.hp, mv.heal_amount) / 100;
          val = eff + eff * (1 - hr) * 1.5;
        } else {
          val = ally.shield === null ? (nLivOpp / 3 + (1 - hr)) : -1;
        }
        if (val > bh) bh = val;
      }
      optFeats[OPT_SUSTAIN][3] = bh; optFeats[OPT_SUSTAIN][6] = mcost;
    }
    const minAllyHp = ownLiv.length ? Math.min(...ownLiv.map((p) => p.hp / p.max_hp)) : 0;
    const ownAvgSt = ownLiv.length ? ownLiv.reduce((a, p) => a + p.stamina, 0) / (ownLiv.length * maxSt) : 0;
    const sH = baseS.concat(actorCtx, [
      canKoAny ? 1 : 0, optActs[OPT_AOE].length ? 1 : 0, minAllyHp, ownAvgSt,
      plan.chosen.size / 2, plan.optCnt[OPT_REST] / 2, plan.optCnt[OPT_AOE] / 2, plan.optCnt[OPT_SUSTAIN] / 2,
    ]);
    return [sH, optFeats];
  }

  function _bcExtractDraftCandsV2(draft, playerId, validIds) {
    const data = draft.data;
    const own = draft.picks[playerId].map((id) => data.getPokemon(id));
    let oppCount = 0;
    for (let o = 0; o < draft.picks.length; o++) if (o !== playerId) oppCount += draft.picks[o].length;
    const ownWeak = new Set();
    for (const op of own) for (const w of data.weaknessesOf(op.type)) ownWeak.add(w);
    const ctx = [
      draft.pickIndex / Math.max(1, draft.snakeOrder.length - 1),
      own.length / Math.max(1, draft.teamSize || 3),
      oppCount / 12,
      own.some((p) => p.moves.some((m) => m.isHeal)) ? 1 : 0,
      own.some((p) => p.moves.some((m) => m.isShield)) ? 1 : 0,
      own.some((p) => p.moves.some((m) => m.isAoE)) ? 1 : 0,
      own.some((p) => p.moves.some((m) => m.effects && m.effects.sleep)) ? 1 : 0,
      own.some((p) => p.moves.some((m) => m.effects && m.effects.poison)) ? 1 : 0,
      own.some((p) => p.moves.some((m) => m.effects && m.effects.burn)) ? 1 : 0,
    ];
    return validIds.map((pid) => {
      const base = extractDraftFeatures(draft, playerId, pid);
      const p = data.getPokemon(pid);
      const hasPsn = p.moves.some((m) => m.effects && m.effects.poison) ? 1 : 0;
      const hasBrn = p.moves.some((m) => m.effects && m.effects.burn) ? 1 : 0;
      const hasLs = p.moves.some((m) => Number(m.effects && m.effects.lifesteal_ratio || 0) > 0) ? 1 : 0;
      const hasRc = p.moves.some((m) => Number(m.effects && m.effects.recoil_ratio || 0) > 0) ? 1 : 0;
      const sharedWk = data.weaknessesOf(p.type).filter((w) => ownWeak.has(w)).length / 3;
      return ctx.concat(base, [hasPsn, hasBrn, hasLs, hasRc, sharedWk]);
    });
  }

  class BitConjurerAgent {
    constructor(name, modelJson, deterministic = true) {
      this.name = name;
      this.deterministic = deterministic;
      this.compatible = Boolean(modelJson && modelJson.format === HIER_PPO_FORMAT && modelJson.weights);
      this.w = this.compatible ? modelJson.weights : null;
      this._plan = new _BCRoundPlan();
    }
    _pick(valid, scores, rng) {
      if (this.deterministic) {
        let bk = 0; for (let k = 1; k < scores.length; k++) if (scores[k] > scores[bk]) bk = k;
        return valid[bk];
      }
      let maxS = -Infinity; for (const s of scores) if (s > maxS) maxS = s;
      const exps = scores.map((s) => Math.exp(Math.max(-30, Math.min(30, s - maxS))));
      const sum = exps.reduce((a, b) => a + b, 0) || 1;
      const r = rng(); let acc = 0;
      for (let k = 0; k < exps.length; k++) { acc += exps[k] / sum; if (r <= acc) return valid[k]; }
      return valid[valid.length - 1];
    }
    selectDraftPick(draft, playerId, mask, rng) {
      const valid = legalIndices(mask).filter((i) => i < draft.data.poolSize);
      if (valid.length <= 1 || !this.compatible) return randChoice(valid, rng);
      const cands = _bcExtractDraftCandsV2(draft, playerId, valid);
      const w = this.w;
      const scores = cands.map((cf) => {
        const skip = dot(w.d_skip, cf);
        let h = _matVecTanh(cf, w.dm0);
        h = _matVecTanh(h, w.dm2);
        return skip + _matVecLin(h, w.dm4)[0];
      });
      return this._pick(valid, scores, rng);
    }
    selectSlotAction(battle, side, actorSlot, mask, rng) {
      this._plan.ensureFresh(battle, side, actorSlot);
      const validAll = legalIndices(mask);
      if (validAll.length <= 1 || !this.compatible) {
        const idx = validAll.length === 1 ? validAll[0] : randChoice(validAll, rng);
        this._plan.record(battle, side, actorSlot, OPT_REST, idx);
        return decodeSlotAction(idx, actorSlot);
      }
      const [optMask, optActs] = _bcBuildOptionMasks(battle, side, actorSlot, mask);
      const baseS = extractStateFeatures(battle, side);
      const [sH, optFeats] = _bcExtractManagerAndOptFeats(battle, side, actorSlot, baseS, optActs, this._plan);
      const w = this.w;

      let mh = _matVecTanh(sH, w.mse0);
      mh = _matVecTanh(mh, w.mse2);
      const legalOpts = [];
      const optScores = [];
      for (let o = 0; o < NUM_OPTS; o++) {
        if (!optMask[o]) continue;
        legalOpts.push(o);
        const skip = dot(w.m_skip, optFeats[o]);
        const inp = mh.concat(optFeats[o], w.m_oe[o]);
        const h1 = _matVecTanh(inp, w.mmlp0);
        optScores.push(skip + _matVecLin(h1, w.mmlp2)[0]);
      }
      const optId = this._pick(legalOpts, optScores, rng);
      const aValid = optActs[optId];
      let idx;
      if (aValid.length === 1) {
        idx = aValid[0];
      } else {
        const wh0 = _matVecTanh(baseS.concat(w.w_oe[optId]), w.wse0);
        const wh = _matVecTanh(wh0, w.wse2);
        const ob = w.w_ob[optId];
        const aScores = aValid.map((ai) => {
          const af = _bcExtractWorkerActionFeats(battle, side, actorSlot, ai, this._plan);
          const skip = dot(w.w_skip, af) + dot(ob, af);
          const h1 = _matVecTanh(wh.concat(af), w.wmlp0);
          return skip + _matVecLin(h1, w.wmlp2)[0];
        });
        idx = this._pick(aValid, aScores, rng);
      }
      this._plan.record(battle, side, actorSlot, optId, idx);
      return decodeSlotAction(idx, actorSlot);
    }
  }

  return {
    DRAFT_ACTION_COUNT, TEAM_SIZE, BATTLE_ACTION_OFFSET, REST_ACTION_INDEX, TOTAL_ACTION_COUNT, OBS_DIM, A2C_FORMAT, HIER_PPO_FORMAT,
    buildGameData, encodeSlotAction, decodeSlotAction, computeDraftMask, computeSlotMask, legalIndices,
    DraftManager, Battle, Tournament, encodeDraftObservation, encodeSlotObservation, collectTeamActions,
    extractStateFeatures, extractActionFeatures, extractDraftFeatures,
    RandomAgent, HeuristicBot, RLAgent, BitConjurerAgent,
  };
});

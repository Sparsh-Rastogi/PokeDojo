// Unified game adapter:
// - mode "web": calls the local Python HTTP API (/api/*) served by `python main.py web`
// - mode "docs": runs completely client-side using docs/engine.js + data/ + models/

const BUILD_MODE = import.meta.env.MODE === 'docs' ? 'docs' : 'web';

function apiCall(path, body) {
  return fetch(
    path,
    body !== undefined
      ? {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(body),
        }
      : undefined
  ).then(async (res) => {
    const data = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(data.error || `Request failed (${res.status})`);
    return data;
  });
}

// --- Static browser adapter (uses window.PokeDojo loaded from ./engine.js) ---
function createStaticEngine() {
  let PD = null;
  let DATA = null;
  let MODELS = {};
  let S = {
    screen: 'menu',
    mode: 'tournament',
    players: [],
    playerNames: [],
    draft: null,
    tournament: null,
    battle: null,
    humanSide: 0,
    matchPair: null,
    oppName: '',
    log: [],
    outcome: null,
  };

  function loadScript(src) {
    return new Promise((resolve, reject) => {
      if (window.PokeDojo) {
        resolve(window.PokeDojo);
        return;
      }
      const el = document.createElement('script');
      el.src = src;
      el.onload = () => resolve(window.PokeDojo);
      el.onerror = () => reject(new Error(`Failed to load ${src}`));
      document.head.appendChild(el);
    });
  }

  function modelLabel(tier) {
    if (tier === 'bitconjurer') {
      return MODELS.bitconjurer && MODELS.bitconjurer.format === PD.HIER_PPO_FORMAT ? 'hier_ppo_v6' : 'random fallback';
    }
    return MODELS[tier] && MODELS[tier].format === PD.A2C_FORMAT ? 'trained' : 'random fallback';
  }

  function makeOpponent(tier, label) {
    if (tier === 'random') return new PD.RandomAgent(label || 'Random Bot');
    if (tier === 'heuristic') return new PD.HeuristicBot(label || 'Heuristic Bot');
    if (tier === 'bitconjurer') {
      const m = MODELS.bitconjurer;
      if (m && m.format === PD.HIER_PPO_FORMAT) return new PD.BitConjurerAgent(label || 'RL-BitConjurer', m, true);
      return new PD.RandomAgent(label || 'RL-BitConjurer (untrained)');
    }
    const m = MODELS[tier];
    if (m && m.format === PD.A2C_FORMAT) return new PD.RLAgent(label || `RL-${tier}`, m, false);
    return new PD.RandomAgent(label || `${label || 'RL'} (untrained)`);
  }

  function serializePokemon(p) {
    return {
      id: p.id,
      name: p.name,
      type: p.type,
      hp: p.hp,
      max_hp: p.max_hp,
      hp_pct: p.max_hp > 0 ? Math.round((p.hp / p.max_hp) * 1000) / 10 : 0,
      stamina: p.stamina,
      max_stamina: DATA.config.stamina.max,
      speed: p.speed,
      alive: p.hp > 0,
      sleeping: p.sleep_turns > 0,
      sleep_turns: p.sleep_turns,
      cooldowns: p.cooldowns.slice(),
      burn: p.burn ? { duration: p.burn.duration, dot: p.burn.dot_damage } : null,
      poison: p.poison ? { duration: p.poison.duration, dot: p.poison.dot_damage } : null,
      shield: p.shield ? { duration: p.shield.duration } : null,
      moves: p.moves.map((m) => ({
        slot: m.slot,
        name: m.name,
        type: m.type,
        category: m.category,
        target: m.target,
        base_damage: m.base_damage,
        heal_amount: m.heal_amount,
        stamina_cost: m.stamina_cost,
        cooldown: m.cooldown,
        effects: m.effects || {},
        description: m.description || '',
      })),
    };
  }

  function serializeState() {
    const payload = {
      screen: S.screen,
      mode: S.mode,
      type_chart: DATA.typeChart,
      catalog: DATA.pokemon.map((p) => ({
        id: p.id,
        slug: p.slug,
        name: p.name,
        type: p.type,
        hp: p.hp,
        speed: p.speed,
        role: p.role,
        notes: p.notes,
        super_effective_vs: DATA.typeChart[p.type].super_effective.slice(),
        weak_to: DATA.weaknessesOf(p.type),
        moves: p.moves.map((m) => ({
          slot: m.slot,
          name: m.name,
          type: m.type,
          category: m.category,
          base_damage: m.base_damage,
          heal_amount: m.heal_amount,
          stamina_cost: m.stamina_cost,
          cooldown: m.cooldown,
          effects: m.effects || {},
          description: m.description || '',
        })),
      })),
      player_names: S.playerNames.slice(),
      config: {
        team_size: DATA.config.battle.team_size,
        turn_cap: DATA.config.battle.turn_cap,
        max_stamina: DATA.config.stamina.max,
        acting_regen: DATA.config.stamina.acting_regen,
        sleep_regen: DATA.config.stamina.sleep_regen,
        rest_regen: DATA.config.stamina.rest_regen,
        coef_base: DATA.config.stamina.coef_base,
        coef_divisor: DATA.config.stamina.coef_divisor,
        shield_multiplier: DATA.config.battle.shield_multiplier,
      },
      models: {
        low: modelLabel('low'),
        medium: modelLabel('medium'),
        large: modelLabel('large'),
        bitconjurer: modelLabel('bitconjurer'),
      },
    };

    if (S.draft) {
      const picked_by = {};
      for (const [playerId, pid] of S.draft.pickHistory) picked_by[String(pid)] = playerId;
      payload.draft = {
        pick_index: S.draft.pickIndex,
        total_picks: S.draft.snakeOrder.length,
        snake_order: S.draft.snakeOrder.slice(),
        current_player: S.draft.currentPlayer,
        picked_by,
        picks: S.draft.picks.map((t) => t.slice()),
        available_ids: S.draft.availableIds ? S.draft.availableIds.slice() : [],
        done: S.draft.done,
      };
    }

    if (S.battle) {
      const side = S.humanSide;
      const oppSide = 1 - side;
      const own = S.battle.teams[side];
      const opp = S.battle.teams[oppSide];
      const slot_actions = [];
      if (!S.battle.done) {
        for (let slot = 0; slot < own.length; slot++) {
          const actor = own[slot];
          const valid = PD.legalIndices(S.battle.slotActionMask(side, slot));
          const acts = valid.map((idx) => {
            if (idx === PD.REST_ACTION_INDEX) {
              return { action_index: idx, is_rest: true, target_name: '', type_mod: null };
            }
            const act = PD.decodeSlotAction(idx, slot);
            const move = actor.moves[act.moveSlot];
            let target_name = '';
            let type_mod = null;
            if (move.isAoE) target_name = 'All enemies';
            else if (move.isHeal || move.isShield) {
              const a = own[act.targetSlot];
              target_name = act.targetSlot === slot ? `${a.name} (self)` : a.name;
            } else if (move.isStatus) {
              target_name = opp[act.targetSlot].name;
            } else {
              const e = opp[act.targetSlot];
              target_name = e.name;
              type_mod = DATA.typeModifier(move.type, e.type);
            }
            return {
              action_index: idx,
              is_rest: false,
              move_slot: act.moveSlot,
              target_slot: act.targetSlot,
              target_name,
              type_mod,
            };
          });
          slot_actions.push(acts);
        }
      }

      payload.battle = {
        round_number: S.battle.roundNumber,
        turn_cap: DATA.config.battle.turn_cap,
        opponent_name: S.oppName,
        own_team: own.map(serializePokemon),
        opp_team: opp.map(serializePokemon),
        slot_actions,
        log: S.log.slice(),
        done: S.battle.done,
        outcome: S.outcome,
      };
    }

    if (S.tournament) {
      payload.tournament = {
        matches_played: S.tournament.records.length,
        total_matches: S.tournament.schedule.length,
        done: S.tournament.records.length >= S.tournament.schedule.length,
        records: S.tournament.records.map((r) => ({
          name_a: S.playerNames[r.player_a],
          name_b: S.playerNames[r.player_b],
          winner_name: r.is_draw ? 'Draw' : S.playerNames[r.winner],
          rounds: r.rounds,
          hp_pct_a: Math.round((r.hp_pct_a / 3) * 1000) / 10,
          hp_pct_b: Math.round((r.hp_pct_b / 3) * 1000) / 10,
        })),
        standings: S.tournament.standings().map((s) => ({
          rank: s.rank,
          player_id: s.player_id,
          name: s.name,
          points: s.points,
          wins: s.wins,
          draws: s.draws,
          losses: s.losses,
          hp_pct: Math.round((s.total_hp_pct / 3) * 1000) / 10,
          team: s.team_ids.map((id) => DATA.getPokemon(id).name),
        })),
      };
    }

    return payload;
  }

  function startBattle(pa, pb) {
    S.matchPair = [pa, pb];
    S.humanSide = pa === 0 ? 0 : 1;
    S.oppName = S.playerNames[pa === 0 ? pb : pa];
    S.battle = new PD.Battle(DATA, S.draft.picks[pa], S.draft.picks[pb], Math.random);
    S.log = [];
    S.outcome = null;
    S.screen = 'battle';
  }

  function advanceTournament() {
    const teams = S.draft.getAllTeams();
    while (S.tournament.records.length < S.tournament.schedule.length) {
      const [pa, pb] = S.tournament.schedule[S.tournament.records.length];
      if (pa === 0 || pb === 0) {
        startBattle(pa, pb);
        return;
      }
      const b = new PD.Battle(DATA, teams[pa], teams[pb], Math.random);
      while (!b.done) {
        b.stepRound(
          PD.collectTeamActions(b, 0, S.players[pa]),
          PD.collectTeamActions(b, 1, S.players[pb])
        );
      }
      S.tournament.recordMatch(pa, pb, b.winner, b.isDraw, b.roundNumber, b.teamHpPctSum(0), b.teamHpPctSum(1));
    }
    S.battle = null;
    S.screen = 'standings';
  }

  function advanceAiDraft() {
    while (!S.draft.done && S.draft.currentPlayer !== 0) {
      const pid = S.draft.currentPlayer;
      S.draft.makePick(S.players[pid].selectDraftPick(S.draft, pid, S.draft.actionMask(), Math.random));
    }
    if (S.draft.done) {
      if (S.mode === 'quick') startBattle(0, 1);
      else {
        S.tournament = new PD.Tournament(DATA, S.playerNames, S.draft.getAllTeams(), Math.random);
        advanceTournament();
      }
    }
  }

  async function ensureLoaded() {
    if (DATA) return;
    PD = await loadScript('./engine.js');
    const [pokeJson, cfgJson, low, med, large, bitconjurer] = await Promise.all([
      fetch('./data/pokemon.json').then((r) => r.json()),
      fetch('./data/config.json').then((r) => r.json()),
      fetch('./models/rl_low.json').then((r) => (r.ok ? r.json() : null)).catch(() => null),
      fetch('./models/rl_medium.json').then((r) => (r.ok ? r.json() : null)).catch(() => null),
      fetch('./models/rl_large.json').then((r) => (r.ok ? r.json() : null)).catch(() => null),
      fetch('./models/rl_bitconjurer.json').then((r) => (r.ok ? r.json() : null)).catch(() => null),
    ]);
    DATA = PD.buildGameData(pokeJson, cfgJson);
    MODELS = { low, medium: med, large, bitconjurer };
  }

  return {
    modeLabel: 'STATIC',
    async getState() {
      await ensureLoaded();
      return serializeState();
    },
    async newGame(mode, opponent = 'heuristic') {
      await ensureLoaded();
      S.mode = mode === 'quick' ? 'quick' : 'tournament';
      S.battle = null;
      S.tournament = null;
      S.log = [];
      S.outcome = null;
      S.matchPair = null;
      if (S.mode === 'quick') {
        const opp = makeOpponent(opponent);
        S.players = [null, opp];
        S.playerNames = ['You', opp.name];
        S.draft = new PD.DraftManager(DATA, [0, 1, 1, 0, 0, 1], 2);
      } else {
        S.players = [
          null,
          makeOpponent('heuristic', 'Heuristic Bot'),
          makeOpponent('low', 'RL-Low (P3)'),
          makeOpponent('medium', 'RL-Medium (P4)'),
          makeOpponent('large', 'RL-Large (P5)'),
        ];
        S.playerNames = S.players.map((p, i) => (i === 0 ? 'You (P1)' : p.name));
        S.draft = new PD.DraftManager(DATA);
      }
      S.screen = 'draft';
      advanceAiDraft();
      return serializeState();
    },
    async draftPick(pokemon_id) {
      await ensureLoaded();
      if (S.screen !== 'draft' || !S.draft || S.draft.done || S.draft.currentPlayer !== 0) {
        throw new Error('Not your turn to draft.');
      }
      S.draft.makePick(pokemon_id);
      advanceAiDraft();
      return serializeState();
    },
    async battleRound(actions) {
      await ensureLoaded();
      if (!S.battle || S.battle.done) throw new Error('No active battle.');
      const side = S.humanSide;
      const oppSide = 1 - side;
      const oppId = side === 0 ? S.matchPair[1] : S.matchPair[0];
      const oppActs = PD.collectTeamActions(S.battle, oppSide, S.players[oppId], Math.random);
      const res = side === 0 ? S.battle.stepRound(actions, oppActs) : S.battle.stepRound(oppActs, actions);
      S.log.push({
        round: res.round_number,
        events: res.events.map((ev) => ({
          kind: ev.kind,
          side: ev.side,
          message: ev.message,
          data: ev.data || {},
        })),
      });
      if (res.done) {
        S.outcome = {
          label: res.is_draw ? 'Draw!' : res.winner === side ? 'Victory!' : `${S.oppName} Wins!`,
          is_draw: res.is_draw,
          human_won: res.is_draw ? null : res.winner === side,
          rounds: res.round_number,
          own_hp_pct: Math.round(S.battle.teamHpPct(side) * 1000) / 10,
          opp_hp_pct: Math.round(S.battle.teamHpPct(oppSide) * 1000) / 10,
        };
        if (S.mode === 'tournament' && S.tournament) {
          const [pa, pb] = S.matchPair;
          S.tournament.recordMatch(
            pa,
            pb,
            res.winner,
            res.is_draw,
            res.round_number,
            S.battle.teamHpPctSum(0),
            S.battle.teamHpPctSum(1)
          );
        }
      }
      return serializeState();
    },
    async tournamentNext() {
      await ensureLoaded();
      if (S.tournament && (!S.battle || S.battle.done)) advanceTournament();
      return serializeState();
    },
    async reset() {
      await ensureLoaded();
      S.screen = 'menu';
      S.draft = null;
      S.tournament = null;
      S.battle = null;
      S.log = [];
      S.outcome = null;
      S.matchPair = null;
      return serializeState();
    },
  };
}

const apiEngine = {
  modeLabel: 'LOCAL PY',
  getState: () => apiCall('/api/state'),
  newGame: (mode, opponent) => apiCall('/api/new', { mode, opponent }),
  draftPick: (pokemon_id) => apiCall('/api/draft', { pokemon_id }),
  battleRound: (actions) => apiCall('/api/battle/round', { actions }),
  tournamentNext: () => apiCall('/api/tournament/next', {}),
  reset: () => apiCall('/api/reset', {}),
};

export const gameEngine = BUILD_MODE === 'docs' ? createStaticEngine() : apiEngine;
export const IS_STATIC_MODE = BUILD_MODE === 'docs';

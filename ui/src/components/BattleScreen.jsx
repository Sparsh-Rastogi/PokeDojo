import React, { useState, useEffect, useRef, useMemo } from 'react';
import PokemonSprite from './PokemonSprite.jsx';
import TypeBadge from './TypeBadge.jsx';
import StatusTags from './StatusTags.jsx';
import { getMoveSummaryPill, getMoveMiniTags } from '../data/moveInfo.js';
import { getTypeMeta } from '../data/sprites.js';
import { sfx } from '../engine/sfx.js';

const REST_ACTION_INDEX = 30;

function hpBarClass(pct) {
  if (pct > 50) return 'hp-good';
  if (pct > 25) return 'hp-mid';
  return 'hp-low';
}

function parseTargetFromMessage(msg, side, ownNames, oppNames) {
  const mUsed = msg.match(/^(.+?) used (.+?) on (.+?)(?: for (\d+) dmg| \(\+(\d+) HP\))/);
  if (mUsed) {
    return {
      actor: mUsed[1],
      move: mUsed[2],
      target: mUsed[3],
      damage: mUsed[4] ? Number(mUsed[4]) : null,
      heal: mUsed[5] ? Number(mUsed[5]) : null,
    };
  }
  const mKo = msg.match(/^(.+?) fainted/);
  if (mKo) return { ko: mKo[1] };
  const mBurn = msg.match(/^(.+?) took (\d+) burn damage/);
  if (mBurn) return { target: mBurn[1], damage: Number(mBurn[2]), dot: 'burn' };
  const mPsn = msg.match(/^(.+?) took (\d+) poison damage/);
  if (mPsn) return { target: mPsn[1], damage: Number(mPsn[2]), dot: 'poison' };
  const mDrain = msg.match(/^(.+?) drained (\d+) HP/);
  if (mDrain) return { target: mDrain[1], heal: Number(mDrain[2]) };
  const mRecoil = msg.match(/^(.+?) took (\d+) recoil damage/);
  if (mRecoil) return { target: mRecoil[1], damage: Number(mRecoil[2]) };
  const mShd = msg.match(/^(.+?) shielded (.+?) with/);
  if (mShd) return { actor: mShd[1], target: mShd[2], shield: true };
  const mSlp = msg.match(/^(.+?) used .+? — (.+?) fell asleep/);
  if (mSlp) return { actor: mSlp[1], target: mSlp[2], status: 'SLP' };
  const mPsnInf = msg.match(/^(.+?) used .+? — (.+?) was poisoned/);
  if (mPsnInf) return { actor: mPsnInf[1], target: mPsnInf[2], status: 'PSN' };
  const mBrnInf = msg.match(/^(.+?) was burned/);
  if (mBrnInf) return { target: mBrnInf[1], status: 'BRN' };
  return {};
}

export default function BattleScreen({
  state,
  onExecuteRound,
  onTournamentNext,
  onReset,
  onShowMoveInfo,
  loading,
  muted,
  onToggleMute,
}) {
  const b = state.battle;
  const t = state.tournament;
  const own = b.own_team;
  const opp = b.opp_team;
  const cfg = state.config;
  const typeChart = state.type_chart;

  const [queued, setQueued] = useState([null, null, null]);
  const [activeSlot, setActiveSlot] = useState(0);
  const [pendingMoveSlot, setPendingMoveSlot] = useState(null);
  const [showLog, setShowLog] = useState(false);
  const [unreadLog, setUnreadLog] = useState(false);

  // Visual playback state
  const [playing, setPlaying] = useState(false);
  const [ticker, setTicker] = useState('');
  const [animMap, setAnimMap] = useState({}); // key: "own-0" | "opp-1" -> className
  const [popups, setPopups] = useState([]); // { id, side, slot, text, kind }
  const lastLogLenRef = useRef(b.log.length);
  const popupIdRef = useRef(1);
  const timeoutsRef = useRef([]);

  const clearTimers = () => {
    timeoutsRef.current.forEach((id) => clearTimeout(id));
    timeoutsRef.current = [];
  };

  useEffect(() => () => clearTimers(), []);

  // Reset queue & active slot on fresh round or new battle
  useEffect(() => {
    const nextQ = [null, null, null];
    let firstNeed = -1;
    if (!b.done) {
      own.forEach((p, slot) => {
        if (!p.alive || p.sleeping) {
          nextQ[slot] = REST_ACTION_INDEX;
        } else if (firstNeed === -1) {
          firstNeed = slot;
        }
      });
    }
    setQueued(nextQ);
    setPendingMoveSlot(null);
    setActiveSlot(firstNeed === -1 ? 0 : firstNeed);
  }, [b.round_number, b.done, b.opponent_name]);

  // Animate newly arrived round events
  useEffect(() => {
    if (b.log.length <= lastLogLenRef.current) {
      lastLogLenRef.current = b.log.length;
      return;
    }
    const latest = b.log[b.log.length - 1];
    lastLogLenRef.current = b.log.length;
    if (!showLog) setUnreadLog(true);
    if (!latest || !latest.events.length) return;

    clearTimers();
    setPlaying(true);

    const findSlotByName = (name) => {
      if (!name) return null;
      const oIdx = own.findIndex((p) => p.name === name);
      if (oIdx !== -1) return { side: 'own', slot: oIdx };
      const eIdx = opp.findIndex((p) => p.name === name);
      if (eIdx !== -1) return { side: 'opp', slot: eIdx };
      return null;
    };

    const interesting = latest.events.filter((ev) => ev.kind !== 'sleep' && ev.kind !== 'rest').slice(0, 12);
    const list = interesting.length ? interesting : latest.events.slice(0, 6);
    const stepMs = Math.max(240, Math.min(390, Math.floor(2400 / Math.max(1, list.length))));

    list.forEach((ev, idx) => {
      const tid = setTimeout(() => {
        setTicker(ev.message);
        const parsed = { ...(ev.data || {}), ...parseTargetFromMessage(ev.message, ev.side) };
        const actorPos = findSlotByName(parsed.actor);
        const targetPos = findSlotByName(parsed.target || parsed.pokemon || parsed.ko);

        const nextAnim = {};
        if (actorPos && parsed.damage) {
          nextAnim[`${actorPos.side}-${actorPos.slot}`] = actorPos.side === 'own' ? 'anim-lunge-up' : 'anim-lunge-down';
        }
        if (targetPos) {
          const key = `${targetPos.side}-${targetPos.slot}`;
          if (ev.kind === 'ko' || parsed.ko) {
            nextAnim[key] = 'anim-ko';
            sfx.ko();
            spawnPopup(targetPos.side, targetPos.slot, 'FAINTED!', 'ko');
          } else if (parsed.damage) {
            nextAnim[key] = 'anim-hit';
            if (ev.message.includes('(SE') || ev.message.includes('CRIT')) sfx.superEffective();
            else sfx.hit();
            const label = ev.message.includes('CRIT')
              ? `-${parsed.damage}! CRIT`
              : ev.message.includes('(SE')
                ? `-${parsed.damage} SE!`
                : `-${parsed.damage}`;
            spawnPopup(targetPos.side, targetPos.slot, label, ev.message.includes('CRIT') ? 'crit' : 'dmg');
          } else if (parsed.heal) {
            nextAnim[key] = 'anim-heal';
            sfx.heal();
            spawnPopup(targetPos.side, targetPos.slot, `+${parsed.heal} HP`, 'heal');
          } else if (parsed.shield || ev.message.includes('shielded')) {
            nextAnim[key] = 'anim-shield';
            sfx.shield();
            spawnPopup(targetPos.side, targetPos.slot, 'SHIELD!', 'shield');
          } else if (parsed.status || ev.kind === 'status') {
            nextAnim[key] = 'anim-status';
            sfx.status();
            spawnPopup(targetPos.side, targetPos.slot, parsed.status || 'STATUS', 'status');
          }
        }
        setAnimMap(nextAnim);
      }, idx * stepMs);
      timeoutsRef.current.push(tid);
    });

    const endId = setTimeout(() => {
      setAnimMap({});
      setPlaying(false);
      if (b.done && b.outcome) {
        if (b.outcome.human_won === true) sfx.victory();
        else if (b.outcome.human_won === false) sfx.defeat();
      }
    }, list.length * stepMs + 280);
    timeoutsRef.current.push(endId);
  }, [b.log.length]);

  const spawnPopup = (side, slot, text, kind) => {
    const id = popupIdRef.current++;
    setPopups((prev) => [...prev.slice(-6), { id, side, slot, text, kind }]);
    const tid = setTimeout(() => {
      setPopups((prev) => prev.filter((p) => p.id !== id));
    }, 850);
    timeoutsRef.current.push(tid);
  };

  // Actions grouped by move slot for the active Pokemon
  const activeActor = own[activeSlot];
  const activeActions = b.slot_actions?.[activeSlot] || [];

  const moveGroups = useMemo(() => {
    const byMove = {};
    let restAction = null;
    for (const a of activeActions) {
      if (a.is_rest) restAction = a;
      else {
        if (!byMove[a.move_slot]) byMove[a.move_slot] = [];
        byMove[a.move_slot].push(a);
      }
    }
    return { byMove, restAction };
  }, [activeActions]);

  const readyCount = queued.filter((x) => x !== null).length;
  const allReady = readyCount === 3;

  // Map queued action back to readable summary per slot
  const getQueuedSummary = (slot) => {
    const q = queued[slot];
    if (q === null) return null;
    const p = own[slot];
    if (!p.alive) return 'KO';
    if (p.sleeping) return 'SLEEP';
    if (q === REST_ACTION_INDEX) return 'REST';
    const act = (b.slot_actions?.[slot] || []).find((a) => a.action_index === q);
    if (!act) return 'SET';
    const m = p.moves[act.move_slot];
    return `${m.name}`;
  };

  // Get valid target options for currently selected pending move
  const pendingTargets = useMemo(() => {
    if (pendingMoveSlot === null) return [];
    return moveGroups.byMove[pendingMoveSlot] || [];
  }, [pendingMoveSlot, moveGroups]);

  const pendingMove = pendingMoveSlot !== null ? activeActor?.moves?.[pendingMoveSlot] : null;
  const pendingTargetSide =
    pendingMove && (pendingMove.category === 'heal' || pendingMove.category === 'shield') ? 'own' : 'opp';

  const commitSlotAction = (slot, actionIndex) => {
    const nextQ = queued.slice();
    nextQ[slot] = actionIndex;
    setQueued(nextQ);
    setPendingMoveSlot(null);
    sfx.select();

    // Auto-advance to next living awake unqueued slot
    for (let offset = 1; offset <= 3; offset++) {
      const candidate = (slot + offset) % 3;
      if (own[candidate]?.alive && !own[candidate]?.sleeping && nextQ[candidate] === null) {
        setActiveSlot(candidate);
        return;
      }
    }
  };

  const handleMoveClick = (moveSlot) => {
    if (b.done || playing || loading || !activeActor?.alive || activeActor?.sleeping) return;
    const options = moveGroups.byMove[moveSlot] || [];
    if (!options.length) return;
    if (options.length === 1) {
      commitSlotAction(activeSlot, options[0].action_index);
    } else {
      sfx.click();
      setPendingMoveSlot((prev) => (prev === moveSlot ? null : moveSlot));
    }
  };

  const handleSpriteTargetClick = (side, slot) => {
    if (pendingMoveSlot === null || side !== pendingTargetSide) return;
    const match = pendingTargets.find((a) => a.target_slot === slot);
    if (match) commitSlotAction(activeSlot, match.action_index);
  };

  const handleExecute = () => {
    if (!allReady || loading || playing || b.done) return;
    sfx.select();
    setPendingMoveSlot(null);
    onExecuteRound(queued);
  };

  // Keyboard shortcuts
  useEffect(() => {
    const onKey = (e) => {
      if (e.target.tagName === 'INPUT' || e.target.tagName === 'SELECT') return;
      if (e.key === '1' || e.key === '2' || e.key === '3') {
        handleMoveClick(Number(e.key) - 1);
      } else if ((e.key === '4' || e.key.toLowerCase() === 'r') && moveGroups.restAction && !b.done && !playing) {
        commitSlotAction(activeSlot, REST_ACTION_INDEX);
      } else if (e.key === 'Enter' && allReady && !b.done && !playing && !loading) {
        handleExecute();
      } else if (e.key === 'Tab' && !b.done) {
        e.preventDefault();
        for (let offset = 1; offset <= 3; offset++) {
          const cand = (activeSlot + offset) % 3;
          if (own[cand]?.alive && !own[cand]?.sleeping) {
            setActiveSlot(cand);
            setPendingMoveSlot(null);
            break;
          }
        }
      }
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  });

  // Compute current target for damage estimate in Move Info modal
  const openMoveInfo = (e, move, moveSlot = null) => {
    e.stopPropagation();
    sfx.info();
    let sampleTarget = null;
    if (move && (move.category === 'single_attack' || move.category === 'aoe_attack')) {
      const queuedIdx = queued[activeSlot];
      const queuedAct =
        moveSlot !== null && queuedIdx !== null && queuedIdx !== REST_ACTION_INDEX
          ? activeActions.find((a) => a.action_index === queuedIdx && a.move_slot === moveSlot)
          : null;
      if (queuedAct) sampleTarget = opp[queuedAct.target_slot];
      else sampleTarget = opp.find((p) => p.alive) || null;
    }
    onShowMoveInfo({ move, actor: activeActor, target: sampleTarget });
  };

  const matchLabel =
    state.mode === 'tournament' && t
      ? `MATCH ${Math.min(t.matches_played + (b.done ? 0 : 1), t.total_matches)}/${t.total_matches}`
      : 'QUICK 3V3';

  const roundNum = Math.min(b.round_number + (b.done ? 0 : 1), b.turn_cap);

  const renderArenaUnit = (p, slot, side) => {
    const isOwn = side === 'own';
    const targetableAct =
      !b.done && pendingMoveSlot !== null && pendingTargetSide === side
        ? pendingTargets.find((a) => a.target_slot === slot)
        : null;
    const isTargetable = Boolean(targetableAct);
    const isActiveActor = isOwn && !b.done && slot === activeSlot && p.alive && !p.sleeping;
    const stPct = Math.round((p.stamina / p.max_stamina) * 100);
    const unitPopups = popups.filter((pop) => pop.side === side && pop.slot === slot);
    const animClass = animMap[`${side}-${slot}`] || '';

    // Check if player has queued this enemy as a target by any living Pokemon
    let incomingCount = 0;
    if (!isOwn && !b.done) {
      queued.forEach((qIdx, qSlot) => {
        if (qIdx === null || qIdx === REST_ACTION_INDEX || !own[qSlot]?.alive) return;
        const act = (b.slot_actions?.[qSlot] || []).find((a) => a.action_index === qIdx);
        if (!act) return;
        const mv = own[qSlot].moves[act.move_slot];
        if (mv.category === 'aoe_attack' || (mv.category === 'single_attack' && act.target_slot === slot)) {
          incomingCount += 1;
        }
      });
    }

    const effTag =
      targetableAct && targetableAct.type_mod !== null
        ? targetableAct.type_mod > 1.01
          ? { text: 'SE ×1.5', cls: 'se' }
          : targetableAct.type_mod < 0.99
            ? { text: 'NVE ×0.5', cls: 'nve' }
            : { text: '×1.0', cls: 'neu' }
        : null;

    return (
      <div
        key={`${side}-${slot}`}
        className={`arena-slot ${side} ${p.alive ? '' : 'fainted'} ${isTargetable ? 'targetable' : ''} ${
          isActiveActor ? 'active-actor' : ''
        }`}
        onClick={() => isTargetable && handleSpriteTargetClick(side, slot)}
        role={isTargetable ? 'button' : undefined}
        tabIndex={isTargetable ? 0 : undefined}
      >
        {/* Retro compact HUD nameplate */}
        <div className={`unit-hud ${isOwn ? 'own' : 'opp'}`}>
          <div className="uh-top">
            <span className="uh-name">{p.name}</span>
            <TypeBadge type={p.type} compact />
          </div>
          {p.alive ? (
            <>
              <div className="uh-bar-line">
                <span className="uh-lbl">HP</span>
                <div className="uh-track">
                  <span className={`uh-fill ${hpBarClass(p.hp_pct)}`} style={{ width: `${p.hp_pct}%` }} />
                </div>
                <span className="uh-val">
                  {p.hp}/{p.max_hp}
                </span>
              </div>
              <div className="uh-bar-line">
                <span className="uh-lbl">ST</span>
                <div className="uh-track stm">
                  <span className="uh-fill stm-fill" style={{ width: `${stPct}%` }} />
                </div>
                <span className="uh-val">{p.stamina}</span>
              </div>
              <div className="uh-meta">
                <span>SPD {p.speed}</span>
                <StatusTags pokemon={p} />
              </div>
            </>
          ) : (
            <div className="uh-ko">FAINTED</div>
          )}
        </div>

        {/* Sprite pad */}
        <div className={`sprite-stage ${p.shield ? 'has-shield' : ''}`}>
          {isActiveActor && <div className="active-arrow" aria-hidden="true">▼</div>}
          {isTargetable && (
            <div className={`target-reticle ${side === 'own' ? 'ally' : 'enemy'}`}>
              {effTag && <span className={`reticle-eff ${effTag.cls}`}>{effTag.text}</span>}
              <span className="reticle-label">{side === 'own' ? 'SELECT ALLY' : 'TARGET'}</span>
            </div>
          )}
          {incomingCount > 0 && !isTargetable && (
            <div className="focus-pip" title={`${incomingCount} queued attack(s) targeting ${p.name}`}>
              {incomingCount > 1 ? `×${incomingCount} AIM` : 'AIM'}
            </div>
          )}

          <div className={`sprite-actor ${animClass}`}>
            <PokemonSprite name={p.name} type={p.type} back={isOwn} size={isOwn ? 132 : 118} fainted={!p.alive} />
          </div>
          <div className="arena-pad" />

          {p.sleeping && p.alive && (
            <span className="zzz-badge" aria-hidden="true">
              Zzz
            </span>
          )}

          {/* Floating battle popups */}
          {unitPopups.map((pop) => (
            <div key={pop.id} className={`dmg-popup ${pop.kind}`}>
              {pop.text}
            </div>
          ))}
        </div>
      </div>
    );
  };

  return (
    <div className="battle-screen">
      {/* Compact Battle Top Bar */}
      <div className="px-panel battle-hud-bar">
        <div className="bh-left">
          <span className="bh-match">{matchLabel}</span>
          <strong className="bh-vs">
            YOU <em>vs</em> {b.opponent_name}
          </strong>
        </div>
        <div className="bh-center">
          <span className="round-badge">
            ROUND {roundNum} / {b.turn_cap}
          </span>
        </div>
        <div className="bh-right">
          <button
            className="px-btn sm ghost"
            onClick={() => {
              onToggleMute();
            }}
            title={muted ? 'Unmute SFX' : 'Mute SFX'}
          >
            {muted ? 'SFX OFF' : 'SFX ON'}
          </button>
          <button
            className={`px-btn sm ${showLog ? 'active' : ''}`}
            onClick={() => {
              sfx.click();
              setShowLog((v) => !v);
              setUnreadLog(false);
            }}
          >
            LOG{unreadLog && !showLog ? ' •' : ''}
          </button>
          <button
            className="px-btn sm ghost"
            onClick={() => {
              sfx.click();
              onReset();
            }}
          >
            MENU
          </button>
        </div>
      </div>

      {/* Main 2D Pixel Dojo Arena */}
      <section className={`arena-viewport ${b.done ? 'arena-done' : ''}`}>
        <div className="arena-backdrop" aria-hidden="true">
          <div className="pixel-cloud cloud-1" />
          <div className="pixel-cloud cloud-2" />
          <div className="dojo-wall" />
          <div className="dojo-floor">
            <div className="dojo-ring" />
          </div>
        </div>

        {/* Opponent Row */}
        <div className="arena-row opp-row">
          {opp.map((p, slot) => renderArenaUnit(p, slot, 'opp'))}
        </div>

        {/* Player Row */}
        <div className="arena-row own-row">
          {own.map((p, slot) => renderArenaUnit(p, slot, 'own'))}
        </div>

        {/* Retro Narration Ticker */}
        <div className="arena-ticker">
          {ticker ? (
            <span>{ticker}</span>
          ) : pendingMove ? (
            <span className="ticker-prompt">
              Choose target for <strong>{pendingMove.name}</strong> — click a glowing sprite or target button below!
            </span>
          ) : b.done && b.outcome ? (
            <span>{b.outcome.label}</span>
          ) : (
            <span>
              Queue a move for each living Pokémon ({readyCount}/3 ready). Click <strong>i</strong> on any move for details.
            </span>
          )}
        </div>
      </section>

      {/* Bottom Retro RPG Command Deck (OR Outcome Banner) */}
      {b.done && b.outcome ? (
        <div
          className={`px-panel outcome-banner ${
            b.outcome.human_won === true ? 'win' : b.outcome.human_won === false ? 'lose' : 'draw'
          }`}
        >
          <div>
            <span className="eyebrow-tag">
              {b.outcome.human_won === true ? 'VICTORY' : b.outcome.human_won === false ? 'DEFEAT' : 'DRAW'}
            </span>
            <h2>{b.outcome.label}</h2>
            <p>
              {b.outcome.rounds} Rounds · Final HP%: <strong>{b.outcome.own_hp_pct}%</strong> vs{' '}
              <strong>{b.outcome.opp_hp_pct}%</strong>
            </p>
          </div>
          <button
            className="px-btn primary lg"
            disabled={loading}
            onClick={() => {
              sfx.select();
              state.mode === 'tournament' ? onTournamentNext() : onReset();
            }}
          >
            {state.mode === 'tournament'
              ? t.matches_played >= t.total_matches
                ? 'VIEW STANDINGS'
                : 'NEXT MATCH'
              : 'PLAY AGAIN'}
          </button>
        </div>
      ) : (
        <section className="px-panel command-deck">
          {/* Left: Compact Team Selector Tabs */}
          <div className="team-tabs">
            {own.map((p, slot) => {
              const isSel = slot === activeSlot;
              const qSum = getQueuedSummary(slot);
              const disabled = !p.alive || p.sleeping;
              return (
                <button
                  key={slot}
                  type="button"
                  disabled={disabled}
                  className={`team-tab ${isSel ? 'selected' : ''} ${qSum && p.alive ? 'queued' : ''}`}
                  onClick={() => {
                    sfx.click();
                    setActiveSlot(slot);
                    setPendingMoveSlot(null);
                  }}
                >
                  <PokemonSprite name={p.name} type={p.type} size={42} fainted={!p.alive} idle={false} />
                  <div className="tt-text">
                    <span className="tt-name">{p.name}</span>
                    <span className="tt-sub">
                      {!p.alive
                        ? 'FAINTED'
                        : p.sleeping
                          ? `ASLEEP (${p.sleep_turns}R)`
                          : qSum
                            ? `✓ ${qSum}`
                            : 'PICK MOVE'}
                    </span>
                  </div>
                </button>
              );
            })}
          </div>

          {/* Center: Clean 2x2 Moves Grid for ACTIVE Pokemon */}
          <div className="moves-deck">
            <div className="md-header">
              <div className="md-actor">
                <strong>{activeActor?.name}</strong>
                <TypeBadge type={activeActor?.type} compact />
                <span className="md-stm">STM {activeActor?.stamina}/{activeActor?.max_stamina}</span>
              </div>
              {pendingMove && (
                <div className="inline-targets">
                  <span className="it-label">TARGET:</span>
                  {pendingTargets.map((act) => (
                    <button
                      key={act.action_index}
                      type="button"
                      className="px-btn sm target-chip"
                      onClick={() => commitSlotAction(activeSlot, act.action_index)}
                    >
                      {act.target_name}
                      {act.type_mod !== null && act.type_mod > 1.01 && <em className="eff-se"> ×1.5</em>}
                      {act.type_mod !== null && act.type_mod < 0.99 && <em className="eff-nve"> ×0.5</em>}
                    </button>
                  ))}
                  <button
                    type="button"
                    className="px-btn sm ghost"
                    onClick={() => setPendingMoveSlot(null)}
                  >
                    CANCEL
                  </button>
                </div>
              )}
            </div>

            {activeActor && activeActor.alive && !activeActor.sleeping ? (
              <div className="moves-grid-2x2">
                {activeActor.moves.map((m, idx) => {
                  const opts = moveGroups.byMove[idx] || [];
                  const cd = activeActor.cooldowns[idx] || 0;
                  const noStm = activeActor.stamina < m.stamina_cost;
                  const disabled = opts.length === 0 || playing || loading;
                  const isQueuedThis =
                    queued[activeSlot] !== null &&
                    queued[activeSlot] !== REST_ACTION_INDEX &&
                    opts.some((a) => a.action_index === queued[activeSlot]);
                  const isPending = pendingMoveSlot === idx;
                  const meta = getTypeMeta(m.type);
                  const miniTags = getMoveMiniTags(m);

                  return (
                    <div
                      key={m.slot}
                      role="button"
                      tabIndex={disabled ? -1 : 0}
                      aria-disabled={disabled}
                      className={`move-card ${isQueuedThis ? 'selected' : ''} ${isPending ? 'pending' : ''} ${
                        disabled ? 'disabled' : ''
                      }`}
                      style={{ borderLeftColor: meta.bg }}
                      onClick={() => !disabled && handleMoveClick(idx)}
                      onKeyDown={(e) => {
                        if (!disabled && (e.key === 'Enter' || e.key === ' ')) {
                          e.preventDefault();
                          handleMoveClick(idx);
                        }
                      }}
                    >
                      <div className="mc-top-row">
                        <div className="mc-title-line">
                          <span className="mc-key">{idx + 1}</span>
                          <span className="mc-name">{m.name}</span>
                        </div>
                        <button
                          type="button"
                          className="info-btn"
                          title={`What does ${m.name} do?`}
                          aria-label={`Info about ${m.name}`}
                          onClick={(e) => openMoveInfo(e, m, idx)}
                        >
                          i
                        </button>
                      </div>

                      <div className="mc-bottom-row">
                        <TypeBadge type={m.type} compact />
                        <span className="mc-stat">{getMoveSummaryPill(m)}</span>
                        <span className={`mc-cost ${noStm ? 'low' : ''}`}>{m.stamina_cost} STM</span>
                        {cd > 0 && <span className="mc-cd">CD {cd}R</span>}
                        {miniTags.slice(0, 1).map((tg) => (
                          <span key={tg} className="mc-fx-tag">
                            {tg}
                          </span>
                        ))}
                      </div>
                    </div>
                  );
                })}

                {/* Rest Slot (4th card in 2x2) */}
                <div
                  role="button"
                  tabIndex={playing || loading ? -1 : 0}
                  className={`move-card rest-card ${queued[activeSlot] === REST_ACTION_INDEX ? 'selected' : ''}`}
                  onClick={() => !playing && !loading && commitSlotAction(activeSlot, REST_ACTION_INDEX)}
                >
                  <div className="mc-top-row">
                    <div className="mc-title-line">
                      <span className="mc-key">4</span>
                      <span className="mc-name">Rest</span>
                    </div>
                    <button
                      type="button"
                      className="info-btn"
                      title="What does Rest do?"
                      aria-label="Info about Rest"
                      onClick={(e) => openMoveInfo(e, null, null)}
                    >
                      i
                    </button>
                  </div>
                  <div className="mc-bottom-row">
                    <span className="mc-stat good">+{cfg.rest_regen ?? 20} STM</span>
                    <span className="mc-fx-tag">SKIP TURN</span>
                  </div>
                </div>
              </div>
            ) : (
              <div className="deck-idle">All living Pokémon are either asleep or fainted — ready to execute round!</div>
            )}
          </div>

          {/* Right: Execute Action Column */}
          <div className="execute-col">
            <div className="ready-meter">
              <span className="rm-label">QUEUED</span>
              <div className="rm-pips">
                {[0, 1, 2].map((i) => (
                  <span key={i} className={`rm-pip ${queued[i] !== null ? 'on' : ''}`} />
                ))}
              </div>
              <span className="rm-count">{readyCount}/3</span>
            </div>
            <button
              type="button"
              className={`px-btn primary fight-btn ${allReady && !playing ? 'ready-pulse' : ''}`}
              disabled={!allReady || loading || playing}
              onClick={handleExecute}
            >
              {playing ? 'ACTING…' : 'FIGHT!'}
            </button>
          </div>
        </section>
      )}

      {/* Collapsible Battle Log Drawer */}
      {showLog && (
        <div className="log-drawer-backdrop" onClick={() => setShowLog(false)}>
          <aside className="px-panel log-drawer" onClick={(e) => e.stopPropagation()}>
            <div className="ld-head">
              <h3>BATTLE LOG</h3>
              <button className="px-btn sm close-btn" onClick={() => setShowLog(false)}>
                X
              </button>
            </div>
            <div className="ld-body">
              {b.log.length === 0 ? (
                <p className="muted-txt">No rounds played yet. Queue 3 moves and press FIGHT!</p>
              ) : (
                b.log
                  .slice()
                  .reverse()
                  .map((r) => (
                    <div key={r.round} className="ld-round">
                      <strong>ROUND {r.round}</strong>
                      {r.events.map((ev, i) => (
                        <div key={i} className={`ld-ev ${ev.kind}`}>
                          {ev.message}
                        </div>
                      ))}
                    </div>
                  ))
              )}
            </div>
          </aside>
        </div>
      )}
    </div>
  );
}

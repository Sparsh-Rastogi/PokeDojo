import React, { useMemo, useState } from 'react';
import PokemonSprite from './PokemonSprite.jsx';
import TypeBadge from './TypeBadge.jsx';
import { getMoveSummaryPill } from '../data/moveInfo.js';
import { getTypeMeta } from '../data/sprites.js';
import { sfx } from '../engine/sfx.js';

export default function DraftScreen({ state, onPick, onShowMoveInfo, loading }) {
  const [typeFilter, setTypeFilter] = useState('ALL');
  const d = state.draft;
  const catalog = state.catalog;
  const names = state.player_names;

  const byId = useMemo(() => {
    const map = {};
    catalog.forEach((p) => (map[p.id] = p));
    return map;
  }, [catalog]);

  const allTypes = useMemo(() => {
    const set = new Set(catalog.map((p) => p.type));
    return ['ALL', ...Array.from(set).sort()];
  }, [catalog]);

  const filtered = useMemo(() => {
    if (typeFilter === 'ALL') return catalog;
    return catalog.filter((p) => p.type === typeFilter);
  }, [catalog, typeFilter]);

  const myTurn = !d.done && d.current_player === 0;
  const pickNum = Math.min(d.pick_index + 1, d.total_picks);

  return (
    <div className="draft-screen">
      <div className="px-panel draft-top">
        <div className="draft-head-row">
          <div>
            <span className="eyebrow-tag">SNAKE DRAFT</span>
            <h2>
              PICK {pickNum} / {d.total_picks}
            </h2>
          </div>
          <div className={`turn-pill ${myTurn ? 'yours' : ''}`}>
            {myTurn ? '▶ YOUR TURN — CHOOSE 1' : 'WAITING FOR RIVALS…'}
          </div>
        </div>

        <div className="snake-track" aria-label="Snake draft order">
          {d.snake_order.map((pid, idx) => {
            const cls = idx < d.pick_index ? 'done' : idx === d.pick_index ? 'active' : '';
            const me = pid === 0 ? 'me' : '';
            return (
              <span key={idx} className={`snake-node ${cls} ${me}`}>
                {pid === 0 ? 'YOU' : `P${pid + 1}`}
              </span>
            );
          })}
        </div>

        <div className="roster-strip">
          {d.picks.map((team, pid) => (
            <div key={pid} className={`roster-slot ${pid === 0 ? 'me' : ''}`}>
              <div className="rs-name">{names[pid]}</div>
              <div className="rs-mons">
                {[0, 1, 2].map((i) => {
                  const mon = team[i] !== undefined ? byId[team[i]] : null;
                  return mon ? (
                    <div key={i} className="rs-mon filled" title={mon.name}>
                      <PokemonSprite name={mon.name} type={mon.type} size={36} idle={false} portrait />
                    </div>
                  ) : (
                    <div key={i} className="rs-mon empty">
                      ?
                    </div>
                  );
                })}
              </div>
            </div>
          ))}
        </div>
      </div>

      <div className="filter-bar">
        {allTypes.map((t) => (
          <button
            key={t}
            className={`px-btn sm filter-chip ${typeFilter === t ? 'active' : ''}`}
            onClick={() => {
              sfx.click();
              setTypeFilter(t);
            }}
          >
            {t.toUpperCase()}
          </button>
        ))}
      </div>

      <div className="draft-grid">
        {filtered.map((p) => {
          const owner = d.picked_by[String(p.id)];
          const taken = owner !== undefined;
          const canPick = !taken && myTurn && !loading;
          const hpBar = Math.round((p.hp / 265) * 100);
          const spdBar = Math.round((p.speed / 105) * 100);
          const typeMeta = getTypeMeta(p.type);

          return (
            <div
              key={p.id}
              className={`px-panel poke-card ${taken ? 'taken' : ''} ${canPick ? 'pickable' : ''}`}
            >
              <div className="pc-top">
                <div
                  className="pc-sprite-box portrait-box"
                  style={{
                    background: `radial-gradient(circle at 50% 45%, #fffdf4 0%, ${typeMeta.soft} 100%)`,
                  }}
                >
                  <PokemonSprite name={p.name} type={p.type} size={76} fainted={taken} idle={false} portrait />
                </div>
                <div className="pc-ident">
                  <div className="pc-name-row">
                    <strong>{p.name}</strong>
                  </div>
                  <TypeBadge type={p.type} compact />
                  <div className="pc-bars">
                    <div className="mini-stat">
                      <span>HP</span>
                      <div className="mini-track">
                        <span className="hp-fill" style={{ width: `${hpBar}%` }} />
                      </div>
                      <em>{p.hp}</em>
                    </div>
                    <div className="mini-stat">
                      <span>SPD</span>
                      <div className="mini-track">
                        <span className="spd-fill" style={{ width: `${spdBar}%` }} />
                      </div>
                      <em>{p.speed}</em>
                    </div>
                  </div>
                </div>
              </div>

              <div className="pc-moves">
                {p.moves.map((m) => (
                  <div key={m.slot} className="pc-move-row">
                    <span className="pcm-name">{m.name}</span>
                    <div className="pcm-right">
                      <span className="pcm-pill">{getMoveSummaryPill(m)}</span>
                      <button
                        type="button"
                        className="info-btn mini"
                        title={`Info: ${m.name}`}
                        aria-label={`Info about ${m.name}`}
                        onClick={(e) => {
                          e.stopPropagation();
                          sfx.info();
                          onShowMoveInfo({ move: m, actor: { name: p.name, type: p.type, stamina: 100, burn: null } });
                        }}
                      >
                        i
                      </button>
                    </div>
                  </div>
                ))}
              </div>

              {taken ? (
                <div className="taken-banner">DRAFTED · {names[owner]}</div>
              ) : (
                <button
                  className="px-btn primary sm pick-btn"
                  disabled={!canPick}
                  onClick={() => {
                    sfx.select();
                    onPick(p.id);
                  }}
                >
                  DRAFT
                </button>
              )}
            </div>
          );
        })}
      </div>
    </div>
  );
}

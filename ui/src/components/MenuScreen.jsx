import React, { useState } from 'react';
import PokemonSprite from './PokemonSprite.jsx';
import { sfx } from '../engine/sfx.js';

const HERO_MONS = [
  { name: 'Pikachu', type: 'Electric' },
  { name: 'Charmander', type: 'Fire' },
  { name: 'Squirtle', type: 'Water' },
  { name: 'Bulbasaur', type: 'Grass' },
  { name: 'Gastly', type: 'Ghost' },
  { name: 'Riolu', type: 'Fighting' },
];

export default function MenuScreen({ state, onStart, loading }) {
  const [opponent, setOpponent] = useState('heuristic');
  const [showRules, setShowRules] = useState(false);
  const models = state?.models || {};
  const turnCap = state?.config?.turn_cap ?? 40;

  return (
    <div className="menu-screen">
      <section className="hero-stage">
        <div className="dojo-sky" aria-hidden="true">
          <div className="pixel-cloud cloud-a" />
          <div className="pixel-cloud cloud-b" />
          <div className="dojo-mountains" />
          <div className="dojo-pagoda" />
        </div>

        <div className="hero-content">
          <div className="hero-badge">3V3 PIXEL RL ARENA</div>
          <h1 className="hero-title">
            POKE<span>DOJO</span>
          </h1>
          <p className="hero-sub">Draft 3 Pokémon. Queue simultaneously. Outsmart RL & Bot trainers.</p>

          <div className="hero-sprites">
            {HERO_MONS.map((m, idx) => (
              <div key={m.name} className="hero-mon" style={{ animationDelay: `${idx * 0.16}s` }}>
                <PokemonSprite name={m.name} type={m.type} size={68} />
                <div className="hero-shadow" />
              </div>
            ))}
          </div>
        </div>
      </section>

      <section className="menu-cards">
        <article className="px-panel menu-card featured">
          <div className="mc-header">
            <span className="mc-tag gold">TOURNAMENT</span>
            <h2>5-Player Round Robin</h2>
          </div>
          <p>
            Snake draft 3 Pokémon each from all 21 fighters. Battle Heuristic Bot, RL-Low, RL-Medium, and RL-Large for
            the dojo crown.
          </p>
          <button
            className="px-btn primary lg"
            disabled={loading}
            onClick={() => {
              sfx.select();
              onStart('tournament');
            }}
          >
            START TOURNAMENT
          </button>
        </article>

        <article className="px-panel menu-card">
          <div className="mc-header">
            <span className="mc-tag blue">QUICK MATCH</span>
            <h2>Instant 3v3 Duel</h2>
          </div>
          <p>Pick one rival, mini-draft 3 Pokémon each, and jump straight into the stadium.</p>
          <div className="quick-row">
            <select
              className="px-select"
              value={opponent}
              onChange={(e) => {
                sfx.click();
                setOpponent(e.target.value);
              }}
              aria-label="Choose opponent"
            >
              <option value="heuristic">Heuristic Bot</option>
              <option value="random">Random Bot</option>
              <option value="low">RL-Low ({models.low || '—'})</option>
              <option value="medium">RL-Medium ({models.medium || '—'})</option>
              <option value="large">RL-Large ({models.large || '—'})</option>
              <option value="bitconjurer">RL-BitConjurer (H-PPO · {models.bitconjurer || '—'})</option>
            </select>
            <button
              className="px-btn accent lg"
              disabled={loading}
              onClick={() => {
                sfx.select();
                onStart('quick', opponent);
              }}
            >
              PLAY
            </button>
          </div>
        </article>
      </section>

      <div className="menu-footer-row">
        <button
          className="px-btn sm ghost"
          onClick={() => {
            sfx.info();
            setShowRules((v) => !v);
          }}
        >
          {showRules ? 'HIDE RULES' : '? DOJO RULES'}
        </button>
        <span className="menu-foot-hint">21 POKÉMON · 12 TYPES · {turnCap}-ROUND CAP</span>
      </div>

      {showRules && (
        <div className="px-panel rules-drawer">
          <div className="rules-grid">
            <div>
              <strong>SIMULTANEOUS 3V3</strong>
              <p>Queue 1 move per living Pokémon each round. Shields act first, then Speed order.</p>
            </div>
            <div>
              <strong>STAMINA SCALING</strong>
              <p>
                Attack damage scales by <code>0.2 + STM/125</code>. Regen: +{state?.config?.acting_regen ?? 5} acting, +
                {state?.config?.sleep_regen ?? 10} sleeping, +{state?.config?.rest_regen ?? 20} Rest.
              </p>
            </div>
            <div>
              <strong>FOCUS FIRE & STATUS</strong>
              <p>Multiple attacks on one target scale ×0.85 (2) / ×0.65 (3). Direct hits & burn wake sleepers; poison does not.</p>
            </div>
            <div>
              <strong>TYPE CHART</strong>
              <p>Super Effective hits ×1.5 damage; Not Very Effective hits ×0.5. Click any move’s <strong>i</strong> button for details.</p>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}

import React, { useState } from 'react';
import PokemonSprite from './PokemonSprite.jsx';
import { sfx } from '../engine/sfx.js';

export default function StandingsScreen({ state, onReset }) {
  const [tab, setTab] = useState('standings');
  const t = state.tournament;
  const champ = t.standings[0];
  const iWon = champ.player_id === 0;
  const byName = Object.fromEntries((state.catalog || []).map((p) => [p.name, p]));

  return (
    <div className="standings-screen">
      <div className={`px-panel champ-banner ${iWon ? 'win' : ''}`}>
        <div className="champ-trophy" aria-hidden="true">
          <svg width="48" height="48" viewBox="0 0 12 12" style={{ imageRendering: 'pixelated' }}>
            <rect x="3" y="1" width="6" height="1" fill="#f5c542" />
            <rect x="2" y="2" width="8" height="4" fill="#f5c542" />
            <rect x="1" y="2" width="1" height="2" fill="#d99a1e" />
            <rect x="10" y="2" width="1" height="2" fill="#d99a1e" />
            <rect x="3" y="2" width="2" height="3" fill="#ffe894" />
            <rect x="4" y="6" width="4" height="2" fill="#d99a1e" />
            <rect x="5" y="8" width="2" height="1" fill="#f5c542" />
            <rect x="3" y="9" width="6" height="2" fill="#7c4a12" />
          </svg>
        </div>
        <div className="champ-info">
          <span className="eyebrow-tag">{iWon ? 'DOJO CHAMPION' : 'TOURNAMENT COMPLETE'}</span>
          <h2>{champ.name}</h2>
          <p>
            {champ.points.toFixed(1)} PTS · {champ.wins}W-{champ.draws}D-{champ.losses}L · {champ.hp_pct.toFixed(1)}% AVG HP
          </p>
        </div>
        <button
          className="px-btn primary lg"
          onClick={() => {
            sfx.select();
            onReset();
          }}
        >
          NEW TOURNAMENT
        </button>
      </div>

      <div className="tab-row">
        <button
          className={`px-btn sm ${tab === 'standings' ? 'active' : ''}`}
          onClick={() => {
            sfx.click();
            setTab('standings');
          }}
        >
          STANDINGS
        </button>
        <button
          className={`px-btn sm ${tab === 'matches' ? 'active' : ''}`}
          onClick={() => {
            sfx.click();
            setTab('matches');
          }}
        >
          MATCHES ({t.records.length})
        </button>
      </div>

      {tab === 'standings' ? (
        <div className="px-panel table-wrap">
          <table className="px-table">
            <thead>
              <tr>
                <th>#</th>
                <th>TRAINER</th>
                <th className="num">PTS</th>
                <th className="num">W-D-L</th>
                <th className="num">HP%</th>
                <th>TEAM</th>
              </tr>
            </thead>
            <tbody>
              {t.standings.map((s) => (
                <tr key={s.player_id} className={s.player_id === 0 ? 'me' : ''}>
                  <td className="rank-cell">
                    {s.rank === 1 ? '★1' : s.rank}
                  </td>
                  <td>{s.name}</td>
                  <td className="num">{s.points.toFixed(1)}</td>
                  <td className="num">
                    {s.wins}-{s.draws}-{s.losses}
                  </td>
                  <td className="num">{s.hp_pct.toFixed(1)}%</td>
                  <td>
                    <div className="team-minis">
                      {s.team.map((nm) => (
                        <span key={nm} className="mini-chip" title={nm}>
                          <PokemonSprite name={nm} type={byName[nm]?.type || 'Normal'} size={30} idle={false} />
                        </span>
                      ))}
                    </div>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      ) : (
        <div className="px-panel table-wrap">
          <table className="px-table">
            <thead>
              <tr>
                <th>MATCHUP</th>
                <th>WINNER</th>
                <th className="num">RDS</th>
                <th className="num">FINAL HP%</th>
              </tr>
            </thead>
            <tbody>
              {t.records.map((r, i) => (
                <tr key={i}>
                  <td>
                    {r.name_a} <span className="muted-txt">vs</span> {r.name_b}
                  </td>
                  <td className="winner-cell">{r.winner_name}</td>
                  <td className="num">{r.rounds}R</td>
                  <td className="num">
                    {r.hp_pct_a.toFixed(1)}% – {r.hp_pct_b.toFixed(1)}%
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}

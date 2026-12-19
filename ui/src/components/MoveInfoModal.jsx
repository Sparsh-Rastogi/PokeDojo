import React, { useEffect } from 'react';
import TypeBadge from './TypeBadge.jsx';
import { buildMoveDetails } from '../data/moveInfo.js';

export default function MoveInfoModal({ info, config, typeChart, onClose }) {
  useEffect(() => {
    if (!info) return;
    const onKey = (e) => {
      if (e.key === 'Escape') onClose();
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [info, onClose]);

  if (!info) return null;
  const details = buildMoveDetails(info.move, {
    config,
    typeChart,
    actor: info.actor || null,
    target: info.target || null,
  });

  return (
    <div className="modal-backdrop" onClick={onClose} role="dialog" aria-modal="true" aria-label="Move Info">
      <div className="pixel-modal move-info-modal" onClick={(e) => e.stopPropagation()}>
        <div className="modal-head">
          <div className="modal-title-group">
            <span className="modal-eyebrow">{details.category}</span>
            <h3>{details.title}</h3>
          </div>
          <div className="modal-head-right">
            <TypeBadge type={details.type} />
            <button className="px-btn sm close-btn" onClick={onClose} aria-label="Close">
              X
            </button>
          </div>
        </div>

        <p className="move-desc">{details.description}</p>

        <div className="move-stats-grid">
          {details.stats.map((s) => (
            <div key={s.label} className="move-stat-box">
              <span className="ms-label">{s.label}</span>
              <span className="ms-val">{s.value}</span>
            </div>
          ))}
        </div>

        {details.estimate && (
          <div className="move-estimate">
            <span className="me-title">EST. DAMAGE vs {details.estimate.targetName.toUpperCase()}</span>
            <div className="me-row">
              <strong>{details.estimate.range} HP</strong>
              <span className="me-notes">{details.estimate.notes.join(' · ')}</span>
            </div>
          </div>
        )}

        {details.effectsList.length > 0 && (
          <div className="move-effects-box">
            <span className="section-mini">EFFECTS & RULES</span>
            <ul>
              {details.effectsList.map((line, i) => (
                <li key={i}>{line}</li>
              ))}
            </ul>
          </div>
        )}

        {details.matchups && (details.matchups.strong.length > 0 || details.matchups.weak.length > 0) && (
          <div className="move-matchups">
            {details.matchups.strong.length > 0 && (
              <div className="mm-row">
                <span className="mm-label good">×1.5 VS</span>
                <div className="mm-chips">
                  {details.matchups.strong.map((t) => (
                    <TypeBadge key={t} type={t} compact />
                  ))}
                </div>
              </div>
            )}
            {details.matchups.weak.length > 0 && (
              <div className="mm-row">
                <span className="mm-label bad">×0.5 VS</span>
                <div className="mm-chips">
                  {details.matchups.weak.map((t) => (
                    <TypeBadge key={t} type={t} compact />
                  ))}
                </div>
              </div>
            )}
          </div>
        )}

        <div className="modal-foot">
          <button className="px-btn primary sm" onClick={onClose}>
            GOT IT
          </button>
        </div>
      </div>
    </div>
  );
}

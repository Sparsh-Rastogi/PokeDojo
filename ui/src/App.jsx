import React, { useEffect, useState, useCallback } from 'react';
import { gameEngine } from './engine/adapter.js';
import { isMuted, toggleMute } from './engine/sfx.js';
import MenuScreen from './components/MenuScreen.jsx';
import DraftScreen from './components/DraftScreen.jsx';
import BattleScreen from './components/BattleScreen.jsx';
import StandingsScreen from './components/StandingsScreen.jsx';
import MoveInfoModal from './components/MoveInfoModal.jsx';

export default function App() {
  const [state, setState] = useState(null);
  const [error, setError] = useState('');
  const [loading, setLoading] = useState(false);
  const [moveInfo, setMoveInfo] = useState(null);
  const [muted, setMuted] = useState(isMuted());

  const run = useCallback(async (fn) => {
    setError('');
    setLoading(true);
    try {
      const next = await fn();
      setState(next);
    } catch (err) {
      setError(err?.message || 'Something went wrong.');
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    run(() => gameEngine.getState());
  }, [run]);

  const handleToggleMute = () => {
    setMuted(toggleMute());
  };

  if (!state && !error) {
    return (
      <div className="app-shell">
        <div className="px-panel loading-card">
          <div className="loading-pokeball" />
          <p>LOADING POKEDOJO…</p>
        </div>
      </div>
    );
  }

  return (
    <div className={`app-shell screen-${state?.screen || 'menu'}`}>
      {/* Global slim top bar only on non-battle screens (battle has its own compact HUD) */}
      {state && state.screen !== 'battle' && (
        <header className="top-bar">
          <div className="brand-mark">
            <span className="pokeball-dot" aria-hidden="true" />
            <strong>POKEDOJO</strong>
            <span className="mode-chip">{gameEngine.modeLabel}</span>
          </div>
          <div className="tb-actions">
            <button className="px-btn sm ghost" onClick={handleToggleMute}>
              {muted ? 'SFX OFF' : 'SFX ON'}
            </button>
            {state.screen !== 'menu' && (
              <button className="px-btn sm" onClick={() => run(() => gameEngine.reset())}>
                MENU
              </button>
            )}
          </div>
        </header>
      )}

      {error && (
        <div className="error-toast" role="alert">
          <span>{error}</span>
          <button className="px-btn sm close-btn" onClick={() => setError('')}>
            X
          </button>
        </div>
      )}

      {state?.screen === 'menu' && (
        <MenuScreen
          state={state}
          loading={loading}
          onStart={(mode, opponent) => run(() => gameEngine.newGame(mode, opponent))}
        />
      )}

      {state?.screen === 'draft' && (
        <DraftScreen
          state={state}
          loading={loading}
          onPick={(pokemonId) => run(() => gameEngine.draftPick(pokemonId))}
          onShowMoveInfo={setMoveInfo}
        />
      )}

      {state?.screen === 'battle' && (
        <BattleScreen
          state={state}
          loading={loading}
          muted={muted}
          onToggleMute={handleToggleMute}
          onExecuteRound={(actions) => run(() => gameEngine.battleRound(actions))}
          onTournamentNext={() => run(() => gameEngine.tournamentNext())}
          onReset={() => run(() => gameEngine.reset())}
          onShowMoveInfo={setMoveInfo}
        />
      )}

      {state?.screen === 'standings' && (
        <StandingsScreen state={state} onReset={() => run(() => gameEngine.reset())} />
      )}

      <MoveInfoModal
        info={moveInfo}
        config={state?.config}
        typeChart={state?.type_chart}
        onClose={() => setMoveInfo(null)}
      />
    </div>
  );
}

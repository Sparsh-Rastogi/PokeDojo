import React from 'react';

export default function StatusTags({ pokemon }) {
  if (!pokemon) return null;
  const tags = [];
  if (pokemon.burn) {
    tags.push(
      <span key="brn" className="st-chip st-brn" title={`Burn: -25% atk, ${pokemon.burn.dot} dmg/r (${pokemon.burn.duration}r)`}>
        BRN {pokemon.burn.duration}
      </span>
    );
  }
  if (pokemon.poison) {
    tags.push(
      <span key="psn" className="st-chip st-psn" title={`Poison: ${pokemon.poison.dot} dmg/r (${pokemon.poison.duration}r)`}>
        PSN {pokemon.poison.duration}
      </span>
    );
  }
  if (pokemon.sleeping || pokemon.sleep_turns > 0) {
    tags.push(
      <span key="slp" className="st-chip st-slp" title={`Asleep: skips turn (${pokemon.sleep_turns}r)`}>
        SLP {pokemon.sleep_turns}
      </span>
    );
  }
  if (pokemon.shield) {
    tags.push(
      <span key="shd" className="st-chip st-shd" title="Shielded: incoming damage halved this round">
        SHD
      </span>
    );
  }
  if (!tags.length) return null;
  return <div className="st-row">{tags}</div>;
}

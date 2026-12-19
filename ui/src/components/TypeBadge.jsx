import React from 'react';
import { getTypeMeta } from '../data/sprites.js';

export default function TypeBadge({ type, compact = false }) {
  const meta = getTypeMeta(type);
  return (
    <span
      className={`type-badge ${compact ? 'compact' : ''}`}
      style={{
        backgroundColor: meta.bg,
        borderColor: meta.dark,
        color: meta.text,
      }}
    >
      {compact ? meta.short : type.toUpperCase()}
    </span>
  );
}

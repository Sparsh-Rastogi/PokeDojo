import React, { useState, useEffect } from 'react';
import { getSpriteUrl, getFallbackPixels, getPortraitTransform } from '../data/sprites.js';

function PixelFallback({ type, size }) {
  const { main, shade, light } = getFallbackPixels(type);
  return (
    <svg
      width={size}
      height={size}
      viewBox="0 0 12 12"
      style={{ imageRendering: 'pixelated' }}
      aria-hidden="true"
    >
      <rect x="3" y="2" width="6" height="1" fill="#1e1b29" />
      <rect x="2" y="3" width="1" height="5" fill="#1e1b29" />
      <rect x="9" y="3" width="1" height="5" fill="#1e1b29" />
      <rect x="3" y="8" width="6" height="1" fill="#1e1b29" />
      <rect x="3" y="9" width="2" height="2" fill="#1e1b29" />
      <rect x="7" y="9" width="2" height="2" fill="#1e1b29" />
      <rect x="3" y="3" width="6" height="5" fill={main} />
      <rect x="3" y="3" width="4" height="2" fill={light} opacity="0.55" />
      <rect x="3" y="7" width="6" height="1" fill={shade} />
      <rect x="4" y="5" width="1" height="1" fill="#1e1b29" />
      <rect x="7" y="5" width="1" height="1" fill="#1e1b29" />
      <rect x="4" y="9" width="1" height="1" fill={shade} />
      <rect x="7" y="9" width="1" height="1" fill={shade} />
    </svg>
  );
}

export default function PokemonSprite({
  name,
  type = 'Normal',
  back = false,
  size = 84,
  fainted = false,
  className = '',
  idle = true,
  portrait = false,
}) {
  const [failed, setFailed] = useState(false);
  const url = getSpriteUrl(name, { back });
  const imgStyle = portrait
    ? { transform: getPortraitTransform(name), transformOrigin: 'center center' }
    : undefined;

  useEffect(() => {
    setFailed(false);
  }, [url]);

  if (!url || failed) {
    return (
      <div
        className={`sprite-wrap ${portrait ? 'portrait-wrap' : ''} ${idle && !fainted && !portrait ? 'sprite-idle' : ''} ${fainted ? 'sprite-fainted' : ''} ${className}`}
        style={{ width: size, height: size }}
      >
        <PixelFallback type={type} size={Math.round(size * 0.72)} />
      </div>
    );
  }

  return (
    <div
      className={`sprite-wrap ${portrait ? 'portrait-wrap' : ''} ${idle && !fainted && !portrait ? 'sprite-idle' : ''} ${fainted ? 'sprite-fainted' : ''} ${className}`}
      style={{ width: size, height: size }}
    >
      <img
        src={url}
        alt={name}
        width={size}
        height={size}
        draggable="false"
        style={imgStyle}
        className={`pixel-sprite ${portrait ? 'portrait-sprite' : ''}`}
        onError={() => setFailed(true)}
      />
    </div>
  );
}

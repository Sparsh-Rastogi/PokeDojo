// Dex IDs for all 21 PokeDojo v3 Pokemon (authentic pixel sprites via PokeAPI)
export const DEX_IDS = {
  charmander: 4,
  squirtle: 7,
  bulbasaur: 1,
  pikachu: 25,
  koffing: 109,
  geodude: 74,
  pidgey: 16,
  onix: 95,
  machop: 66,
  gastly: 92,
  abra: 63,
  snorlax: 143,
  vulpix: 37,
  staryu: 120,
  froakie: 656,
  chikorita: 152,
  jigglypuff: 39,
  voltorb: 100,
  chimchar: 390,
  cubone: 104,
  riolu: 447,
};

const NAME_TO_SLUG = {
  Charmander: 'charmander',
  Squirtle: 'squirtle',
  Bulbasaur: 'bulbasaur',
  Pikachu: 'pikachu',
  Koffing: 'koffing',
  Geodude: 'geodude',
  Pidgey: 'pidgey',
  Onix: 'onix',
  Machop: 'machop',
  Gastly: 'gastly',
  Abra: 'abra',
  Snorlax: 'snorlax',
  Vulpix: 'vulpix',
  Staryu: 'staryu',
  Froakie: 'froakie',
  Chikorita: 'chikorita',
  Jigglypuff: 'jigglypuff',
  Voltorb: 'voltorb',
  Chimchar: 'chimchar',
  Cubone: 'cubone',
  Riolu: 'riolu',
};

export function getDexId(nameOrSlug) {
  if (!nameOrSlug) return null;
  const key = String(nameOrSlug).toLowerCase();
  if (DEX_IDS[key]) return DEX_IDS[key];
  const slug = NAME_TO_SLUG[nameOrSlug];
  return slug ? DEX_IDS[slug] : null;
}

export function getSpriteUrl(nameOrSlug, { back = false } = {}) {
  const dex = getDexId(nameOrSlug);
  if (!dex) return null;
  return back
    ? `https://raw.githubusercontent.com/PokeAPI/sprites/master/sprites/pokemon/back/${dex}.png`
    : `https://raw.githubusercontent.com/PokeAPI/sprites/master/sprites/pokemon/${dex}.png`;
}

export const TYPE_META = {
  Fire: { bg: '#e85d35', dark: '#a63418', soft: '#ffe4d6', text: '#fff', short: 'FIR' },
  Water: { bg: '#3b82e6', dark: '#1e4ea8', soft: '#dbeafe', text: '#fff', short: 'WTR' },
  Grass: { bg: '#48b04a', dark: '#276e29', soft: '#dcfce7', text: '#fff', short: 'GRS' },
  Electric: { bg: '#f0b829', dark: '#a67408', soft: '#fef9c3', text: '#241a02', short: 'ELC' },
  Ground: { bg: '#c99b4a', dark: '#805d20', soft: '#f3e8d2', text: '#fff', short: 'GND' },
  Poison: { bg: '#9b52b8', dark: '#63297a', soft: '#f3e8ff', text: '#fff', short: 'PSN' },
  Flying: { bg: '#6ca6e8', dark: '#3968a8', soft: '#e0f2fe', text: '#fff', short: 'FLY' },
  Rock: { bg: '#9e9578', dark: '#615a42', soft: '#e5e7eb', text: '#fff', short: 'RCK' },
  Fighting: { bg: '#c9503a', dark: '#7e2a1b', soft: '#ffedd5', text: '#fff', short: 'FGT' },
  Ghost: { bg: '#6b57a8', dark: '#3e2f6b', soft: '#ede9fe', text: '#fff', short: 'GHT' },
  Psychic: { bg: '#e85d8e', dark: '#9e2b57', soft: '#fce7f3', text: '#fff', short: 'PSY' },
  Normal: { bg: '#9ea08a', dark: '#636452', soft: '#f3f4f6', text: '#fff', short: 'NRM' },
};

export function getTypeMeta(type) {
  return TYPE_META[type] || TYPE_META.Normal;
}

// Close-up face / upper-body crop settings for the Draft screen ONLY.
// Tuned for PokeAPI 96x96 front sprites (scale + translate % of sprite size).
const DRAFT_PORTRAIT_FOCUS = {
  charmander: { scale: 2.35, x: 0, y: 8 },
  squirtle: { scale: 2.35, x: 2, y: 10 },
  bulbasaur: { scale: 2.35, x: 0, y: 10 },
  pikachu: { scale: 2.15, x: 4, y: 15 },
  koffing: { scale: 2.0, x: 6, y: 4 },
  geodude: { scale: 2.15, x: 0, y: 2 },
  pidgey: { scale: 2.35, x: 2, y: 12 },
  onix: { scale: 1.9, x: 14, y: 10 },
  machop: { scale: 2.3, x: 0, y: 14 },
  gastly: { scale: 1.95, x: -4, y: 2 },
  abra: { scale: 2.25, x: 2, y: 10 },
  snorlax: { scale: 2.15, x: 0, y: 8 },
  vulpix: { scale: 2.25, x: 4, y: 10 },
  staryu: { scale: 2.05, x: 0, y: 4 },
  froakie: { scale: 2.35, x: 0, y: 12 },
  chikorita: { scale: 2.35, x: 2, y: 10 },
  jigglypuff: { scale: 2.25, x: 0, y: 6 },
  voltorb: { scale: 2.25, x: 0, y: 0 },
  chimchar: { scale: 2.25, x: 0, y: 4 },
  cubone: { scale: 2.3, x: 2, y: 10 },
  riolu: { scale: 2.3, x: 2, y: 8 },
};

export function getPortraitTransform(nameOrSlug) {
  const key = String(nameOrSlug || '').toLowerCase();
  const cfg = DRAFT_PORTRAIT_FOCUS[key] || { scale: 2.2, x: 0, y: 10 };
  return `scale(${cfg.scale}) translate(${cfg.x}%, ${cfg.y}%)`;
}

// Offline pixel-mon SVG silhouette fallback colors (12x12 pixel grid)
export function getFallbackPixels(type) {
  const meta = getTypeMeta(type);
  return {
    main: meta.bg,
    shade: meta.dark,
    light: meta.soft,
  };
}

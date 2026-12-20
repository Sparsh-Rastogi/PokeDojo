// Builds structured explanations for the Move Info (`i`) button

export function getMoveCategoryLabel(move) {
  if (!move) return 'REST';
  switch (move.category) {
    case 'aoe_attack':
      return 'AOE ATTACK';
    case 'single_attack':
      return 'ATTACK';
    case 'heal':
      return 'HEAL';
    case 'shield':
      return 'SHIELD';
    case 'status':
      return 'STATUS';
    default:
      return String(move.category || 'MOVE').toUpperCase();
  }
}

export function getMoveSummaryPill(move) {
  if (!move) return '+20 STM';
  if (move.category === 'heal') return `+${move.heal_amount} HP`;
  if (move.category === 'shield') return '½ DMG 1R';
  if (move.category === 'status') {
    if (move.effects?.sleep) return `SLP ${move.effects.sleep.duration || 2}R`;
    if (move.effects?.poison) return `PSN ${move.effects.poison.dot_damage}/R`;
    return 'STATUS';
  }
  if (move.category === 'aoe_attack') return `${move.base_damage} AOE`;
  return `${move.base_damage} PWR`;
}

export function getMoveMiniTags(move) {
  if (!move) return ['REGEN'];
  const tags = [];
  const fx = move.effects || {};
  if (move.category === 'aoe_attack') tags.push('ALL FOES');
  if (fx.lifesteal_ratio) tags.push(`DRAIN ${Math.round(fx.lifesteal_ratio * 100)}%`);
  if (fx.recoil_ratio) tags.push(`RECOIL ${Math.round(fx.recoil_ratio * 100)}%`);
  if (fx.burn) tags.push('BURN');
  if (fx.poison && move.category !== 'status') tags.push('POISON');
  if (fx.sleep && move.category !== 'status') tags.push('SLEEP');
  if (fx.self_only) tags.push('SELF');
  return tags;
}

export function buildMoveDetails(move, { config, typeChart, actor = null, target = null } = {}) {
  const restRegen = config?.rest_regen ?? config?.stamina?.rest_regen ?? 20;
  const coefBase = config?.coef_base ?? config?.stamina?.coef_base ?? 0.2;
  const coefDiv = config?.coef_divisor ?? config?.stamina?.coef_divisor ?? 125;
  const shieldMult = config?.shield_multiplier ?? config?.battle?.shield_multiplier ?? 0.5;

  if (!move) {
    return {
      title: 'Rest',
      type: 'Normal',
      category: 'RECOVERY',
      description: 'Skips this Pokémon’s attack for the round to recover extra stamina.',
      stats: [
        { label: 'STAMINA', value: `+${restRegen} STM` },
        { label: 'COOLDOWN', value: 'None' },
        { label: 'TARGET', value: 'Self' },
        { label: 'PRIORITY', value: 'After moves' },
      ],
      effectsList: [
        `Restores +${restRegen} stamina at the end of the round (instead of +${config?.acting_regen ?? 5}).`,
        'Useful when stamina drops low, since attacks scale by 0.2 + STM / 125.',
      ],
      matchups: null,
      estimate: null,
    };
  }

  const fx = move.effects || {};
  const stats = [];
  if (move.category === 'single_attack' || move.category === 'aoe_attack') {
    stats.push({ label: 'POWER', value: `${move.base_damage}${move.category === 'aoe_attack' ? ' (AoE)' : ''}` });
  } else if (move.category === 'heal') {
    stats.push({ label: 'HEAL', value: `+${move.heal_amount} HP` });
  } else if (move.category === 'shield') {
    stats.push({ label: 'BLOCK', value: `${Math.round((1 - shieldMult) * 100)}% DMG` });
  }
  stats.push({ label: 'STAMINA', value: `${move.stamina_cost} STM` });
  stats.push({
    label: 'COOLDOWN',
    value: move.cooldown > 0 ? `${move.cooldown} round${move.cooldown > 1 ? 's' : ''}` : 'None',
  });
  stats.push({
    label: 'TARGET',
    value:
      move.category === 'aoe_attack'
        ? 'All enemies'
        : move.category === 'heal' || move.category === 'shield'
          ? fx.self_only
            ? 'Self only'
            : 'Any ally'
          : '1 enemy',
  });

  const effectsList = [];
  if (move.category === 'aoe_attack') {
    effectsList.push('Hits every living enemy simultaneously. Still counts toward focus-fire scaling on each hit target.');
  }
  if (move.category === 'shield') {
    const dur = fx.shield?.duration ?? 1;
    effectsList.push(`Priority move: activates before normal attacks/heals. Halves incoming attack damage for ${dur} round${dur > 1 ? 's' : ''}.`);
  }
  if (move.category === 'heal') {
    effectsList.push('Unaffected by stamina penalty or burn. Cannot exceed target max HP.');
  }
  if (fx.burn) {
    const atkPct = Math.round((1 - (fx.burn.attack_multiplier ?? 0.75)) * 100);
    effectsList.push(`Applies BURN (${fx.burn.duration}r): -${atkPct}% outgoing attack damage and ${fx.burn.dot_damage} DoT/round. Burn DoT wakes sleeping targets.`);
  }
  if (fx.poison) {
    effectsList.push(`Applies POISON (${fx.poison.duration}r): ${fx.poison.dot_damage} DoT/round at round end. Does NOT wake sleeping targets.`);
  }
  if (fx.sleep) {
    const dur = fx.sleep.duration ?? 2;
    effectsList.push(`Applies SLEEP (${dur}r): target skips turns (+${config?.sleep_regen ?? 10} STM/r). Wakes immediately if hit by a direct attack or burn DoT.`);
  }
  if (fx.lifesteal_ratio) {
    effectsList.push(`Lifesteal: restores ${Math.round(fx.lifesteal_ratio * 100)}% of total HP actually removed from target(s).`);
  }
  if (fx.recoil_ratio) {
    effectsList.push(`Recoil: user takes ${Math.round(fx.recoil_ratio * 100)}% of total HP removed as recoil damage.`);
  }
  if (move.cooldown > 0) {
    effectsList.push(`Cooldown blocks reuse for ${move.cooldown} full round${move.cooldown > 1 ? 's' : ''} after firing.`);
  }

  let matchups = null;
  if ((move.category === 'single_attack' || move.category === 'aoe_attack') && typeChart?.[move.type]) {
    const entry = typeChart[move.type];
    matchups = {
      strong: entry.super_effective || [],
      weak: entry.not_very_effective || [],
    };
  }

  // Live damage estimate for current actor/target if available
  let estimate = null;
  if (actor && (move.category === 'single_attack' || move.category === 'aoe_attack')) {
    const stmCoef = coefBase + actor.stamina / coefDiv;
    const burnMult = actor.burn ? 0.75 : 1.0;
    let typeMod = 1.0;
    if (target && typeChart?.[move.type]) {
      if (typeChart[move.type].super_effective.includes(target.type)) typeMod = 1.5;
      else if (typeChart[move.type].not_very_effective.includes(target.type)) typeMod = 0.5;
    }
    const shieldMod = target?.shield ? shieldMult : 1.0;
    const base = move.base_damage * stmCoef * burnMult * typeMod * shieldMod;
    const low = Math.max(1, Math.round(base * 0.9));
    const high = Math.max(1, Math.round(base * 1.1));
    const notes = [`STM ×${stmCoef.toFixed(2)}`];
    if (burnMult < 1) notes.push('BRN ×0.75');
    if (typeMod > 1.01) notes.push('SE ×1.5');
    if (typeMod < 0.99) notes.push('NVE ×0.5');
    if (shieldMod < 1) notes.push('SHD ×0.5');
    estimate = {
      targetName: move.category === 'aoe_attack' ? 'each foe (1.0× type)' : target?.name || 'neutral foe',
      range: `${low}–${high}`,
      notes,
    };
  }

  return {
    title: move.name,
    type: move.type,
    category: getMoveCategoryLabel(move),
    description: move.description || 'Executes this move on the selected target.',
    stats,
    effectsList,
    matchups,
    estimate,
  };
}

// Tiny zero-dependency 8-bit Web Audio chiptune sound effects

let ctx = null;
let muted = false;

function getCtx() {
  if (muted) return null;
  if (typeof window === 'undefined') return null;
  if (!ctx) {
    const AudioCtx = window.AudioContext || window.webkitAudioContext;
    if (AudioCtx) ctx = new AudioCtx();
  }
  if (ctx && ctx.state === 'suspended') {
    ctx.resume().catch(() => {});
  }
  return ctx;
}

export function isMuted() {
  return muted;
}

export function toggleMute() {
  muted = !muted;
  return muted;
}

function tone(freq, dur, { type = 'square', gain = 0.06, slideTo = null, delay = 0 } = {}) {
  const ac = getCtx();
  if (!ac) return;
  const t0 = ac.currentTime + delay;
  const osc = ac.createOscillator();
  const g = ac.createGain();
  osc.type = type;
  osc.frequency.setValueAtTime(freq, t0);
  if (slideTo) osc.frequency.exponentialRampToValueAtTime(slideTo, t0 + dur);
  g.gain.setValueAtTime(gain, t0);
  g.gain.exponentialRampToValueAtTime(0.001, t0 + dur);
  osc.connect(g);
  g.connect(ac.destination);
  osc.start(t0);
  osc.stop(t0 + dur + 0.01);
}

export const sfx = {
  click() {
    tone(520, 0.045, { gain: 0.04, slideTo: 660 });
  },
  select() {
    tone(660, 0.05, { gain: 0.05 });
    tone(880, 0.06, { gain: 0.045, delay: 0.045 });
  },
  info() {
    tone(440, 0.05, { type: 'triangle', gain: 0.06 });
    tone(587, 0.07, { type: 'triangle', gain: 0.06, delay: 0.04 });
  },
  hit() {
    tone(190, 0.09, { type: 'sawtooth', gain: 0.06, slideTo: 70 });
  },
  superEffective() {
    tone(320, 0.08, { type: 'square', gain: 0.06, slideTo: 520 });
    tone(220, 0.12, { type: 'sawtooth', gain: 0.06, slideTo: 80, delay: 0.06 });
  },
  heal() {
    tone(523, 0.07, { type: 'triangle', gain: 0.06 });
    tone(659, 0.07, { type: 'triangle', gain: 0.06, delay: 0.06 });
    tone(784, 0.11, { type: 'triangle', gain: 0.06, delay: 0.12 });
  },
  shield() {
    tone(392, 0.08, { type: 'square', gain: 0.045 });
    tone(523, 0.12, { type: 'triangle', gain: 0.055, delay: 0.06 });
  },
  status() {
    tone(300, 0.09, { type: 'sawtooth', gain: 0.04, slideTo: 180 });
    tone(240, 0.09, { type: 'sawtooth', gain: 0.04, slideTo: 140, delay: 0.08 });
  },
  ko() {
    tone(280, 0.1, { type: 'square', gain: 0.06, slideTo: 160 });
    tone(160, 0.14, { type: 'sawtooth', gain: 0.06, slideTo: 65, delay: 0.09 });
  },
  victory() {
    [523, 659, 784, 1047].forEach((f, i) => {
      tone(f, i === 3 ? 0.28 : 0.1, { type: 'square', gain: 0.055, delay: i * 0.1 });
    });
  },
  defeat() {
    [392, 349, 311, 262].forEach((f, i) => {
      tone(f, i === 3 ? 0.28 : 0.12, { type: 'triangle', gain: 0.065, delay: i * 0.12 });
    });
  },
};

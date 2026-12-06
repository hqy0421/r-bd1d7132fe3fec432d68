import { beatAt } from "../score/phrases.mjs";

export const centsBetween = (hz, target) => 1200 * Math.log2(hz / target);

function median(values) {
  const sorted = values.slice().sort((left, right) => left - right);
  const mid = Math.floor(sorted.length / 2);
  return sorted.length % 2 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) / 2;
}

// Compare equally sized windows at each period. The cumulative mean makes
// short lags comparable to long lags and favors the first clear minimum.
export function estimatePitch(samples, sampleRate, { minHz = 100, maxHz = 750 } = {}) {
  const minLag = Math.max(2, Math.floor(sampleRate / maxHz));
  const maxLag = Math.ceil(sampleRate / minHz);
  const span = samples.length - maxLag;
  if (span < maxLag || minLag >= maxLag) return null;

  let energy = 0;
  for (const value of samples) energy += value * value;
  if (Math.sqrt(energy / samples.length) < 0.019) return null;

  const normalized = new Float64Array(maxLag + 1);
  normalized[0] = 1;
  let sum = 0;
  for (let lag = 1; lag <= maxLag; lag++) {
    let difference = 0;
    for (let frame = 0; frame < span; frame++) {
      const delta = samples[frame] - samples[frame + lag];
      difference += delta * delta;
    }
    sum += difference;
    normalized[lag] = sum > 0 ? difference * lag / sum : 1;
  }

  for (let lag = minLag; lag < maxLag; lag++) {
    const middle = normalized[lag];
    if (middle < 0.17 && middle <= normalized[lag - 1] && middle < normalized[lag + 1]) {
      const before = normalized[lag - 1];
      const after = normalized[lag + 1];
      const offset = 0.5 * (before - after) / (before + after - 2 * middle);
      const hz = sampleRate / (lag + offset);
      if (minHz <= hz && hz <= maxHz) return { hz, confidence: 1 - middle };
    }
  }
  return null;
}

// Equivalent sine amplitude of one frequency component: heterodyne the
// window at hz and scale by the Hann window's coherent gain.
function componentAmplitude(samples, sampleRate, hz) {
  let cosine = 0;
  let sine = 0;
  let gain = 0;
  for (let index = 0; index < samples.length; index++) {
    const weight = 0.5 - 0.5 * Math.cos(2 * Math.PI * index / (samples.length - 1));
    const phase = 2 * Math.PI * hz * index / sampleRate;
    cosine += samples[index] * weight * Math.cos(phase);
    sine += samples[index] * weight * Math.sin(phase);
    gain += weight;
  }
  return 2 * Math.hypot(cosine, sine) / gain;
}

// A low note whose second harmonic outweighs its fundamental still carries a
// real component at half the detected frequency; a genuine octave leap does
// not. The absolute amplitude floor keeps fade-edge splatter and background
// noise from posing as a faint fundamental.
export const subOctavePresent = { ratio: 0.14, amplitude: 0.012 };
export const subOctaveAbsentRatio = 0.04;

export function subOctaveEvidence(samples, sampleRate, hz) {
  const main = componentAmplitude(samples, sampleRate, hz);
  const sub = componentAmplitude(samples, sampleRate, hz / 2);
  return { main, sub, ratio: main > 0 ? sub / main : 0 };
}

// Decide what the window actually sounds like before scoring it. A confirmed
// sub-octave fundamental means the detector doubled the true pitch, so judge
// it at the sub-octave, re-estimated in a narrow band around half the
// detected frequency. Ambiguous evidence is marked uncertain instead of being
// counted as stable voicing.
function judgeWindow(samples, sampleRate, estimate) {
  if (!estimate) {
    return { hz: null, rawHz: null, confidence: 0, voicing: "unvoiced", corrected: false };
  }
  const { sub, ratio } = subOctaveEvidence(samples, sampleRate, estimate.hz);
  if (ratio >= subOctavePresent.ratio && sub >= subOctavePresent.amplitude) {
    const band = { minHz: estimate.hz / 2 * 0.94, maxHz: estimate.hz / 2 * 1.06 };
    const narrowed = estimatePitch(samples, sampleRate, band);
    return {
      hz: narrowed?.hz ?? estimate.hz / 2,
      rawHz: estimate.hz,
      confidence: narrowed?.confidence ?? estimate.confidence,
      voicing: "stable",
      corrected: true
    };
  }
  if (ratio <= subOctaveAbsentRatio) {
    return { hz: estimate.hz, rawHz: estimate.hz, confidence: estimate.confidence, voicing: "stable", corrected: false };
  }
  return { hz: null, rawHz: estimate.hz, confidence: estimate.confidence, voicing: "uncertain", corrected: false };
}

export function pitchTrack({ pcm, sampleRate }, band) {
  const size = Math.round(0.048 * sampleRate);
  const hop = Math.round(0.020 * sampleRate);
  const track = [];
  for (let left = 0; left + size <= pcm.length; left += hop) {
    const time = (left + size / 2) / sampleRate;
    const slice = pcm.subarray(left, left + size);
    track.push({ time, ...judgeWindow(slice, sampleRate, estimatePitch(slice, sampleRate, band)) });
  }
  return track;
}

export function calibrate(signal) {
  const frames = pitchTrack(signal, { minHz: 390, maxHz: 490 })
    .filter(frame => frame.hz !== null);
  if (frames.length < 12) return null;
  const hz = median(frames.map(frame => frame.hz));
  return { hz, frames: frames.length };
}

export function gradeTake(signal, score) {
  const beats = score.map(beat => ({ ...beat, frames: 0, voiced: 0, uncertain: 0, corrected: 0, deviations: [] }));
  const track = pitchTrack(signal).map(frame => {
    const beat = beatAt(score, frame.time);
    const cents = frame.hz !== null && beat?.targetHz != null
      ? centsBetween(frame.hz, beat.targetHz)
      : null;
    if (beat) {
      const graded = beats[beat.index];
      graded.frames++;
      if (frame.hz !== null) graded.voiced++;
      if (frame.voicing === "uncertain") graded.uncertain++;
      if (frame.corrected) graded.corrected++;
      if (cents !== null) graded.deviations.push(cents);
    }
    return { ...frame, beat: beat?.index ?? null, cents };
  });
  return {
    track,
    beats: beats.map(({ frames, voiced, uncertain, corrected, deviations, ...beat }) => ({
      ...beat,
      coverage: frames ? voiced / frames : 0,
      uncertain,
      corrected,
      cents: deviations.length ? median(deviations) : null,
      status: beat.targetHz === null ? "rest" : deviations.length ? "voiced" : uncertain ? "uncertain" : "missing"
    }))
  };
}

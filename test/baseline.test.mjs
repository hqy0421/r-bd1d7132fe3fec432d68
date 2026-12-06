import test from "node:test";
import assert from "node:assert/strict";
import { beatAt, makeScore, phrases } from "../src/score/phrases.mjs";
import { backgroundSignal, backgrounds, sampleRate, scoreSignal, takeSignal } from "../src/signals/samples.mjs";
import { calibrate, estimatePitch, gradeTake, pitchTrack, subOctaveEvidence, subOctavePresent, subOctaveAbsentRatio } from "../src/analysis/pitch.mjs";
import { compareBeats, reviewCsv, summarize } from "../src/review/results.mjs";
import { sampleRange } from "../src/audio/transport.mjs";
import { captureReview, readJournal, recordsKey, saveReview } from "../src/session/practice.mjs";

const [willow, tide] = phrases;
const [first, second] = willow.takes;

function close(actual, expected, within) {
  assert.ok(Math.abs(actual - expected) < within, actual + " outside " + expected + " ± " + within);
}

test("half-open beats preserve rest and each phrase's meter", () => {
  const score = makeScore(willow, 440);
  assert.equal(beatAt(score, score[1].start).index, 1);
  assert.equal(beatAt(score, score.at(-1).end), null);
  assert.equal(score[3].targetHz, null);
  assert.equal(score[4].bar, 2);
  assert.equal(makeScore(tide, 440)[3].number, 1);
  close(score[0].targetHz, 261.6256, 0.001);
});

test("period estimation works on PCM with harmonics and rejects silence", () => {
  const pcm = Float32Array.from({ length: 768 }, (_, index) => {
    const phase = 2 * Math.PI * 293.7 * index / sampleRate;
    return 0.30 * Math.sin(phase) + 0.08 * Math.sin(2 * phase);
  });
  close(estimatePitch(pcm, sampleRate).hz, 293.7, 0.6);
  assert.equal(estimatePitch(new Float32Array(768), sampleRate), null);
});

test("different background recordings are measured and noise-only calibration is rejected", () => {
  for (const background of backgrounds.slice(0, 2)) {
    const result = calibrate(backgroundSignal(background));
    close(result.hz, background.hz, 0.6);
    assert.ok(result.frames >= 12);
  }
  assert.equal(calibrate(backgroundSignal(backgrounds[2])), null);
});

test("take feedback derives signed cents from PCM and recalibration changes their reference only", () => {
  const signal = takeSignal(willow, first);
  const initial = gradeTake(signal, makeScore(willow, 440));
  const corrected = gradeTake(signal, makeScore(willow, 442));
  close(corrected.beats[1].cents, -27, 4);
  close(corrected.beats[4].cents, 36, 4);
  close(initial.beats[1].cents - corrected.beats[1].cents, 7.85, 0.06);
  assert.ok(corrected.track.some(frame => frame.beat === 1 && frame.hz !== null));
  assert.equal(corrected.beats[3].status, "rest");
  assert.equal(corrected.beats[3].cents, null);
});

test("an omitted target beat is distinct from a rest and counts in the denominator", () => {
  const { beats } = gradeTake(takeSignal(tide, tide.takes[0]), makeScore(tide, 438));
  assert.equal(beats[2].status, "missing");
  assert.equal(beats[2].coverage, 0);
  assert.equal(beats[4].status, "rest");
  assert.deepEqual(summarize(beats), { measured: 4, expected: 5, within: 2, uncertain: 0 });
});

test("two takes can differ on the same beat while rests remain unpaired", () => {
  const score = makeScore(willow, 442);
  const primary = gradeTake(takeSignal(willow, first), score).beats;
  const alternate = gradeTake(takeSignal(willow, second), score).beats;
  const compared = compareBeats(primary, alternate);
  close(compared[1].difference, -20, 4);
  assert.equal(compared[3].difference, null);
});

test("sub-octave evidence separates a weak fundamental from a genuine octave", () => {
  const sing = (fundamental, second) => Float32Array.from({ length: 768 }, (_, index) => {
    const phase = 2 * Math.PI * 195 * index / sampleRate;
    return fundamental * Math.sin(phase) + second * Math.sin(2 * phase + 0.3);
  });
  const weak = subOctaveEvidence(sing(0.07, 0.30), sampleRate, 390);
  assert.ok(weak.ratio > subOctavePresent.ratio && weak.sub > subOctavePresent.amplitude);
  const leap = subOctaveEvidence(sing(0, 0.30), sampleRate, 390);
  assert.ok(leap.ratio < subOctaveAbsentRatio);
});

test("weak low fundamentals are judged at the sung octave while a real octave leap stays high", () => {
  const third = tide.takes.find(take => take.id === "tide-third");
  const score = makeScore(tide, 438);
  const { beats, track } = gradeTake(takeSignal(tide, third), score);
  // 二次谐波强于基频的低音拍：判回实际所唱的音，而不是检测器看到的高八度
  close(beats[0].cents, -9, 4);
  close(beats[5].cents, 6, 4);
  assert.ok(beats[0].corrected > 0);
  assert.ok(beats[5].corrected > 0);
  assert.equal(beats[0].status, "voiced");
  // 普通音色的拍不校正
  close(beats[1].cents, 11, 4);
  assert.equal(beats[1].corrected, 0);
  // 真正跳高八度的拍：半频处没有基频成分，保持原判并记为严重偏差
  close(beats[3].cents, 1200, 25);
  assert.equal(beats[3].corrected, 0);
  assert.ok(Math.abs(beats[3].cents) > 15);
  // 校正窗口按窄带重新估计的基频给分，检测原值保留备查
  const sungLow = score[0].targetHz * 2 ** (-9 / 1200);
  const fixed = track.find(frame => frame.corrected);
  close(fixed.hz, sungLow, 1.5);
  close(fixed.rawHz, 2 * sungLow, 8);
});

test("windows with ambiguous octave evidence are marked uncertain, not stable voicing", () => {
  const third = tide.takes.find(take => take.id === "tide-third");
  const { beats, track } = gradeTake(takeSignal(tide, third), makeScore(tide, 438));
  assert.equal(beats[2].status, "uncertain");
  assert.equal(beats[2].cents, null);
  assert.equal(beats[2].coverage, 0);
  assert.ok(beats[2].uncertain > 0);
  const unsure = track.filter(frame => frame.beat === 2 && frame.voicing === "uncertain");
  assert.ok(unsure.length > 0);
  assert.ok(unsure.every(frame => frame.hz === null && frame.rawHz !== null));
  const summary = summarize(beats);
  assert.equal(summary.uncertain, 1);
  assert.equal(summary.measured, 4);
  assert.equal(summary.expected, 5);
  // 存疑拍在导出中同样单列，复听位置仍是实际判定的拍区间
  const record = captureReview({ phrase: tide, take: third, reference: { hz: 438, backgroundId: "hall", frames: 40 }, focusBeat: 2, beats }, "one", 1);
  const rows = reviewCsv(record).trimEnd().split("\r\n");
  assert.match(rows[0], /uncertain_windows,corrected_windows/);
  assert.match(rows[3], /^low-tide,tide-third,438\.000,3,1,3,1\.4286,2\.1429,245\.819,0\.000,[1-9]\d*,0,,uncertain,yes$/);
  assert.match(rows[1], /^low-tide,tide-third,438\.000,1,1,1,0\.0000,0\.7143,195\.107,[\d.]+,\d+,[1-9]\d*,-\d+\.\d,voiced,$/);
});

test("guide contains calibrated target PCM and a metronome click on a rest", () => {
  const score = makeScore(willow, 442);
  const withClicks = scoreSignal(score, true);
  const withoutClicks = scoreSignal(score, false);
  const frame = pitchTrack(withoutClicks).find(frame => frame.time > 0.20);
  close(frame.hz, score[0].targetHz, 0.6);
  const start = Math.round(score[3].start * sampleRate);
  assert.ok(withClicks.pcm.slice(start, start + 640).some(value => Math.abs(value) > 0.15));
  assert.ok(withoutClicks.pcm.slice(start, start + 640).every(value => value === 0));
  assert.deepEqual(sampleRange(withClicks, score[1].start, score[1].end), { offset: 0.6, duration: 0.6 });
  assert.equal(sampleRange(withClicks, -1, 10).duration, withClicks.pcm.length / sampleRate);
});

test("the journal reopens the captured reference, measurements and focus for export", () => {
  const map = new Map();
  const storage = { getItem: key => map.get(key) ?? null, setItem: (key, value) => map.set(key, value) };
  const reference = { hz: 442, backgroundId: "room", frames: 57 };
  const beats = gradeTake(takeSignal(willow, first), makeScore(willow, reference.hz)).beats;
  const record = captureReview({ phrase: willow, take: first, reference, focusBeat: 1, beats }, "one", 1);
  saveReview(storage, record);
  reference.hz = 440;
  beats[1].cents = 0;
  const [saved] = readJournal(storage);
  assert.equal(saved.reference.hz, 442);
  assert.equal(saved.focusBeat, 1);
  assert.ok(saved.beats[1].cents < -20);
  const rows = reviewCsv(saved).trimEnd().split("\r\n");
  assert.equal(rows.length, 9);
  assert.match(rows[2], /^willow,willow-first,442\.000,2,1,2,0\.6000,1\.2000,[\d.]+,[\d.]+,\d+,\d+,-\d+\.\d,voiced,yes$/);
  assert.match(rows[4], /,,0\.000,0,0,,rest,$/);
  map.set(recordsKey, "invalid");
  assert.throws(() => saveReview(storage, saved));
  assert.equal(map.get(recordsKey), "invalid");
});

// PocketAir Web Audio Engine: Zero-latency drum kits, bass/chord backing sequencer & ms-drift telemetry

const KEY_ROOTS = {
  Em: 40, // E2 MIDI
  Am: 45, // A2
  Cm: 36, // C2
  Dm: 38, // D2
  G: 43,  // G2
};

function midiToFreq(midi) {
  return 440 * Math.pow(2, (midi - 69) / 12);
}

// 16-step or 32-step patterns: bass intervals (semitones from root, null = rest), chord steps, auto-kick steps
const GENRE_PATTERNS = {
  seven_nation_army: {
    steps: 128,
    // Authentic 8-bar White Stripes progression in Em (123 BPM):
    // Bars 1-6 (steps 0..95): 3 full repeats of the iconic 2-bar Em fuzz riff (E - E - G - E - D | C - B)
    // Bar 7 (steps 96..111):  Driving G 8th-note build-up with Floor Tom
    // Bar 8 (steps 112..127): Driving A 8th-note crescendo -> CRASH on beat 1!
    bass: [
      // Riff 1 (Bars 1-2: 0..31)
      0, null, null, null, null, null, 0, null, 3, null, null, 0, null, null, -2, null,
      -4, null, null, null, null, null, null, null, -5, null, null, null, null, null, null, null,
      // Riff 2 (Bars 3-4: 32..63)
      0, null, null, null, null, null, 0, null, 3, null, null, 0, null, null, -2, null,
      -4, null, null, null, null, null, null, null, -5, null, null, null, null, null, null, null,
      // Riff 3 (Bars 5-6: 64..95)
      0, null, null, null, null, null, 0, null, 3, null, null, 0, null, null, -2, null,
      -4, null, null, null, null, null, null, null, -5, null, null, null, null, null, null, null,
      // Bar 7 (96..111): Driving G build-up
      3, null, 3, null, 3, null, 3, null, 3, null, 3, null, 3, null, 3, null,
      // Bar 8 (112..127): Driving A crescendo into Crash!
      5, null, 5, null, 5, null, 5, null, 5, null, 5, null, 5, null, 5, null,
    ],
    bassDur: {
      0: 5.5, 6: 1.8, 8: 2.7, 11: 2.7, 14: 1.9, 16: 7.4, 24: 7.4,
      32: 5.5, 38: 1.8, 40: 2.7, 43: 2.7, 46: 1.9, 48: 7.4, 56: 7.4,
      64: 5.5, 70: 1.8, 72: 2.7, 75: 2.7, 78: 1.9, 80: 7.4, 88: 7.4,
    },
    chords: [0, 16, 24, 32, 48, 56, 64, 80, 88, 96, 112],
    // Four-on-the-floor kick stomp across all 8 bars
    kick: [
      0, 4, 8, 12, 16, 20, 24, 28,
      32, 36, 40, 44, 48, 52, 56, 60,
      64, 68, 72, 76, 80, 84, 88, 92,
      96, 100, 104, 108, 112, 116, 120, 124,
    ],
    hihat: [
      0, 4, 8, 12, 16, 20, 24, 28,
      32, 36, 40, 44, 48, 52, 56, 60,
      64, 68, 72, 76, 80, 84, 88, 92,
    ],
    snare: [
      4, 12, 20, 28,
      36, 44, 52, 60,
      68, 76, 84, 92,
      100, 108, 116, 124,
    ],
    // Floor Tom build-up in Bars 7-8 + Crash on Beat 1!
    tom: [96, 100, 104, 108, 112, 114, 116, 118, 120, 122, 124, 126],
    crash: [0],
    minor: true,
    fuzzBass: true,
  },
  funk: {
    steps: 16,
    bass: [0, null, 0, null, null, 3, 5, null, 7, null, 5, 3, null, 0, -2, null],
    chords: [0, 4, 10, 14],
    kick: [0, 6, 8, 10],
    hihat: [0, 2, 4, 6, 8, 10, 12, 14],
    snare: [4, 12],
    minor: true,
  },
  lofi: {
    steps: 16,
    bass: [0, null, null, null, null, null, 3, null, 5, null, null, null, 7, null, 5, null],
    chords: [0, 8],
    kick: [0, 7, 10],
    hihat: [0, 2, 4, 6, 8, 10, 12, 14],
    snare: [4, 12],
    minor: true,
  },
  rock: {
    steps: 16,
    bass: [0, 0, null, 0, 5, 5, null, 5, 7, 7, null, 7, 5, null, 3, null],
    chords: [0, 4, 8, 12],
    kick: [0, 6, 8, 14],
    hihat: [0, 2, 4, 6, 8, 10, 12, 14],
    snare: [4, 12],
    minor: true,
  },
  disco: {
    steps: 16,
    bass: [0, 12, 0, 12, 3, 15, 3, 15, 5, 17, 5, 17, 7, 19, 5, 17],
    chords: [2, 6, 10, 14],
    kick: [0, 4, 8, 12],
    hihat: [2, 6, 10, 14],
    snare: [4, 12],
    minor: true,
  },
};

function makeDistortionCurve(amount = 28) {
  const n = 256;
  const curve = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const x = (i * 2) / n - 1;
    curve[i] = ((3 + amount) * x * 20 * (Math.PI / 180)) / (Math.PI + amount * Math.abs(x));
  }
  return curve;
}

export class AudioEngine {
  constructor() {
    this.ctx = null;
    this.masterGain = null;
    this.noiseBuffer = null;

    this.kit = "acoustic"; // acoustic | lofi | 808
    this.bpm = 123;
    this.genre = "seven_nation_army";
    this.key = "Em";
    this.autoKick = true;
    this.fuzzCurve = makeDistortionCurve(34);

    this.isPlaying = false;
    this.currentStep = 0;
    this.nextStepTime = 0;
    this.gridAnchorTime = 0;
    this.schedulerTimer = null;

    // Telemetry, gamification & calibration state
    this.hits = []; // { drum, driftMs, time, velocity }
    this.maxHitsWindow = 40;
    this.stats = { perfect: 0, good: 0, miss: 0, streak: 0, bestStreak: 0 };
    this.calibrationOffsetMs = 0; // Measured webcam+CV latency offset (ms)
    this.calTimer = null;
    this.calBeatTimes = []; // Exact AudioContext timestamps of active calibration clicks
    this.onStepCallback = null;
    this.onHitCallback = null;
  }

  ensureContext() {
    if (!this.ctx) {
      const AudioCtx = window.AudioContext || window.webkitAudioContext;
      this.ctx = new AudioCtx({ latencyHint: "interactive" });
      this.masterGain = this.ctx.createGain();
      this.masterGain.gain.value = 0.85;
      this.masterGain.connect(this.ctx.destination);
      this.noiseBuffer = this._createNoiseBuffer();
    }
    if (this.ctx.state === "suspended") {
      this.ctx.resume();
    }
    return this.ctx;
  }

  _createNoiseBuffer() {
    const length = this.ctx.sampleRate * 1.5;
    const buffer = this.ctx.createBuffer(1, length, this.ctx.sampleRate);
    const data = buffer.getChannelData(0);
    for (let i = 0; i < length; i++) {
      data[i] = Math.random() * 2 - 1;
    }
    return buffer;
  }

  setKit(kit) {
    if (["acoustic", "lofi", "808"].includes(kit)) {
      this.kit = kit;
    }
  }

  setAutoKick(enabled) {
    this.autoKick = Boolean(enabled);
  }

  startJam({ bpm = 123, genre = "seven_nation_army", key = "Em" } = {}) {
    this.ensureContext();
    const nextBpm = Math.max(60, Math.min(160, Number(bpm) || 123));
    const nextGenre = GENRE_PATTERNS[genre] ? genre : "seven_nation_army";
    const nextKey = KEY_ROOTS[key] ? key : "Em";

    const bpmChanged = nextBpm !== this.bpm;
    const genreChanged = nextGenre !== this.genre;
    this.bpm = nextBpm;
    this.genre = nextGenre;
    this.key = nextKey;

    if (this.isPlaying) {
      // Keep beat-grid anchor accurate when BPM or pattern length changes live
      if (bpmChanged || genreChanged) {
        const pattern = GENRE_PATTERNS[this.genre];
        this.currentStep = this.currentStep % (pattern.steps || 16);
        this.gridAnchorTime = this.nextStepTime;
      }
      return;
    }

    this.isPlaying = true;
    this.currentStep = 0;
    this.nextStepTime = this.ctx.currentTime + 0.08;
    this.gridAnchorTime = this.nextStepTime;
    this.hits = [];
    this.stats = { perfect: 0, good: 0, miss: 0, streak: 0, bestStreak: 0 };

    this.schedulerTimer = setInterval(() => this._scheduler(), 25);
  }

  getCalibrationNotes(lookaheadSec = 2.0, lookbehindSec = 0.14) {
    if (!this.calTimer || !this.ctx || !this.calBeatDur) return [];
    const now = this.ctx.currentTime;
    const minK = Math.max(0, Math.floor((now - lookbehindSec - this.calFirstActiveTime) / this.calBeatDur));
    const maxK = Math.ceil((now + lookaheadSec - this.calFirstActiveTime) / this.calBeatDur);
    const notes = [];
    for (let k = minK; k <= maxK; k++) {
      const noteTime = this.calFirstActiveTime + k * this.calBeatDur;
      const timeUntil = noteTime - now;
      if (timeUntil < -lookbehindSec || timeUntil > lookaheadSec) continue;
      // Show notes in both Hi-Hat and Snare lanes so user can snap either hand on each click
      notes.push({ drum: "hihat", timeUntil, step: k });
      notes.push({ drum: "snare", timeUntil, step: k });
    }
    return notes;
  }

  getUpcomingNotes(lookaheadSec = 1.8, lookbehindSec = 0.14) {
    if (!this.isPlaying && this.calTimer) {
      return this.getCalibrationNotes(lookaheadSec, lookbehindSec);
    }
    if (!this.isPlaying || !this.ctx) return [];
    const pattern = GENRE_PATTERNS[this.genre] || GENRE_PATTERNS.seven_nation_army;
    const totalSteps = pattern.steps || 16;
    const stepDuration = 60.0 / this.bpm / 4.0;
    const now = this.ctx.currentTime;

    // Anchor at the next unscheduled step and walk backward/forward to cover the visual window
    const anchorTime = this.nextStepTime;
    const anchorStep = this.currentStep;

    const minDelta = Math.floor((now - lookbehindSec - anchorTime) / stepDuration);
    const maxDelta = Math.ceil((now + lookaheadSec - anchorTime) / stepDuration);

    const hihatSet = new Set(pattern.hihat || []);
    const snareSet = new Set(pattern.snare || []);
    const kickSet = new Set(pattern.kick || []);
    const tomSet = new Set(pattern.tom || []);
    const crashSet = new Set(pattern.crash || []);

    const notes = [];
    for (let d = minDelta; d <= maxDelta; d++) {
      const noteTime = anchorTime + d * stepDuration;
      const timeUntil = noteTime - now;
      if (timeUntil < -lookbehindSec || timeUntil > lookaheadSec) continue;

      const step = (((anchorStep + d) % totalSteps) + totalSteps) % totalSteps;
      if (hihatSet.has(step)) notes.push({ drum: "hihat", timeUntil, step });
      if (snareSet.has(step)) notes.push({ drum: "snare", timeUntil, step });
      if (kickSet.has(step)) notes.push({ drum: "kick", timeUntil, step });
      if (tomSet.has(step)) notes.push({ drum: "tom", timeUntil, step });
      if (crashSet.has(step)) notes.push({ drum: "crash", timeUntil, step });
    }
    return notes;
  }

  stopJam() {
    this.isPlaying = false;
    if (this.schedulerTimer) {
      clearInterval(this.schedulerTimer);
      this.schedulerTimer = null;
    }
  }

  _scheduler() {
    if (!this.isPlaying || !this.ctx) return;
    const lookahead = 0.12;
    const stepDuration = 60.0 / this.bpm / 4.0; // 16th note
    const pattern = GENRE_PATTERNS[this.genre] || GENRE_PATTERNS.seven_nation_army;
    const totalSteps = pattern.steps || 16;

    while (this.nextStepTime < this.ctx.currentTime + lookahead) {
      // Keep grid anchor locked to quarter-note downbeats for accurate ms drift
      if (this.currentStep % 4 === 0) {
        this.gridAnchorTime = this.nextStepTime;
      }
      this._scheduleStep(this.currentStep, this.nextStepTime, stepDuration);
      this.nextStepTime += stepDuration;
      this.currentStep = (this.currentStep + 1) % totalSteps;
    }
  }

  _scheduleStep(step, time, stepDuration) {
    const pattern = GENRE_PATTERNS[this.genre] || GENRE_PATTERNS.seven_nation_army;
    const rootMidi = KEY_ROOTS[this.key] || 40;

    // Quarter-note pulse indicator for UI (step % 16 maps 2-bar patterns onto 4 beats)
    if (this.onStepCallback) {
      const delayMs = Math.max(0, (time - this.ctx.currentTime) * 1000);
      setTimeout(() => this.onStepCallback(step), delayMs);
    }

    // Auto-Kick
    if (this.autoKick && pattern.kick.includes(step)) {
      this._synthKick(time, 0.9);
      if (this.onHitCallback) {
        const delayMs = Math.max(0, (time - this.ctx.currentTime) * 1000);
        setTimeout(() => this.onHitCallback("kick", 0.9, true, 0), delayMs);
      }
    }

    // Bass note
    const bassInterval = pattern.bass[step];
    if (bassInterval !== null && bassInterval !== undefined) {
      const durSteps = pattern.bassDur?.[step] || 1.45;
      const freq = midiToFreq(rootMidi + bassInterval);
      if (pattern.fuzzBass) {
        this._synthFuzzRiff(time, freq, stepDuration * durSteps);
      } else {
        this._synthBass(time, freq, stepDuration * durSteps);
      }
    }

    // Chord stab
    if (pattern.chords.includes(step) && !pattern.fuzzBass) {
      const chordIntervals = this.key === "G" ? [0, 4, 7, 11] : [0, 3, 7, 10];
      const chordBase = rootMidi + 12;
      this._synthChord(
        time,
        chordIntervals.map((iv) => midiToFreq(chordBase + iv)),
        this.genre === "lofi" ? stepDuration * 4.2 : stepDuration * 1.6
      );
    }
  }

  setCalibrationOffsetMs(ms) {
    this.calibrationOffsetMs = Math.max(-40, Math.min(180, Number(ms) || 0));
  }

  startCalibrationClick({ bpm = 100, countIn = 4, onBeat = null } = {}) {
    this.stopJam();
    this.stopCalibrationClick();
    const ctx = this.ensureContext();

    const beatDur = 60.0 / bpm;
    let beatIndex = 0;
    let nextBeatTime = ctx.currentTime + 0.15;
    this.calBeatTimes = [];
    this.calBeatDur = beatDur;
    this.calFirstActiveTime = nextBeatTime + countIn * beatDur;

    const schedule = () => {
      const lookahead = 0.15;
      while (nextBeatTime < ctx.currentTime + lookahead) {
        const idx = beatIndex;
        const scheduledTime = nextBeatTime;
        const isCountIn = idx < countIn;
        const isAccent = idx % 4 === 0;

        this._synthClick(scheduledTime, isCountIn ? (isAccent ? 1200 : 900) : (isAccent ? 1500 : 1050));

        if (!isCountIn) {
          this.calBeatTimes.push(scheduledTime);
          if (this.calBeatTimes.length > 32) this.calBeatTimes.shift();
        }

        if (onBeat) {
          const delayMs = Math.max(0, (scheduledTime - ctx.currentTime) * 1000);
          setTimeout(() => onBeat({ idx, isCountIn, countInLeft: Math.max(0, countIn - idx) }), delayMs);
        }

        nextBeatTime += beatDur;
        beatIndex += 1;
      }
    };

    schedule();
    this.calTimer = setInterval(schedule, 30);
  }

  stopCalibrationClick() {
    if (this.calTimer) {
      clearInterval(this.calTimer);
      this.calTimer = null;
    }
    this.calBeatTimes = [];
  }

  measureCalibrationOffsetMs() {
    if (!this.ctx || this.calBeatTimes.length === 0) return null;
    const now = this.ctx.currentTime;
    let bestDiff = null;
    for (const bt of this.calBeatTimes) {
      const diff = (now - bt) * 1000;
      if (bestDiff === null || Math.abs(diff) < Math.abs(bestDiff)) {
        bestDiff = diff;
      }
    }
    // Reject obvious wild outliers (> 260ms away from any click)
    if (bestDiff === null || Math.abs(bestDiff) > 260) return null;
    return Math.round(bestDiff);
  }

  _synthClick(time, freq = 1100) {
    const osc = this.ctx.createOscillator();
    const gain = this.ctx.createGain();
    osc.type = "triangle";
    osc.frequency.setValueAtTime(freq, time);
    osc.frequency.exponentialRampToValueAtTime(freq * 0.55, time + 0.035);
    gain.gain.setValueAtTime(0.42, time);
    gain.gain.exponentialRampToValueAtTime(0.001, time + 0.045);
    osc.connect(gain);
    gain.connect(this.masterGain);
    osc.start(time);
    osc.stop(time + 0.055);
  }

  triggerDrum(drum, velocity = 0.85, isAuto = false, meta = null) {
    const ctx = this.ensureContext();
    const now = ctx.currentTime;
    const vel = Math.max(0.25, Math.min(1.0, velocity));

    switch (drum) {
      case "kick":
        this._synthKick(now, vel);
        break;
      case "snare":
        this._synthSnare(now, vel);
        break;
      case "hihat":
        this._synthHiHat(now, vel);
        break;
      case "tom":
        this._synthTom(now, vel);
        break;
      case "crash":
        this._synthCrash(now, vel);
        break;
      default:
        return null;
    }

    let driftMs = null;
    if (!isAuto && this.isPlaying) {
      driftMs = this._recordTiming(drum, now, vel, meta);
    }

    if (this.onHitCallback) {
      this.onHitCallback(drum, vel, isAuto, driftMs);
    }
    return driftMs;
  }

  _recordTiming(drum, hitTime, velocity, meta = null) {
    // Compensate for residual calibrated webcam/CV latency (net of any client-side prediction lead)
    let compensatedHitTime = hitTime;
    if (meta && meta.source === "vision") {
      const residualMs = this.calibrationOffsetMs - (meta.predictedLeadMs || 0);
      compensatedHitTime = hitTime - residualMs / 1000.0;
    }

    // Compare against nearest 8th-note grid (half a beat) so standard grooves score cleanly
    const eighthDur = 60.0 / this.bpm / 2.0;
    const elapsed = compensatedHitTime - this.gridAnchorTime;
    const nearestIdx = Math.round(elapsed / eighthDur);
    const nearestGridTime = this.gridAnchorTime + nearestIdx * eighthDur;
    const driftMs = Math.round((compensatedHitTime - nearestGridTime) * 1000);
    const absDrift = Math.abs(driftMs);
    if (absDrift <= 28) {
      this.stats.perfect += 1;
      this.stats.streak += 1;
      if (this.stats.streak > this.stats.bestStreak) this.stats.bestStreak = this.stats.streak;
    } else if (absDrift <= 65) {
      this.stats.good += 1;
      this.stats.streak += 1;
      if (this.stats.streak > this.stats.bestStreak) this.stats.bestStreak = this.stats.streak;
    } else {
      this.stats.miss += 1;
      this.stats.streak = 0;
    }

    this.hits.push({ drum, driftMs, time: compensatedHitTime, velocity });
    if (this.hits.length > this.maxHitsWindow) {
      this.hits.shift();
    }
    return driftMs;
  }

  getTelemetrySnapshot() {
    if (this.hits.length === 0) {
      return {
        totalHits: 0,
        pocketScore: 100,
        avgDriftMs: 0,
        absAvgDriftMs: 0,
        byDrum: {},
        stats: { ...this.stats },
        bpm: this.bpm,
        genre: this.genre,
        kit: this.kit,
      };
    }

    let sumDrift = 0;
    let sumAbs = 0;
    const byDrumAcc = {};

    for (const h of this.hits) {
      sumDrift += h.driftMs;
      sumAbs += Math.abs(h.driftMs);
      if (!byDrumAcc[h.drum]) byDrumAcc[h.drum] = { sum: 0, count: 0 };
      byDrumAcc[h.drum].sum += h.driftMs;
      byDrumAcc[h.drum].count += 1;
    }

    const avgDriftMs = Math.round(sumDrift / this.hits.length);
    const absAvgDriftMs = Math.round(sumAbs / this.hits.length);
    // 0ms abs drift = 100%, 85ms+ = ~35%
    const pocketScore = Math.max(20, Math.min(100, Math.round(100 - absAvgDriftMs * 0.78)));

    const byDrum = {};
    for (const [d, val] of Object.entries(byDrumAcc)) {
      byDrum[d] = {
        hits: val.count,
        avgDriftMs: Math.round(val.sum / val.count),
      };
    }

    return {
      totalHits: this.hits.length,
      pocketScore,
      avgDriftMs,
      absAvgDriftMs,
      byDrum,
      stats: { ...this.stats },
      bpm: this.bpm,
      genre: this.genre,
      kit: this.kit,
    };
  }

  getTelemetryPrompt(requestCoaching = false) {
    const t = this.getTelemetrySnapshot();
    const drumParts = Object.entries(t.byDrum)
      .map(([d, info]) => `${d}: ${info.avgDriftMs >= 0 ? "+" : ""}${info.avgDriftMs}ms (${info.hits} hits)`)
      .join(", ");

    const base = `[TELEMETRY] Jam=${this.isPlaying ? "ON" : "OFF"} | BPM=${t.bpm} | Genre=${t.genre} | Kit=${t.kit} | Hits=${t.totalHits} | Perfect=${t.stats.perfect} Good=${t.stats.good} Miss=${t.stats.miss} Streak=${t.stats.streak} | PocketScore=${t.pocketScore}% | AvgDrift=${t.avgDriftMs >= 0 ? "+" : ""}${t.avgDriftMs}ms (negative=rushing, positive=dragging) | PerDrum=[${drumParts || "none yet"}]`;

    if (requestCoaching) {
      return `${base}\nGive me quick, specific live spoken drum coaching based on these exact numbers!`;
    }
    return base;
  }

  // ==================== DRUM SYNTHS (100% Pure Web Audio) ====================

  _humanizePitch(amount = 0.015) {
    return 1 + (Math.random() * 2 - 1) * amount;
  }

  _velocityDynamics(vel) {
    const clamped = Math.max(0.25, Math.min(1.0, vel));
    const norm = (clamped - 0.25) / 0.75; // 0 = soft ghost note, 1 = hard accent
    const gain = Math.pow(clamped, 1.35);
    return { norm, gain };
  }

  _synthKick(time, vel) {
    const { norm, gain: velGain } = this._velocityDynamics(vel);
    const jitter = this._humanizePitch(0.012);

    const is808 = this.kit === "808";
    const isLofi = this.kit === "lofi";

    // Punchy pitch-swept body oscillator
    const osc = this.ctx.createOscillator();
    const toneFilter = this.ctx.createBiquadFilter();
    const gain = this.ctx.createGain();
    osc.type = "sine";

    const startFreq = (is808 ? 142 : isLofi ? 118 : 162) * jitter;
    const endFreq = (is808 ? 36 : isLofi ? 48 : 45) * jitter;
    const decay = is808 ? 0.48 : isLofi ? 0.24 : 0.28;

    osc.frequency.setValueAtTime(startFreq, time);
    osc.frequency.exponentialRampToValueAtTime(endFreq, time + (is808 ? 0.14 : 0.075));

    toneFilter.type = "lowpass";
    toneFilter.frequency.setValueAtTime(
      isLofi ? 550 + 650 * norm : 1200 + 2800 * norm,
      time
    );

    gain.gain.setValueAtTime(velGain * 1.18, time);
    gain.gain.exponentialRampToValueAtTime(0.001, time + decay);

    osc.connect(toneFilter);
    toneFilter.connect(gain);
    gain.connect(this.masterGain);

    osc.start(time);
    osc.stop(time + decay + 0.02);

    // Beater click transient (warm on light hits, crisp punch on accents)
    const click = this.ctx.createBufferSource();
    click.buffer = this.noiseBuffer;

    const clickFilter = this.ctx.createBiquadFilter();
    clickFilter.type = "bandpass";
    clickFilter.frequency.value = (isLofi ? 950 : is808 ? 1600 : 2400) * jitter;
    clickFilter.Q.value = 1.4;

    const clickGain = this.ctx.createGain();
    const clickAmp = velGain * (0.06 + 0.22 * norm);
    clickGain.gain.setValueAtTime(clickAmp, time);
    clickGain.gain.exponentialRampToValueAtTime(0.001, time + 0.018);

    click.connect(clickFilter);
    clickFilter.connect(clickGain);
    clickGain.connect(this.masterGain);

    click.start(time);
    click.stop(time + 0.024);
  }

  _synthSnare(time, vel) {
    const { norm, gain: velGain } = this._velocityDynamics(vel);
    const jitter = this._humanizePitch(0.015);

    const is808 = this.kit === "808";
    const isLofi = this.kit === "lofi";

    // Snare wire noise snap with velocity-controlled warmth/brightness
    const noise = this.ctx.createBufferSource();
    noise.buffer = this.noiseBuffer;

    const shapeFilter = this.ctx.createBiquadFilter();
    shapeFilter.type = isLofi ? "bandpass" : "highpass";
    shapeFilter.frequency.value = (isLofi ? 1350 : is808 ? 1750 : 1150) * jitter;

    const velLowpass = this.ctx.createBiquadFilter();
    velLowpass.type = "lowpass";
    velLowpass.frequency.setValueAtTime(
      isLofi ? 1850 + 3200 * norm : 2400 + 8200 * norm,
      time
    );

    const noiseGain = this.ctx.createGain();
    const baseDecay = isLofi ? 0.14 : is808 ? 0.21 : 0.18;
    const snapDecay = baseDecay * (0.72 + 0.36 * norm);
    noiseGain.gain.setValueAtTime(velGain * 0.84, time);
    noiseGain.gain.exponentialRampToValueAtTime(0.001, time + snapDecay);

    noise.connect(shapeFilter);
    shapeFilter.connect(velLowpass);
    velLowpass.connect(noiseGain);
    noiseGain.connect(this.masterGain);

    noise.start(time);
    noise.stop(time + snapDecay + 0.02);

    // Drum shell body tone
    const osc = this.ctx.createOscillator();
    const oscGain = this.ctx.createGain();
    osc.type = "triangle";
    osc.frequency.setValueAtTime((isLofi ? 175 : is808 ? 195 : 215) * jitter, time);
    osc.frequency.exponentialRampToValueAtTime(110 * jitter, time + 0.075);
    oscGain.gain.setValueAtTime(velGain * 0.58, time);
    oscGain.gain.exponentialRampToValueAtTime(0.001, time + 0.11);

    osc.connect(oscGain);
    oscGain.connect(this.masterGain);
    osc.start(time);
    osc.stop(time + 0.13);

    // Crisp stick-crack transient on medium/hard accents
    if (norm > 0.25) {
      const crack = this.ctx.createBufferSource();
      crack.buffer = this.noiseBuffer;
      const crackFilter = this.ctx.createBiquadFilter();
      crackFilter.type = "bandpass";
      crackFilter.frequency.value = (isLofi ? 2100 : 3100) * jitter;
      crackFilter.Q.value = 2.0;

      const crackGain = this.ctx.createGain();
      crackGain.gain.setValueAtTime(velGain * 0.26 * norm, time);
      crackGain.gain.exponentialRampToValueAtTime(0.001, time + 0.015);

      crack.connect(crackFilter);
      crackFilter.connect(crackGain);
      crackGain.connect(this.masterGain);

      crack.start(time);
      crack.stop(time + 0.022);
    }
  }

  _synthHiHat(time, vel) {
    const { norm, gain: velGain } = this._velocityDynamics(vel);
    const jitter = this._humanizePitch(0.015);

    const is808 = this.kit === "808";
    const isLofi = this.kit === "lofi";

    // Crisp air noise layer with velocity-mapped lowpass (warm ghost notes -> crisp accents)
    const noise = this.ctx.createBufferSource();
    noise.buffer = this.noiseBuffer;

    const hpFilter = this.ctx.createBiquadFilter();
    hpFilter.type = "highpass";
    hpFilter.frequency.value = (isLofi ? 5000 : is808 ? 8200 : 7000) * jitter;

    const lpFilter = this.ctx.createBiquadFilter();
    lpFilter.type = "lowpass";
    lpFilter.frequency.setValueAtTime(
      isLofi ? 6800 + 4800 * norm : 8000 + 8500 * norm,
      time
    );

    const gain = this.ctx.createGain();
    const baseDecay = isLofi ? 0.055 : is808 ? 0.06 : 0.068;
    const decay = baseDecay * (0.72 + 0.42 * norm);
    gain.gain.setValueAtTime(velGain * 0.48, time);
    gain.gain.exponentialRampToValueAtTime(0.001, time + decay);

    noise.connect(hpFilter);
    hpFilter.connect(lpFilter);
    lpFilter.connect(gain);
    gain.connect(this.masterGain);

    noise.start(time);
    noise.stop(time + decay + 0.015);

    // Subtle metallic partial shimmer for bronze/electronic hi-hat character
    const metalHp = this.ctx.createBiquadFilter();
    metalHp.type = "highpass";
    metalHp.frequency.value = isLofi ? 5800 : 7200;

    const metalGain = this.ctx.createGain();
    metalGain.gain.setValueAtTime(velGain * (is808 ? 0.095 : 0.06), time);
    metalGain.gain.exponentialRampToValueAtTime(0.001, time + decay * 0.85);

    metalHp.connect(metalGain);
    metalGain.connect(this.masterGain);

    const ratios = is808 ? [3420, 5190] : [3180, 4720];
    for (const freq of ratios) {
      const osc = this.ctx.createOscillator();
      osc.type = "square";
      osc.frequency.setValueAtTime(freq * jitter, time);
      osc.connect(metalHp);
      osc.start(time);
      osc.stop(time + decay + 0.01);
    }
  }

  _synthTom(time, vel) {
    const { norm, gain: velGain } = this._velocityDynamics(vel);
    const jitter = this._humanizePitch(0.015);

    const is808 = this.kit === "808";
    const isLofi = this.kit === "lofi";

    const osc = this.ctx.createOscillator();
    const toneFilter = this.ctx.createBiquadFilter();
    const gain = this.ctx.createGain();
    osc.type = is808 ? "sine" : "triangle";

    osc.frequency.setValueAtTime((isLofi ? 168 : is808 ? 190 : 215) * jitter, time);
    osc.frequency.exponentialRampToValueAtTime(92 * jitter, time + 0.18);

    toneFilter.type = "lowpass";
    toneFilter.frequency.setValueAtTime(900 + 3800 * norm, time);

    gain.gain.setValueAtTime(velGain * 0.88, time);
    gain.gain.exponentialRampToValueAtTime(0.001, time + 0.24);

    osc.connect(toneFilter);
    toneFilter.connect(gain);
    gain.connect(this.masterGain);

    osc.start(time);
    osc.stop(time + 0.26);

    // Subtle stick attack transient
    const stick = this.ctx.createBufferSource();
    stick.buffer = this.noiseBuffer;
    const stickFilter = this.ctx.createBiquadFilter();
    stickFilter.type = "bandpass";
    stickFilter.frequency.value = 1800 * jitter;
    stickFilter.Q.value = 1.6;

    const stickGain = this.ctx.createGain();
    stickGain.gain.setValueAtTime(velGain * (0.04 + 0.14 * norm), time);
    stickGain.gain.exponentialRampToValueAtTime(0.001, time + 0.016);

    stick.connect(stickFilter);
    stickFilter.connect(stickGain);
    stickGain.connect(this.masterGain);

    stick.start(time);
    stick.stop(time + 0.022);
  }

  _synthCrash(time, vel) {
    const { norm, gain: velGain } = this._velocityDynamics(vel);
    const jitter = this._humanizePitch(0.015);
    const isLofi = this.kit === "lofi";

    const noise = this.ctx.createBufferSource();
    noise.buffer = this.noiseBuffer;

    const hpFilter = this.ctx.createBiquadFilter();
    hpFilter.type = "highpass";
    hpFilter.frequency.value = (isLofi ? 3400 : 4400) * jitter;

    const lpFilter = this.ctx.createBiquadFilter();
    lpFilter.type = "lowpass";
    lpFilter.frequency.setValueAtTime(
      isLofi ? 5200 + 4800 * norm : 6000 + 10000 * norm,
      time
    );

    const decay = 0.58 + 0.24 * norm;
    const gain = this.ctx.createGain();
    gain.gain.setValueAtTime(velGain * 0.56, time);
    gain.gain.exponentialRampToValueAtTime(0.001, time + decay);

    noise.connect(hpFilter);
    hpFilter.connect(lpFilter);
    lpFilter.connect(gain);
    gain.connect(this.masterGain);

    noise.start(time);
    noise.stop(time + decay + 0.03);

    // Metallic cymbal shimmer partials
    const metalFilter = this.ctx.createBiquadFilter();
    metalFilter.type = "bandpass";
    metalFilter.frequency.value = (isLofi ? 3800 : 5200) * jitter;
    metalFilter.Q.value = 0.9;

    const metalGain = this.ctx.createGain();
    metalGain.gain.setValueAtTime(velGain * 0.075, time);
    metalGain.gain.exponentialRampToValueAtTime(0.001, time + decay * 0.65);

    metalFilter.connect(metalGain);
    metalGain.connect(this.masterGain);

    for (const freq of [2410, 3620, 5140]) {
      const osc = this.ctx.createOscillator();
      osc.type = "square";
      osc.frequency.setValueAtTime(freq * jitter, time);
      osc.connect(metalFilter);
      osc.start(time);
      osc.stop(time + decay * 0.68);
    }
  }

  // ==================== BACKING TRACK SYNTHS ====================

  _synthFuzzRiff(time, freq, duration) {
    // Jack White-style octave-down fuzzy semi-hollow guitar/bass riff
    const mainOsc = this.ctx.createOscillator();
    const upperOsc = this.ctx.createOscillator();
    mainOsc.type = "sawtooth";
    upperOsc.type = "triangle";

    mainOsc.frequency.setValueAtTime(freq, time);
    upperOsc.frequency.setValueAtTime(freq * 2, time);

    const shaper = this.ctx.createWaveShaper();
    shaper.curve = this.fuzzCurve;
    shaper.oversample = "2x";

    const filter = this.ctx.createBiquadFilter();
    filter.type = "lowpass";
    filter.Q.value = 2.0;
    filter.frequency.setValueAtTime(1350, time);
    filter.frequency.exponentialRampToValueAtTime(580, time + duration);

    const gain = this.ctx.createGain();
    gain.gain.setValueAtTime(0.001, time);
    gain.gain.linearRampToValueAtTime(0.24, time + 0.012);
    gain.gain.setValueAtTime(0.21, time + Math.max(0.02, duration - 0.04));
    gain.gain.exponentialRampToValueAtTime(0.001, time + duration);

    const upperGain = this.ctx.createGain();
    upperGain.gain.value = 0.38;

    mainOsc.connect(shaper);
    upperOsc.connect(upperGain);
    upperGain.connect(shaper);
    shaper.connect(filter);
    filter.connect(gain);
    gain.connect(this.masterGain);

    mainOsc.start(time);
    upperOsc.start(time);
    mainOsc.stop(time + duration + 0.02);
    upperOsc.stop(time + duration + 0.02);
  }

  _synthBass(time, freq, duration) {
    const osc = this.ctx.createOscillator();
    const filter = this.ctx.createBiquadFilter();
    const gain = this.ctx.createGain();

    osc.type = this.genre === "lofi" ? "triangle" : "sawtooth";
    osc.frequency.setValueAtTime(freq, time);

    filter.type = "lowpass";
    filter.Q.value = this.genre === "funk" ? 5 : 2;
    filter.frequency.setValueAtTime(this.genre === "funk" ? 950 : 520, time);
    filter.frequency.exponentialRampToValueAtTime(180, time + duration);

    gain.gain.setValueAtTime(0.24, time);
    gain.gain.exponentialRampToValueAtTime(0.001, time + duration);

    osc.connect(filter);
    filter.connect(gain);
    gain.connect(this.masterGain);

    osc.start(time);
    osc.stop(time + duration + 0.02);
  }

  _synthChord(time, freqs, duration) {
    const filter = this.ctx.createBiquadFilter();
    filter.type = "lowpass";
    filter.frequency.value = this.genre === "lofi" ? 1100 : 2100;

    const gain = this.ctx.createGain();
    gain.gain.setValueAtTime(0.001, time);
    gain.gain.linearRampToValueAtTime(0.09, time + 0.015);
    gain.gain.exponentialRampToValueAtTime(0.001, time + duration);

    filter.connect(gain);
    gain.connect(this.masterGain);

    for (const f of freqs) {
      const osc = this.ctx.createOscillator();
      osc.type = "triangle";
      osc.frequency.setValueAtTime(f, time);
      osc.connect(filter);
      osc.start(time);
      osc.stop(time + duration + 0.02);
    }
  }
}

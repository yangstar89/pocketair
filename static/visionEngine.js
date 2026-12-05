// PocketAir Vision Engine: 60 FPS HandLandmarker Drum Hit Detection
// + Optional Decoupled PoseLandmarker for 3D Bird's-Eye Behind-Drummer Simulation & Right-Leg Kick

import {
  FilesetResolver,
  HandLandmarker,
  PoseLandmarker,
} from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.18";

const WASM_URL =
  "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.18/wasm";
const HAND_MODEL_URL =
  "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task";
const POSE_MODEL_URL =
  "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task";

const DRUM_COLORS = {
  hihat: "#38bdf8", // Cyan — Left
  snare: "#f472b6", // Pink — Center-Low
  kick: "#34d399",  // Green — Auto-Kick / Space / Leg Cam
  tom: "#a78bfa",   // Purple — Right-Low
  crash: "#fbbf24", // Amber — High Right
};

// Convex Voronoi spatial drum centroids (normalized 0..1 screen space, zero dead zones!)
const DRUM_CENTROIDS = [
  { id: "hihat", label: "HI-HAT", x: 0.24, y: 0.56, color: DRUM_COLORS.hihat },
  { id: "snare", label: "SNARE", x: 0.50, y: 0.70, color: DRUM_COLORS.snare },
  { id: "tom", label: "TOM", x: 0.76, y: 0.68, color: DRUM_COLORS.tom },
  { id: "crash", label: "CRASH", x: 0.78, y: 0.34, color: DRUM_COLORS.crash },
];

const HAND_CONNECTIONS = [
  [0, 1], [1, 2], [2, 3], [3, 4],
  [0, 5], [5, 6], [6, 7], [7, 8],
  [0, 9], [9, 10], [10, 11], [11, 12],
  [0, 13], [13, 14], [14, 15], [15, 16],
  [0, 17], [17, 18], [18, 19], [19, 20],
  [5, 9], [9, 13], [13, 17],
];

export class VisionEngine {
  constructor(videoEl, canvasEl, onDrumHit) {
    this.video = videoEl;
    this.canvas = canvasEl;
    this.ctx = canvasEl.getContext("2d");
    this.onDrumHit = onDrumHit;

    this.handLandmarker = null;
    this.poseLandmarker = null;
    this.visionFileset = null;

    this.running = false;
    this.legKickEnabled = false;
    this.swapHands = false;
    this.showSkeleton = false; // Auto-ON during Calibration, toggleable anytime
    this.viewMode = "cam"; // "cam" | "birdseye"

    this.sensitivity = 0.8;
    this.minTravel = 0.025;
    this.hihatCooldownMs = 145;
    this.snareCooldownMs = 165;
    this.calibrating = false;
    this.predictionEnabled = false;
    this.predictionLookaheadMs = 0;
    this.strikePlaneY = null;

    // Rolling movement telemetry for closed-loop Gemini 4 Live self-tuning
    this.motionLog = [];
    this.nearMisses = 0;
    this.rapidPairs = 0;

    this.lastVideoTime = -1;
    this.lastFrameTs = 0;
    this.lastDetectTs = 0;
    this.fps = 0;

    // Per-role hand state machine ("hihat" = Right Hand, "snare" = Left Hand)
    // Uses rigid metacarpal knuckle bar (5, 9, 17) — ignores finger wiggles, fires ONCE at bottom of downstroke!
    this.roleState = {
      hihat: {
        prevY: null,
        vy: 0,
        prevPitch: null,
        omegaPitch: 0,
        pitchDeg: 0,
        armed: true,
        phase: "UP",
        bottomY: 0,
        strokeStartY: 0,
        lowestY: 0,
        peakDownVy: 0,
        peakStrikeScore: 0,
        lastHitTs: 0,
        pt: null,
        landmarks: null,
        trail: [],
      },
      snare: {
        prevY: null,
        vy: 0,
        prevPitch: null,
        omegaPitch: 0,
        pitchDeg: 0,
        armed: true,
        phase: "UP",
        bottomY: 0,
        strokeStartY: 0,
        lowestY: 0,
        peakDownVy: 0,
        peakStrikeScore: 0,
        lastHitTs: 0,
        pt: null,
        landmarks: null,
        trail: [],
      },
    };

    // Decoupled smoothed Pose state (ONLY for 3D Bird's-Eye visual & optional Leg Cam!)
    this.smoothPose2D = null;
    this.smoothWorldPose = null;
    this.latestPose2D = null;
    this.latestWorldPose = null;

    // Right-leg kick state machine
    this.legState = {
      prevY: null,
      vy: 0,
      armed: true,
      lastHitTs: 0,
      pt: null,
      source: null,
      debugVy: 0,
    };

    // Visual effects
    this.padFlash = { hihat: 0, snare: 0, kick: 0, tom: 0, crash: 0 };
    this.ripples = [];
    this.judgements = [];

    // Rhythm-game falling note highway
    this.noteHighwayEnabled = true;
    this.getUpcomingNotes = null;
    this.isAutoKick = () => true;

    // Offscreen canvas for lightweight Gemini video snapshots
    this.snapCanvas = document.createElement("canvas");
    this.snapCanvas.width = 320;
    this.snapCanvas.height = 180;
    this.snapCtx = this.snapCanvas.getContext("2d");
  }

  async init(onStatus) {
    if (this.handLandmarker) return;
    if (onStatus) onStatus("Loading MediaPipe Hand Landmarker...");
    this.visionFileset = await FilesetResolver.forVisionTasks(WASM_URL);

    try {
      this.handLandmarker = await HandLandmarker.createFromOptions(
        this.visionFileset,
        {
          baseOptions: { modelAssetPath: HAND_MODEL_URL, delegate: "GPU" },
          runningMode: "VIDEO",
          numHands: 2,
          minHandDetectionConfidence: 0.45,
          minHandPresenceConfidence: 0.45,
          minTrackingConfidence: 0.45,
        }
      );
    } catch {
      this.handLandmarker = await HandLandmarker.createFromOptions(
        this.visionFileset,
        {
          baseOptions: { modelAssetPath: HAND_MODEL_URL, delegate: "CPU" },
          runningMode: "VIDEO",
          numHands: 2,
        }
      );
    }
    if (onStatus) onStatus("Hand tracking ready (Right = Hi-Hat, Left = Snare)");
  }

  async _ensurePoseLandmarker(onStatus) {
    if (this.poseLandmarker) return;
    if (onStatus) onStatus("Loading Pose model for 3D Bird's-Eye / Leg Cam...");
    if (!this.visionFileset) {
      this.visionFileset = await FilesetResolver.forVisionTasks(WASM_URL);
    }
    try {
      this.poseLandmarker = await PoseLandmarker.createFromOptions(
        this.visionFileset,
        {
          baseOptions: { modelAssetPath: POSE_MODEL_URL, delegate: "GPU" },
          runningMode: "VIDEO",
          numPoses: 1,
        }
      );
    } catch {
      this.poseLandmarker = await PoseLandmarker.createFromOptions(
        this.visionFileset,
        {
          baseOptions: { modelAssetPath: POSE_MODEL_URL, delegate: "CPU" },
          runningMode: "VIDEO",
          numPoses: 1,
        }
      );
    }
  }

  async setViewMode(mode, onStatus) {
    this.viewMode = mode === "birdseye" ? "birdseye" : "cam";
    if (this.viewMode === "birdseye") {
      await this._ensurePoseLandmarker(onStatus);
    }
  }

  async setLegKickEnabled(enabled, onStatus) {
    this.legKickEnabled = Boolean(enabled);
    if (this.legKickEnabled) {
      await this._ensurePoseLandmarker(onStatus);
      if (onStatus) onStatus("Right-Leg Kick Pose tracking active");
    }
  }

  setSwapHands(swapped) {
    this.swapHands = Boolean(swapped);
    for (const role of ["hihat", "snare"]) {
      const s = this.roleState[role];
      s.prevY = null;
      s.vy = 0;
      s.prevPitch = null;
      s.omegaPitch = 0;
      s.armed = true;
      s.phase = "UP";
      s.peakDownVy = 0;
      s.peakStrikeScore = 0;
      s.pt = null;
      s.landmarks = null;
      s.trail = [];
    }
    this.flashPad("hihat", 0.7);
    this.flashPad("snare", 0.7);
  }

  applyCalibration({ sensitivity, strikePlaneY, predictionLookaheadMs, enabled = true } = {}) {
    if (typeof sensitivity === "number" && !Number.isNaN(sensitivity)) {
      this.sensitivity = Math.max(0.45, Math.min(1.5, sensitivity));
    }
    this.strikePlaneY = typeof strikePlaneY === "number" ? Math.max(0.25, Math.min(0.84, strikePlaneY)) : null;
    this.predictionLookaheadMs = Math.max(0, Math.min(55, Number(predictionLookaheadMs) || 0));
    this.predictionEnabled = Boolean(enabled && this.predictionLookaheadMs > 0);
  }

  resetCalibration() {
    this.predictionEnabled = false;
    this.predictionLookaheadMs = 0;
    this.strikePlaneY = null;
    this.minTravel = 0.025;
  }

  tuneDetector({ sensitivity, min_travel, cooldown_ms } = {}) {
    if (typeof sensitivity === "number" && !Number.isNaN(sensitivity)) {
      this.sensitivity = Math.max(0.45, Math.min(1.5, Math.round(sensitivity * 20) / 20));
    }
    if (typeof min_travel === "number" && !Number.isNaN(min_travel)) {
      this.minTravel = Math.max(0.014, Math.min(0.07, Number(min_travel.toFixed(3))));
    }
    if (typeof cooldown_ms === "number" && !Number.isNaN(cooldown_ms)) {
      const clamped = Math.max(95, Math.min(260, Math.round(cooldown_ms)));
      this.hihatCooldownMs = clamped;
      this.snareCooldownMs = Math.min(280, clamped + 20);
    }
    this.nearMisses = 0;
    this.rapidPairs = 0;
  }

  getMotionTelemetry() {
    const count = this.motionLog.length;
    const avgPeakVy = count
      ? Number((this.motionLog.reduce((s, x) => s + x.peakVy, 0) / count).toFixed(2))
      : 0;
    const avgTravel = count
      ? Number((this.motionLog.reduce((s, x) => s + x.travel, 0) / count).toFixed(3))
      : 0;
    return {
      samples: count,
      avgPeakVy,
      avgTravel,
      nearMisses: this.nearMisses,
      rapidPairs: this.rapidPairs,
      sensitivity: this.sensitivity,
      minTravel: this.minTravel,
      cooldownMs: this.hihatCooldownMs,
    };
  }

  async startCamera(onStatus) {
    await this.init(onStatus);
    if (onStatus) onStatus("Starting webcam...");

    const stream = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 1280 }, height: { ideal: 720 }, frameRate: { ideal: 60 } },
      audio: false,
    });
    this.video.srcObject = stream;
    await this.video.play();

    this.canvas.width = this.video.videoWidth || 1280;
    this.canvas.height = this.video.videoHeight || 720;

    this.running = true;
    this.lastFrameTs = performance.now();
    this.lastDetectTs = this.lastFrameTs;
    if (onStatus) onStatus("Camera live — Right Hand = Hi-Hat, Left Hand = Snare!");
    this._loop();
  }

  stopCamera() {
    this.running = false;
    if (this.video.srcObject) {
      this.video.srcObject.getTracks().forEach((t) => t.stop());
      this.video.srcObject = null;
    }
  }

  flashPad(padId, intensity = 1.0) {
    if (this.padFlash[padId] !== undefined) {
      this.padFlash[padId] = Math.max(this.padFlash[padId], intensity);
    }
  }

  showJudgement(drum, driftMs) {
    if (driftMs === null || driftMs === undefined) return;
    const abs = Math.abs(driftMs);
    let text;
    let color;
    if (abs <= 24) {
      text = "PERFECT!";
      color = "#34d399";
    } else if (abs <= 50) {
      text = `GOOD ${driftMs > 0 ? "+" : ""}${driftMs}ms`;
      color = "#38bdf8";
    } else if (driftMs < 0) {
      text = `EARLY ${driftMs}ms`;
      color = "#fbbf24";
    } else {
      text = `LATE +${driftMs}ms`;
      color = "#f472b6";
    }
    this.judgements.push({ drum, text, color, age: 0 });
    if (this.judgements.length > 8) this.judgements.shift();
  }

  captureFrameBase64() {
    if (!this.running || this.video.readyState < 2) return null;
    this.snapCtx.save();
    this.snapCtx.scale(-1, 1);
    this.snapCtx.drawImage(this.video, -320, 0, 320, 180);
    this.snapCtx.restore();
    const dataUrl = this.snapCanvas.toDataURL("image/jpeg", 0.65);
    return dataUrl.split(",")[1];
  }

  _smoothLandmarks(raw, kind) {
    if (!raw) {
      if (kind === "2d") this.smoothPose2D = null;
      else this.smoothWorldPose = null;
      return null;
    }
    const prev = kind === "2d" ? this.smoothPose2D : this.smoothWorldPose;
    if (!prev || prev.length !== raw.length) {
      const copy = raw.map((p) => ({ x: p.x, y: p.y, z: p.z ?? 0, visibility: p.visibility ?? 1 }));
      if (kind === "2d") this.smoothPose2D = copy;
      else this.smoothWorldPose = copy;
      return copy;
    }
    for (let i = 0; i < raw.length; i++) {
      const p = raw[i];
      const s = prev[i];
      const isHand = i === 15 || i === 16 || i === 19 || i === 20;
      const alpha = kind === "3d" ? (isHand ? 0.35 : 0.20) : (isHand ? 0.45 : 0.25);
      s.x = s.x + alpha * (p.x - s.x);
      s.y = s.y + alpha * (p.y - s.y);
      s.z = s.z + alpha * ((p.z ?? 0) - s.z);
      s.visibility = p.visibility ?? 1;
    }
    return prev;
  }

  _loop() {
    if (!this.running) return;
    requestAnimationFrame(() => this._loop());

    if (this.video.readyState < 2) return;
    const now = performance.now();
    const dt = Math.max(0.008, (now - this.lastFrameTs) / 1000);
    this.fps = Math.round(0.85 * this.fps + 0.15 * (1 / dt));
    this.lastFrameTs = now;

    const w = this.canvas.width;
    const h = this.canvas.height;

    // 1. Run MediaPipe HandLandmarker for crisp drum hits (+ PoseLandmarker ONLY if Bird's-Eye or Leg Cam is active)
    if (this.video.currentTime !== this.lastVideoTime) {
      this.lastVideoTime = this.video.currentTime;
      const detectDt = Math.max(0.012, Math.min(0.1, (now - this.lastDetectTs) / 1000));
      this.lastDetectTs = now;

      if (this.handLandmarker) {
        const handResults = this.handLandmarker.detectForVideo(this.video, now);
        this._processHands(handResults, now, detectDt);
      }

      if ((this.viewMode === "birdseye" || this.legKickEnabled) && this.poseLandmarker) {
        const poseResults = this.poseLandmarker.detectForVideo(this.video, now);
        this.latestPose2D = this._smoothLandmarks(poseResults?.landmarks?.[0] || null, "2d");
        this.latestWorldPose = this._smoothLandmarks(poseResults?.worldLandmarks?.[0] || null, "3d");
        if (this.legKickEnabled) {
          this._processLegKick(this.latestPose2D, now, detectDt);
        }
      }
    }

    // 2. Render either Simulated Bird's-Eye View OR Webcam View
    if (this.viewMode === "birdseye") {
      this._drawBirdsEyeView(w, h, dt);
      if (this.noteHighwayEnabled && this.getUpcomingNotes) {
        this._drawNoteHighway(w, h, dt);
      }
      this._drawBottomDrumStrip(w, h, dt);
      this._drawJudgements(w, h, dt);
    } else {
      this.ctx.save();
      this.ctx.scale(-1, 1);
      this.ctx.drawImage(this.video, -w, 0, w, h);
      this.ctx.restore();

      this.ctx.fillStyle = "rgba(7, 11, 20, 0.25)";
      this.ctx.fillRect(0, 0, w, h);

      if (this.noteHighwayEnabled && this.getUpcomingNotes) {
        this._drawNoteHighway(w, h, dt);
      }
      this._drawSpatialDivider(w, h);
      this._drawRipples(w, h, dt);
      if (this.calibrating || this.showSkeleton) {
        this._drawHandSkeletons(w, h);
      }
      this._drawHands(w, h);
      if (this.legKickEnabled) {
        this._drawLegTracker(w, h);
      }
      this._drawBottomDrumStrip(w, h, dt);
      this._drawJudgements(w, h, dt);
    }
  }

  _processHands(results, now, dt) {
    const landmarksList = results?.landmarks || [];
    const handednessList = results?.handedness || [];

    const detections = [];
    for (let i = 0; i < landmarksList.length; i++) {
      const lm = landmarksList[i];
      const mpLabel = handednessList[i]?.[0]?.categoryName || (i === 0 ? "Left" : "Right");

      let isRightHand = mpLabel === "Left";
      if (this.swapHands) isRightHand = !isRightHand;

      const mirroredLm = lm.map((p) => ({ x: 1 - p.x, y: p.y }));
      // Rigid metacarpal knuckle bar (5, 9, 17): 100% immune to finger wiggles!
      const wristX = mirroredLm[0].x;
      const wristY = mirroredLm[0].y;
      const knuckleX = (mirroredLm[5].x + mirroredLm[9].x + mirroredLm[17].x) / 3;
      const knuckleY = (mirroredLm[5].y + mirroredLm[9].y + mirroredLm[17].y) / 3;
      const pitch = Math.atan2(knuckleY - wristY, Math.hypot(knuckleX - wristX, 0.08));

      detections.push({
        tipX: knuckleX,
        tipY: knuckleY,
        pitch,
        landmarks: mirroredLm,
        preferredRole: isRightHand ? "hihat" : "snare",
      });
    }

    // Spatial continuity so crossed hands never flicker roles
    const assigned = {};
    if (detections.length === 2 && this.roleState.hihat.pt && this.roleState.snare.pt) {
      const d0 = detections[0];
      const d1 = detections[1];
      const pH = this.roleState.hihat.pt;
      const pS = this.roleState.snare.pt;
      const costA = Math.hypot(d0.tipX - pH.x, d0.tipY - pH.y) + Math.hypot(d1.tipX - pS.x, d1.tipY - pS.y);
      const costB = Math.hypot(d1.tipX - pH.x, d1.tipY - pH.y) + Math.hypot(d0.tipX - pS.x, d0.tipY - pS.y);
      if (costA <= costB) {
        assigned.hihat = d0;
        assigned.snare = d1;
      } else {
        assigned.hihat = d1;
        assigned.snare = d0;
      }
    } else {
      for (const det of detections) {
        let role = det.preferredRole;
        if (assigned[role]) role = role === "hihat" ? "snare" : "hihat";
        assigned[role] = det;
      }
    }

    for (const role of ["hihat", "snare"]) {
      const state = this.roleState[role];
      const det = assigned[role];
      if (!det) {
        state.prevY = null;
        state.vy = 0;
        state.prevPitch = null;
        state.omegaPitch = 0;
        state.phase = "UP";
        state.peakDownVy = 0;
        state.peakStrikeScore = 0;
        state.pt = null;
        state.landmarks = null;
        state.trail = [];
        continue;
      }

      const { tipX, tipY, pitch, landmarks } = det;
      state.pt = { x: tipX, y: tipY };
      state.landmarks = landmarks;
      state.pitchDeg = Math.round((pitch * 180) / Math.PI);
      state.trail.push({ x: tipX, y: tipY });
      if (state.trail.length > 7) state.trail.shift();

      if (state.prevY !== null) {
        const rawVy = (tipY - state.prevY) / dt; // positive = downward
        const vy = 0.65 * rawVy + 0.35 * state.vy;
        const rawOmega = state.prevPitch !== null ? (pitch - state.prevPitch) / dt : 0;
        const omegaPitch = 0.55 * rawOmega + 0.45 * state.omegaPitch;
        const instantScore = rawVy > 0.15 ? rawVy + Math.max(0, omegaPitch) * 0.15 : 0;

        state.vy = vy;
        state.omegaPitch = omegaPitch;

        const minCooldown = role === "hihat" ? this.hihatCooldownMs : this.snareCooldownMs;
        const msSinceHit = now - state.lastHitTs;
        const cooldownOk = msSinceHit > minCooldown;

        // Re-arm after a hit ONLY when hand genuinely lifts back up (or rests still 450ms)
        if (!state.armed) {
          if (tipY > state.bottomY) state.bottomY = tipY;
          const lifted = state.bottomY - tipY;
          if ((rawVy < -0.15 && lifted >= 0.018) || lifted >= 0.032 || (msSinceHit > 450 && Math.abs(rawVy) < 0.1)) {
            state.armed = true;
            state.phase = "UP";
          }
        }

        // Lowest-point downstroke detection on rigid knuckle bar
        if (state.armed) {
          if (state.phase === "UP") {
            if (rawVy > 0.18) {
              state.phase = "DOWN";
              state.strokeStartY = state.prevY;
              state.lowestY = tipY;
              state.peakDownVy = rawVy;
              state.peakStrikeScore = instantScore;
            }
          } else if (state.phase === "DOWN") {
            if (tipY > state.lowestY) state.lowestY = tipY;
            if (rawVy > state.peakDownVy) state.peakDownVy = rawVy;
            if (instantScore > state.peakStrikeScore) state.peakStrikeScore = instantScore;

            const travel = state.lowestY - state.strokeStartY;
            const threshold = this.sensitivity * 0.65;
            const strongEnough =
              travel >= this.minTravel &&
              state.peakStrikeScore >= threshold &&
              state.peakDownVy >= threshold * 0.65;

            const reachedBottom =
              rawVy <= 0.12 || (strongEnough && rawVy < state.peakDownVy * 0.45);

            if (reachedBottom) {
              if (cooldownOk && strongEnough) {
                // Classify drum via convex Voronoi nearest-centroid partition (Hi-Hat, Snare, Tom, Crash)
                const drum = this._classifyDrumZone(tipX, state.lowestY);
                if (msSinceHit < 225) this.rapidPairs += 1;
                this.motionLog.push({
                  role: drum,
                  peakVy: state.peakDownVy,
                  travel,
                  dtPrevMs: Math.round(msSinceHit),
                });
                if (this.motionLog.length > 24) this.motionLog.shift();

                const norm = Math.max(
                  0,
                  Math.min(1, (state.peakStrikeScore - threshold * 0.8) / (threshold * 2.5))
                );
                const velocity = Math.min(1.0, Math.max(0.32, 0.32 + Math.pow(norm, 0.85) * 0.68));
                state.lastHitTs = now;
                state.armed = false;
                state.bottomY = state.lowestY;
                state.phase = "LIFT";
                this.flashPad(drum, Math.min(1.0, 0.45 + velocity * 0.55));
                this.ripples.push({
                  x: tipX,
                  y: state.lowestY,
                  color: DRUM_COLORS[drum],
                  label: drum.toUpperCase(),
                  velocity,
                  age: 0,
                });
                if (this.onDrumHit) {
                  this.onDrumHit(drum, velocity, {
                    source: "vision",
                    rawVy: state.peakDownVy,
                    travel,
                    omegaPitch,
                    strikeScore: state.peakStrikeScore,
                    tipY: state.lowestY,
                    predicted: false,
                    predictedLeadMs: 0,
                  });
                }
              } else {
                if (cooldownOk && travel >= 0.012 && state.peakStrikeScore >= threshold * 0.6) {
                  this.nearMisses += 1;
                }
                state.phase = "UP";
              }
              state.peakDownVy = 0;
              state.peakStrikeScore = 0;
            }
          }
        }
      }
      state.prevY = tipY;
      state.prevPitch = pitch;
    }
  }

  _processLegKick(pose, now, dt) {
    if (!pose) {
      this.legState.pt = null;
      this.legState.prevY = null;
      this.legState.source = null;
      return;
    }
    const candidates = [
      { idx: 26, label: "R KNEE" },
      { idx: 28, label: "R ANKLE" },
      { idx: 25, label: "L KNEE" },
      { idx: 27, label: "L ANKLE" },
    ];
    let best = null;
    for (const c of candidates) {
      const lm = pose[c.idx];
      if (!lm) continue;
      if (lm.y > 0.15 && lm.y < 1.08 && (lm.visibility ?? 1) > 0.25) {
        if (!best || (lm.visibility ?? 0) > (best.lm.visibility ?? 0)) {
          best = { lm, label: c.label };
        }
      }
    }
    if (!best) {
      this.legState.pt = null;
      this.legState.prevY = null;
      this.legState.source = null;
      return;
    }

    const x = 1 - best.lm.x;
    const y = Math.min(0.96, best.lm.y);
    this.legState.pt = { x, y };
    this.legState.source = best.label;

    if (this.legState.prevY !== null) {
      const rawVy = (y - this.legState.prevY) / dt;
      this.legState.vy = 0.65 * rawVy + 0.35 * this.legState.vy;
      this.legState.debugVy = this.legState.vy;
      if (this.legState.vy < 0.05) this.legState.armed = true;
      if (this.legState.armed && now - this.legState.lastHitTs > 175 && this.legState.vy > 0.32) {
        const vel = Math.min(1.0, Math.max(0.55, this.legState.vy / 1.15));
        this.legState.armed = false;
        this.legState.lastHitTs = now;
        this.flashPad("kick", 1.0);
        this.ripples.push({ x, y, color: DRUM_COLORS.kick, label: "KICK", velocity: vel, age: 0 });
        if (this.onDrumHit) {
          this.onDrumHit("kick", vel, { source: "vision", rawVy: this.legState.vy, tipY: y });
        }
      }
    }
    this.legState.prevY = y;
  }

  // ==================== SIMULATED 3D BIRD'S-EYE BEHIND-DRUMMER VIEW ====================

  _drawBirdsEyeView(w, h, dt) {
    const ctx = this.ctx;
    const bg = ctx.createRadialGradient(w * 0.5, h * 0.45, 40, w * 0.5, h * 0.5, w * 0.7);
    bg.addColorStop(0, "#111b33");
    bg.addColorStop(1, "#050912");
    ctx.fillStyle = bg;
    ctx.fillRect(0, 0, w, h);

    // Subtle studio floor grid
    ctx.save();
    ctx.strokeStyle = "rgba(56, 189, 248, 0.09)";
    ctx.lineWidth = 1;
    const horizonY = h * 0.20;
    for (let i = -6; i <= 6; i++) {
      ctx.beginPath();
      ctx.moveTo(w * 0.5 + i * w * 0.06, horizonY);
      ctx.lineTo(w * 0.5 + i * w * 0.19, h);
      ctx.stroke();
    }
    for (let r = 0; r < 8; r++) {
      const t = r / 7;
      const y = horizonY + Math.pow(t, 1.45) * (h - horizonY);
      ctx.beginPath();
      ctx.moveTo(0, y);
      ctx.lineTo(w, y);
      ctx.stroke();
    }
    ctx.restore();

    const pads3D = [
      { id: "kick", label: "KICK", x: w * 0.50, y: h * 0.34, rx: w * 0.09, ry: h * 0.05, color: DRUM_COLORS.kick },
      { id: "snare", label: "SNARE", x: w * 0.50, y: h * 0.50, rx: w * 0.075, ry: h * 0.052, color: DRUM_COLORS.snare },
      { id: "hihat", label: "HI-HAT", x: w * 0.28, y: h * 0.46, rx: w * 0.068, ry: h * 0.048, color: DRUM_COLORS.hihat },
      { id: "tom", label: "TOM", x: w * 0.72, y: h * 0.48, rx: w * 0.072, ry: h * 0.05, color: DRUM_COLORS.tom },
      { id: "crash", label: "CRASH", x: w * 0.76, y: h * 0.34, rx: w * 0.065, ry: h * 0.042, color: DRUM_COLORS.crash },
    ];

    for (const p of pads3D) {
      const flash = this.padFlash[p.id] || 0;
      ctx.save();
      if (flash > 0.05) {
        ctx.beginPath();
        ctx.ellipse(p.x, p.y, p.rx * (1 + (1 - flash) * 0.5), p.ry * (1 + (1 - flash) * 0.5), 0, 0, Math.PI * 2);
        ctx.strokeStyle = p.color;
        ctx.globalAlpha = flash * 0.75;
        ctx.lineWidth = 3;
        ctx.stroke();
      }
      ctx.globalAlpha = 1;
      ctx.beginPath();
      ctx.ellipse(p.x, p.y, p.rx * (1 + flash * 0.08), p.ry * (1 + flash * 0.08), 0, 0, Math.PI * 2);
      ctx.fillStyle = flash > 0.05 ? `${p.color}55` : `${p.color}1c`;
      ctx.fill();
      ctx.lineWidth = 2.5 + flash * 3;
      ctx.strokeStyle = flash > 0.2 ? "#ffffff" : p.color;
      ctx.shadowColor = p.color;
      ctx.shadowBlur = 10 + flash * 24;
      ctx.stroke();

      ctx.shadowBlur = 0;
      ctx.fillStyle = "#e2e8f0";
      ctx.font = "800 13px Inter, system-ui, sans-serif";
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText(p.label, p.x, p.y);
      ctx.restore();
    }

    const p2d = this.latestPose2D;
    const wp = this.latestWorldPose;
    if (p2d && p2d.length >= 27) {
      const midHipX = ((1 - p2d[23].x) + (1 - p2d[24].x)) * 0.5;
      const midShY = (p2d[11].y + p2d[12].y) * 0.5;
      const bodyScale = Math.max(0.18, Math.abs(p2d[12].x - p2d[11].x));

      const proj = (idx, forwardBias = 0) => {
        const p = p2d[idx];
        if (!p) return null;
        const mx = 1 - p.x;
        const relX = (mx - midHipX) / bodyScale;
        const sx = w * 0.5 + relX * w * 0.16;
        const wz = wp && wp[idx] ? Math.max(-0.55, Math.min(0.25, wp[idx].z)) : 0;
        const relY = p.y - midShY;
        const sy = h * 0.74 - forwardBias * h + wz * h * 0.30 + relY * h * 0.14;
        return { x: sx, y: sy };
      };

      const drawBone = (a, b, color, width = 5) => {
        if (!a || !b) return;
        ctx.beginPath();
        ctx.moveTo(a.x, a.y);
        ctx.lineTo(b.x, b.y);
        ctx.strokeStyle = color;
        ctx.lineWidth = width;
        ctx.lineCap = "round";
        ctx.stroke();
      };

      const lSh = proj(11, 0.04);
      const rSh = proj(12, 0.04);
      const lEl = proj(13, 0.12);
      const rEl = proj(14, 0.12);
      const lWr = proj(15, 0.22);
      const rWr = proj(16, 0.22);
      const lHd = proj(19, 0.26) || lWr;
      const rHd = proj(20, 0.26) || rWr;
      const lHip = proj(23, -0.02);
      const rHip = proj(24, -0.02);
      const lKnee = proj(25, 0.14);
      const rKnee = proj(26, 0.14);

      const rColor = this.swapHands ? DRUM_COLORS.snare : DRUM_COLORS.hihat;
      const lColor = this.swapHands ? DRUM_COLORS.hihat : DRUM_COLORS.snare;

      ctx.save();
      drawBone(lHip, lKnee, "#475569", 7);
      drawBone(rHip, rKnee, "#475569", 7);
      drawBone(lHip, rHip, "#64748b", 6);
      drawBone(lSh, rSh, "#94a3b8", 9);
      drawBone(lHip, lSh, "#64748b", 5);
      drawBone(rHip, rSh, "#64748b", 5);

      ctx.shadowColor = lColor;
      ctx.shadowBlur = 12;
      drawBone(lSh, lEl, lColor, 6.5);
      drawBone(lEl, lWr, lColor, 5.5);

      ctx.shadowColor = rColor;
      ctx.shadowBlur = 12;
      drawBone(rSh, rEl, rColor, 6.5);
      drawBone(rEl, rWr, rColor, 5.5);

      const drawStick = (el, wr, hd, color) => {
        if (!el || !wr) return;
        const dx = (hd ? hd.x : wr.x) - el.x;
        const dy = (hd ? hd.y : wr.y) - el.y;
        const len = Math.hypot(dx, dy) || 1;
        const tipX = wr.x + (dx / len) * 58;
        const tipY = wr.y + (dy / len) * 58;
        ctx.beginPath();
        ctx.moveTo(wr.x, wr.y);
        ctx.lineTo(tipX, tipY);
        ctx.strokeStyle = "#f8fafc";
        ctx.lineWidth = 3.5;
        ctx.stroke();
        ctx.beginPath();
        ctx.arc(tipX, tipY, 5, 0, Math.PI * 2);
        ctx.fillStyle = color;
        ctx.fill();
      };
      drawStick(lEl, lWr, lHd, lColor);
      drawStick(rEl, rWr, rHd, rColor);

      ctx.shadowBlur = 0;
      if (lSh && rSh) {
        ctx.beginPath();
        ctx.arc((lSh.x + rSh.x) * 0.5, (lSh.y + rSh.y) * 0.5 + 6, 22, 0, Math.PI * 2);
        ctx.fillStyle = "#1e293b";
        ctx.fill();
        ctx.strokeStyle = "#cbd5e1";
        ctx.lineWidth = 2.5;
        ctx.stroke();
      }
      ctx.restore();
    }

    // Compact front-cam Picture-in-Picture
    const pipW = Math.min(180, w * 0.18);
    const pipH = pipW * (h / w);
    const pipX = 16;
    const pipY = 82;
    ctx.save();
    ctx.beginPath();
    ctx.roundRect(pipX, pipY, pipW, pipH, 10);
    ctx.clip();
    ctx.translate(pipX + pipW, pipY);
    ctx.scale(-1, 1);
    ctx.drawImage(this.video, 0, 0, pipW, pipH);
    ctx.restore();
    ctx.strokeStyle = "rgba(56, 189, 248, 0.7)";
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.roundRect(pipX, pipY, pipW, pipH, 10);
    ctx.stroke();
  }

  // ==================== WEBCAM OVERLAYS ====================

  _getLaneGeometry(w, h) {
    const ids = ["hihat", "snare", "tom", "kick"];
    const cardW = Math.min(156, w * 0.19);
    const cardH = 54;
    const gap = 12;
    const totalW = ids.length * cardW + (ids.length - 1) * gap;
    const startX = (w - totalW) / 2;
    const cardY = h - cardH - 18;
    const lanes = {};
    ids.forEach((id, idx) => {
      const x = startX + idx * (cardW + gap);
      lanes[id] = { x, cx: x + cardW / 2, w: cardW, cardY, cardH };
    });
    // Map crash notes onto the tom/rightmost hand lane with amber color
    lanes.crash = lanes.tom;
    return { lanes, cardW, cardH, gap, startX, cardY };
  }

  _drawNoteHighway(w, h, dt) {
    const notes = this.getUpcomingNotes();
    if (!notes || notes.length === 0) return;

    const ctx = this.ctx;
    const { lanes, cardY } = this._getLaneGeometry(w, h);
    const topY = 12;
    const hitY = cardY - 4;
    const spanY = Math.max(160, hitY - topY);
    const lookaheadSec = 2.0;
    const autoKickOn = this.isAutoKick ? this.isAutoKick() : true;

    ctx.save();
    for (const id of ["hihat", "snare", "tom", "kick"]) {
      const lane = lanes[id];
      const grad = ctx.createLinearGradient(0, topY, 0, hitY);
      grad.addColorStop(0, "rgba(7, 11, 20, 0.0)");
      grad.addColorStop(0.25, "rgba(7, 11, 20, 0.22)");
      grad.addColorStop(1, "rgba(7, 11, 20, 0.40)");
      ctx.fillStyle = grad;
      ctx.fillRect(lane.x + 8, topY, lane.w - 16, spanY);

      ctx.strokeStyle = `${DRUM_COLORS[id]}28`;
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.moveTo(lane.cx, topY + 12);
      ctx.lineTo(lane.cx, hitY);
      ctx.stroke();

      const flash = this.padFlash[id] || 0;
      ctx.strokeStyle = flash > 0.1 ? "#ffffff" : `${DRUM_COLORS[id]}88`;
      ctx.lineWidth = 2.5 + flash * 2;
      ctx.beginPath();
      ctx.moveTo(lane.x + 12, hitY);
      ctx.lineTo(lane.x + lane.w - 12, hitY);
      ctx.stroke();
    }

    for (const n of notes) {
      const lane = lanes[n.drum];
      if (!lane || n.timeUntil > lookaheadSec) continue;

      const progress = 1 - n.timeUntil / lookaheadSec;
      const y = topY + progress * spanY;
      if (y < topY - 12 || y > hitY + 26) continue;

      const isKickAuto = n.drum === "kick" && autoKickOn;
      const inHitWindow = Math.abs(n.timeUntil) < 0.085;
      const fadeIn = Math.min(1, progress * 4.5);
      const fadeOut = n.timeUntil < 0 ? Math.max(0, 1 + n.timeUntil / 0.14) : 1;
      const alpha = fadeIn * fadeOut * (isKickAuto ? 0.35 : 0.96);

      const noteW = lane.w * (isKickAuto ? 0.56 : 0.72);
      const noteH = inHitWindow ? 18 : 14;
      const nx = lane.cx - noteW / 2;
      const ny = y - noteH / 2;
      const color = DRUM_COLORS[n.drum];

      ctx.globalAlpha = alpha;
      ctx.fillStyle = inHitWindow ? "#ffffff" : color;
      ctx.shadowColor = color;
      ctx.shadowBlur = inHitWindow ? 22 : 12;

      ctx.beginPath();
      ctx.roundRect(nx, ny, noteW, noteH, 8);
      ctx.fill();

      if (!isKickAuto) {
        ctx.shadowBlur = 0;
        ctx.fillStyle = "rgba(255, 255, 255, 0.45)";
        ctx.beginPath();
        ctx.roundRect(nx + 6, ny + 3, noteW - 12, 3.5, 2);
        ctx.fill();
      }
    }
    ctx.restore();
  }

  _drawHandSkeletons(w, h) {
    const ctx = this.ctx;
    const roles = [
      { id: "hihat", color: DRUM_COLORS.hihat },
      { id: "snare", color: DRUM_COLORS.snare },
    ];

    for (const r of roles) {
      const state = this.roleState[r.id];
      const lm = state.landmarks;
      if (!lm || lm.length < 21) continue;

      ctx.save();
      ctx.strokeStyle = r.color;
      ctx.lineWidth = 2.4;
      ctx.globalAlpha = 0.85;
      ctx.shadowColor = r.color;
      ctx.shadowBlur = 8;
      ctx.beginPath();
      for (const [a, b] of HAND_CONNECTIONS) {
        ctx.moveTo(lm[a].x * w, lm[a].y * h);
        ctx.lineTo(lm[b].x * w, lm[b].y * h);
      }
      ctx.stroke();

      // Rigid palm triangle (0 -> 5 -> 9 -> 17 -> 0)
      ctx.strokeStyle = "#ffffff";
      ctx.lineWidth = 2.6;
      ctx.globalAlpha = 0.92;
      ctx.beginPath();
      ctx.moveTo(lm[0].x * w, lm[0].y * h);
      ctx.lineTo(lm[5].x * w, lm[5].y * h);
      ctx.lineTo(lm[9].x * w, lm[9].y * h);
      ctx.lineTo(lm[17].x * w, lm[17].y * h);
      ctx.closePath();
      ctx.stroke();

      ctx.shadowBlur = 0;
      for (let i = 0; i < lm.length; i++) {
        const isKey = i === 0 || i === 5 || i === 9 || i === 17;
        ctx.beginPath();
        ctx.arc(lm[i].x * w, lm[i].y * h, isKey ? 5.5 : 3.0, 0, Math.PI * 2);
        ctx.fillStyle = isKey ? "#ffffff" : r.color;
        ctx.fill();
      }
      ctx.restore();
    }
  }

  _classifyDrumZone(nx, ny) {
    // Convex Voronoi partition: every (x, y) maps to its nearest drum centroid (zero dead zones!)
    let bestId = "snare";
    let bestDist = Infinity;
    for (const c of DRUM_CENTROIDS) {
      const dx = nx - c.x;
      const dy = (ny - c.y) * 0.85;
      const d = dx * dx + dy * dy;
      if (d < bestDist) {
        bestDist = d;
        bestId = c.id;
      }
    }
    return bestId;
  }

  _drawSpatialDivider(w, h) {
    const ctx = this.ctx;
    ctx.save();
    // Draw subtle convex Voronoi zone centroids + soft glowing anchors (zero visual clutter!)
    for (const c of DRUM_CENTROIDS) {
      const cx = c.x * w;
      const cy = c.y * h;
      const flash = this.padFlash[c.id] || 0;
      const r = 24 + flash * 10;

      ctx.beginPath();
      ctx.arc(cx, cy, r, 0, Math.PI * 2);
      ctx.fillStyle = `${c.color}${flash > 0.05 ? "33" : "12"}`;
      ctx.fill();
      ctx.setLineDash([4, 5]);
      ctx.strokeStyle = `${c.color}${flash > 0.05 ? "cc" : "55"}`;
      ctx.lineWidth = 1.5 + flash * 2;
      ctx.stroke();

      ctx.setLineDash([]);
      ctx.fillStyle = `${c.color}cc`;
      ctx.font = "800 10px Inter, system-ui, sans-serif";
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText(c.label, cx, cy);
    }
    ctx.restore();
  }

  _drawHands(w, h) {
    const ctx = this.ctx;
    for (const id of ["hihat", "snare"]) {
      const state = this.roleState[id];
      if (!state.pt) continue;

      const zone = this._classifyDrumZone(state.pt.x, state.pt.y);
      const color = DRUM_COLORS[zone];
      const label = zone.toUpperCase();

      ctx.save();
      for (let j = 0; j < state.trail.length; j++) {
        const pt = state.trail[j];
        const alpha = (j + 1) / state.trail.length;
        ctx.beginPath();
        ctx.arc(pt.x * w, pt.y * h, 4 + alpha * 6, 0, Math.PI * 2);
        ctx.fillStyle = color;
        ctx.globalAlpha = alpha * 0.7;
        ctx.fill();
      }
      ctx.restore();

      const cx = state.pt.x * w;
      const cy = state.pt.y * h;
      const flash = this.padFlash[zone] || 0;

      ctx.save();
      ctx.beginPath();
      ctx.arc(cx, cy, 16 + flash * 10, 0, Math.PI * 2);
      ctx.strokeStyle = color;
      ctx.lineWidth = 3 + flash * 3;
      ctx.shadowColor = color;
      ctx.shadowBlur = 10 + flash * 16;
      ctx.stroke();

      ctx.shadowBlur = 0;
      ctx.fillStyle = "rgba(7, 11, 20, 0.80)";
      ctx.fillRect(cx - 34, cy - 40, 68, 20);
      ctx.fillStyle = color;
      ctx.font = "700 11px Inter, system-ui, sans-serif";
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText(label, cx, cy - 30);
      ctx.restore();
    }
  }

  _drawRipples(w, h, dt) {
    const ctx = this.ctx;
    for (let i = this.ripples.length - 1; i >= 0; i--) {
      const r = this.ripples[i];
      r.age += dt;
      if (r.age > 0.38) {
        this.ripples.splice(i, 1);
        continue;
      }
      const vel = Math.min(1.0, Math.max(0.28, r.velocity ?? 0.75));
      const dyn = (vel - 0.28) / 0.72;
      const progress = r.age / 0.38;
      const alpha = 1 - progress;
      const radius = (16 + dyn * 14) + progress * (48 + dyn * 52);

      ctx.save();
      ctx.beginPath();
      ctx.arc(r.x * w, r.y * h, radius, 0, Math.PI * 2);
      ctx.strokeStyle = r.color;
      ctx.globalAlpha = alpha * (0.58 + dyn * 0.42);
      ctx.lineWidth = (2.5 + dyn * 4) * (1 - progress * 0.55);
      ctx.shadowColor = r.color;
      ctx.shadowBlur = 10 + dyn * 22;
      ctx.stroke();

      ctx.shadowBlur = 0;
      ctx.fillStyle = "#ffffff";
      ctx.font = `800 ${Math.round(14 + dyn * 5)}px Inter, system-ui, sans-serif`;
      ctx.textAlign = "center";
      ctx.fillText(r.label, r.x * w, r.y * h - radius * 0.55);
      ctx.restore();
    }
  }

  _drawLegTracker(w, h) {
    const ctx = this.ctx;
    ctx.save();
    if (!this.legState.pt) {
      ctx.fillStyle = "rgba(7, 11, 20, 0.78)";
      ctx.beginPath();
      ctx.roundRect(14, h - 108, 260, 26, 8);
      ctx.fill();
      ctx.fillStyle = "#fbbf24";
      ctx.font = "700 11px Inter, system-ui, sans-serif";
      ctx.fillText("🦵 Leg Cam ON — tilt cam slightly down to see knee", 24, h - 91);
      ctx.restore();
      return;
    }

    const { x, y } = this.legState.pt;
    const flash = this.padFlash.kick || 0;
    ctx.beginPath();
    ctx.arc(x * w, y * h, 14 + flash * 8, 0, Math.PI * 2);
    ctx.strokeStyle = DRUM_COLORS.kick;
    ctx.lineWidth = 3 + flash * 2;
    ctx.shadowColor = DRUM_COLORS.kick;
    ctx.shadowBlur = 10 + flash * 16;
    ctx.stroke();
    ctx.shadowBlur = 0;
    ctx.fillStyle = DRUM_COLORS.kick;
    ctx.font = "700 12px Inter, system-ui, sans-serif";
    ctx.fillText(`🦵 ${this.legState.source || "LEG"} KICK`, x * w + 18, y * h + 4);
    ctx.restore();
  }

  _drawJudgements(w, h, dt) {
    if (!this.judgements.length) return;
    const ctx = this.ctx;
    const { lanes, cardY } = this._getLaneGeometry(w, h);

    for (let i = this.judgements.length - 1; i >= 0; i--) {
      const j = this.judgements[i];
      j.age += dt;
      if (j.age > 0.65) {
        this.judgements.splice(i, 1);
        continue;
      }
      const lane = lanes[j.drum];
      if (!lane) continue;
      const progress = j.age / 0.65;
      const alpha = 1 - progress;
      const y = cardY - 22 - progress * 34;

      ctx.save();
      ctx.globalAlpha = alpha;
      ctx.font = "800 14px Inter, system-ui, sans-serif";
      ctx.textAlign = "center";
      ctx.shadowColor = "rgba(0,0,0,0.9)";
      ctx.shadowBlur = 8;
      ctx.fillStyle = j.color;
      ctx.fillText(j.text, lane.cx, y);
      ctx.restore();
    }
  }

  _drawBottomDrumStrip(w, h, dt) {
    const ctx = this.ctx;
    const { cardW, cardH, gap, startX, cardY: y } = this._getLaneGeometry(w, h);
    const items = [
      { id: "hihat", label: "HI-HAT", sub: "Left Zone", color: DRUM_COLORS.hihat },
      { id: "snare", label: "SNARE", sub: "Center Zone", color: DRUM_COLORS.snare },
      { id: "tom", label: "TOM / CRASH", sub: "Right / High-R", color: DRUM_COLORS.tom },
      { id: "kick", label: "KICK", sub: "Auto / Space / Leg", color: DRUM_COLORS.kick },
    ];

    items.forEach((item, idx) => {
      const flash = this.padFlash[item.id] || 0;
      this.padFlash[item.id] = Math.max(0, flash - dt * 4.5);

      const x = startX + idx * (cardW + gap);
      ctx.save();
      ctx.fillStyle = flash > 0.05 ? `${item.color}44` : "rgba(7, 11, 20, 0.72)";
      ctx.strokeStyle = item.color;
      ctx.lineWidth = 1.8 + flash * 3;
      ctx.shadowColor = item.color;
      ctx.shadowBlur = flash * 22;

      ctx.beginPath();
      ctx.roundRect(x, y - flash * 5, cardW, cardH, 12);
      ctx.fill();
      ctx.stroke();

      ctx.shadowBlur = 0;
      ctx.fillStyle = "#ffffff";
      ctx.font = "800 15px Inter, system-ui, sans-serif";
      ctx.textAlign = "center";
      ctx.fillText(item.label, x + cardW / 2, y + 23 - flash * 5);

      ctx.fillStyle = "#94a3b8";
      ctx.font = "600 11px Inter, system-ui, sans-serif";
      ctx.fillText(item.sub, x + cardW / 2, y + 41 - flash * 5);
      ctx.restore();
    });
  }
}

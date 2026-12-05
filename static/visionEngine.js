// PocketAir Vision Engine: 60 FPS Natural Hand-Role Gesture Drumming
// Right Hand downward snap = HI-HAT | Left Hand downward snap = SNARE (no circle aiming!)
// + Optional MediaPipe Pose Landmarker for Right-Leg Kick Detection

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
  hihat: "#38bdf8", // Cyan — Right Hand
  snare: "#f472b6", // Pink — Left Hand
  kick: "#34d399",  // Green — Auto-Kick / Space / Leg Cam
  tom: "#a78bfa",
  crash: "#fbbf24",
};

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
    this.swapHands = false; // Toggle if webcam is pre-mirrored or drummer is left-handed
    this.sensitivity = 0.8; // downward snap velocity threshold (normalized units/sec)
    this.calibrating = false; // Disable prediction while measuring raw pipeline latency
    this.predictionEnabled = false;
    this.predictionLookaheadMs = 0; // Calibrated kinematic lookahead (ms)
    this.strikePlaneY = null; // Calibrated virtual drumhead height (0..1)
    this.lastVideoTime = -1;
    this.lastFrameTs = 0;
    this.lastDetectTs = 0;
    this.fps = 0;

    // Per-role hand state machine ("hihat" = right hand, "snare" = left hand)
    this.roleState = {
      hihat: {
        prevY: null,
        prevVy: 0,
        prevPitch: null,
        omegaPitch: 0,
        strikeScore: 0,
        armed: true,
        lastHitTs: 0,
        pt: null,
        vy: 0,
        trail: [],
      },
      snare: {
        prevY: null,
        prevVy: 0,
        prevPitch: null,
        omegaPitch: 0,
        strikeScore: 0,
        armed: true,
        lastHitTs: 0,
        pt: null,
        vy: 0,
        trail: [],
      },
    };

    // Right-leg kick state machine (tracks knee/ankle with short baseline so gentle foot/knee stomps trigger reliably)
    this.legState = {
      prevY: null,
      vy: 0,
      armed: true,
      lastHitTs: 0,
      pt: null,
      source: null,
      debugVy: 0,
    };

    // Visual hit flash intensities (0..1) + expanding shockwave ripples at strike position
    this.padFlash = { hihat: 0, snare: 0, kick: 0, tom: 0, crash: 0 };
    this.ripples = []; // { x, y, color, label, age }
    this.judgements = []; // { drum, text, color, age }

    // Rhythm-game falling note highway
    this.noteHighwayEnabled = true;
    this.getUpcomingNotes = null; // () => [{ drum, timeUntil, step }]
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
    if (onStatus) onStatus("Hand gesture tracking ready (Right = Hi-Hat, Left = Snare)");
  }

  async setLegKickEnabled(enabled, onStatus) {
    this.legKickEnabled = Boolean(enabled);
    if (this.legKickEnabled && !this.poseLandmarker) {
      if (onStatus) onStatus("Loading Pose model for Right-Leg Kick...");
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
      if (onStatus) onStatus("Right-Leg Kick Pose tracking active");
    }
  }

  setSwapHands(swapped) {
    this.swapHands = Boolean(swapped);
    // Reset velocity & pitch history so swapping roles mid-frame never causes a false spike
    for (const role of ["hihat", "snare"]) {
      this.roleState[role].prevY = null;
      this.roleState[role].prevVy = 0;
      this.roleState[role].prevPitch = null;
      this.roleState[role].omegaPitch = 0;
      this.roleState[role].strikeScore = 0;
      this.roleState[role].pt = null;
      this.roleState[role].vy = 0;
      this.roleState[role].trail = [];
    }
    this.flashPad("hihat", 0.7);
    this.flashPad("snare", 0.7);
  }

  applyCalibration({ sensitivity, strikePlaneY, predictionLookaheadMs, enabled = true } = {}) {
    if (typeof sensitivity === "number" && !Number.isNaN(sensitivity)) {
      this.sensitivity = Math.max(0.45, Math.min(1.6, sensitivity));
    }
    this.strikePlaneY = typeof strikePlaneY === "number" ? Math.max(0.25, Math.min(0.85, strikePlaneY)) : null;
    this.predictionLookaheadMs = Math.max(0, Math.min(55, Number(predictionLookaheadMs) || 0));
    this.predictionEnabled = Boolean(enabled && this.predictionLookaheadMs > 0 && this.strikePlaneY !== null);
  }

  resetCalibration() {
    this.predictionEnabled = false;
    this.predictionLookaheadMs = 0;
    this.strikePlaneY = null;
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
    if (onStatus) onStatus("Camera live — snap Right Hand for Hi-Hat, Left Hand for Snare!");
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

    // 1. Draw mirrored webcam feed
    this.ctx.save();
    this.ctx.scale(-1, 1);
    this.ctx.drawImage(this.video, -w, 0, w, h);
    this.ctx.restore();

    // Subtle dark vignette for studio contrast
    this.ctx.fillStyle = "rgba(7, 11, 20, 0.25)";
    this.ctx.fillRect(0, 0, w, h);

    // 2. Run MediaPipe inference on fresh video frames using TRUE detection delta time
    if (this.video.currentTime !== this.lastVideoTime) {
      this.lastVideoTime = this.video.currentTime;
      const detectDt = Math.max(0.012, Math.min(0.1, (now - this.lastDetectTs) / 1000));
      this.lastDetectTs = now;

      const handResults = this.handLandmarker.detectForVideo(this.video, now);
      this._processHands(handResults, now, detectDt);

      if (this.legKickEnabled && this.poseLandmarker) {
        const poseResults = this.poseLandmarker.detectForVideo(this.video, now);
        this._processLegKick(poseResults, now, detectDt);
      }
    }

    // 3. Draw rhythm-game note highway, calibrated drumhead plane, ripples, hands & bottom strip
    if (this.noteHighwayEnabled && this.getUpcomingNotes && !this.calibrating) {
      this._drawNoteHighway(w, h, dt);
    }
    if (this.predictionEnabled && this.strikePlaneY !== null && !this.calibrating) {
      this._drawStrikePlane(w, h);
    }
    this._drawRipples(w, h, dt);
    this._drawHands(w, h);
    if (this.legKickEnabled) {
      this._drawLegTracker(w, h);
    }
    this._drawBottomDrumStrip(w, h, dt);
    this._drawJudgements(w, h, dt);
  }

  _processHands(results, now, dt) {
    const landmarksList = results?.landmarks || [];
    const handednessList = results?.handedness || [];

    // Extract strike points + MediaPipe's preferred role for each detected hand
    const detections = [];
    for (let i = 0; i < landmarksList.length; i++) {
      const lm = landmarksList[i];
      const mpLabel = handednessList[i]?.[0]?.categoryName || (i === 0 ? "Left" : "Right");

      // MediaPipe labels assume selfie-mirrored input, so on raw webcam frames:
      // MediaPipe "Left" = user's real Right Hand (Hi-Hat)
      // MediaPipe "Right" = user's real Left Hand (Snare)
      let isRightHand = mpLabel === "Left";
      if (this.swapHands) isRightHand = !isRightHand;

      // Mirror X for display; strike point = midpoint of index tip (8) & middle tip (12)
      const tipX = 1 - (lm[8].x + lm[12].x) * 0.5;
      const tipY = (lm[8].y + lm[12].y) * 0.5;
      // Wrist-to-fingertip pitch angle (AeroBand-inspired gyroscope wrist snap proxy)
      const wristX = 1 - lm[0].x;
      const wristY = lm[0].y;
      const pitch = Math.atan2(tipY - wristY, Math.hypot(tipX - wristX, 0.08));

      detections.push({
        tipX,
        tipY,
        pitch,
        preferredRole: isRightHand ? "hihat" : "snare",
      });
    }

    // Assign detections to roles with spatial continuity so crossed-hand overlaps
    // never flicker handedness and cause phantom velocity spikes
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
        if (assigned[role]) {
          role = role === "hihat" ? "snare" : "hihat";
        }
        assigned[role] = det;
      }
    }

    for (const role of ["hihat", "snare"]) {
      const state = this.roleState[role];
      const det = assigned[role];
      if (!det) {
        state.prevY = null;
        state.prevVy = 0;
        state.prevPitch = null;
        state.omegaPitch = 0;
        state.strikeScore = 0;
        state.pt = null;
        state.vy = 0;
        state.trail = [];
        continue;
      }

      const { tipX, tipY, pitch } = det;
      state.pt = { x: tipX, y: tipY };
      state.trail.push({ x: tipX, y: tipY });
      if (state.trail.length > 7) state.trail.shift();

      if (state.prevY !== null) {
        const vy = (tipY - state.prevY) / dt; // positive = downward tip motion
        const ay = (vy - state.prevVy) / dt; // downward acceleration
        const omegaPitch = state.prevPitch !== null ? (pitch - state.prevPitch) / dt : 0; // positive = wrist pitch-down snap
        const strikeScore = vy + Math.max(0, omegaPitch) * 0.18;
        state.vy = vy;
        state.omegaPitch = omegaPitch;
        state.strikeScore = strikeScore;

        // Re-arm once both downward tip velocity and wrist pitch-down snap settle
        if (vy < 0.08 && omegaPitch < 0.4) {
          state.armed = true;
        }

        // Hi-hat gets a slightly faster cooldown (95ms) for crisp 8th/16th-note patterns
        const minCooldown = role === "hihat" ? 95 : 115;
        const cooldownOk = now - state.lastHitTs > minCooldown;

        let shouldTrigger = false;
        let predicted = false;
        let predictedLeadMs = 0;

        if (state.armed && cooldownOk) {
          // 1. Client-side kinematic impact prediction (fires early before crossing calibrated drumhead plane)
          if (
            this.predictionEnabled &&
            !this.calibrating &&
            this.predictionLookaheadMs > 0 &&
            this.strikePlaneY !== null &&
            tipY < this.strikePlaneY &&
            vy > 0.15 &&
            strikeScore > this.sensitivity * 0.68
          ) {
            const lookSec = this.predictionLookaheadMs / 1000.0;
            const clampedAy = Math.max(0, Math.min(ay, 18));
            const predY = tipY + vy * lookSec + 0.5 * clampedAy * lookSec * lookSec;
            if (predY >= this.strikePlaneY) {
              shouldTrigger = true;
              predicted = true;
              predictedLeadMs = Math.min(
                this.predictionLookaheadMs,
                Math.max(5, Math.round(((this.strikePlaneY - tipY) / Math.max(vy, 0.2)) * 1000))
              );
            }
          }

          // 2. Direct strike-energy snap fallback (downward velocity + wrist pitch-down snap)
          if (!shouldTrigger && vy > 0.12 && strikeScore > this.sensitivity) {
            shouldTrigger = true;
          }
        }

        if (shouldTrigger) {
          // Smooth expressive velocity curve:
          // light wrist flick -> ghost note (~0.28-0.45), normal hit -> ~0.65-0.8, fast snap -> accent (0.9-1.0)
          const norm = Math.max(
            0,
            Math.min(1, (strikeScore - this.sensitivity * 0.65) / (this.sensitivity * 2.6))
          );
          const velocity = Math.min(1.0, Math.max(0.28, 0.28 + Math.pow(norm, 0.85) * 0.72));
          state.armed = false;
          state.lastHitTs = now;
          this.flashPad(role, Math.min(1.0, 0.45 + velocity * 0.55));
          this.ripples.push({
            x: tipX,
            y: tipY,
            color: DRUM_COLORS[role],
            label: role === "hihat" ? "HI-HAT" : "SNARE",
            velocity,
            age: 0,
          });
          if (this.onDrumHit) {
            this.onDrumHit(role, velocity, {
              source: "vision",
              rawVy: vy,
              omegaPitch,
              strikeScore,
              tipY,
              predicted,
              predictedLeadMs,
            });
          }
        }
        state.prevVy = vy;
      }
      state.prevY = tipY;
      state.prevPitch = pitch;
    }
  }

  _processLegKick(results, now, dt) {
    const pose = results?.landmarks?.[0];
    if (!pose) {
      this.legState.pt = null;
      this.legState.prevY = null;
      this.legState.source = null;
      return;
    }
    // Landmark 26 = right knee, 28 = right ankle, 25 = left knee, 27 = left ankle
    // Prefer right knee (most reliably in frame when sitting at a desk), fall back to right ankle or left knee
    const rightKnee = pose[26];
    const rightAnkle = pose[28];
    const leftKnee = pose[25];

    let target = null;
    let source = null;
    if (rightAnkle && (rightAnkle.visibility ?? 0) > 0.45 && rightAnkle.y < 0.98) {
      target = rightAnkle;
      source = "R.ANKLE";
    } else if (rightKnee && (rightKnee.visibility ?? 0) > 0.25 && rightKnee.y < 0.99) {
      target = rightKnee;
      source = "R.KNEE";
    } else if (leftKnee && (leftKnee.visibility ?? 0) > 0.35 && leftKnee.y < 0.99) {
      target = leftKnee;
      source = "L.KNEE";
    }

    if (!target) {
      this.legState.pt = null;
      this.legState.prevY = null;
      this.legState.source = null;
      return;
    }

    const x = 1 - target.x;
    const y = target.y;
    this.legState.pt = { x, y };
    this.legState.source = source;

    if (this.legState.prevY !== null) {
      const rawVy = (y - this.legState.prevY) / dt;
      // Light smoothing to ignore pose landmark jitter while keeping stomps snappy
      const vy = this.legState.vy * 0.35 + rawVy * 0.65;
      this.legState.vy = vy;
      this.legState.debugVy = vy;

      // Re-arm once leg lifts or stops moving down
      if (vy < 0.06) {
        this.legState.armed = true;
      }

      // Lower threshold (0.34) works great for seated heel-down / knee-bounce stomps
      const legThreshold = Math.max(0.28, this.sensitivity * 0.42);
      if (this.legState.armed && now - this.legState.lastHitTs > 175 && vy > legThreshold) {
        const vel = Math.min(1.0, Math.max(0.55, (vy - legThreshold * 0.3) / 1.1));
        this.legState.armed = false;
        this.legState.lastHitTs = now;
        this.flashPad("kick", 1.0);
        this.ripples.push({
          x,
          y,
          color: DRUM_COLORS.kick,
          label: "KICK",
          velocity: vel,
          age: 0,
        });
        if (this.onDrumHit) {
          this.onDrumHit("kick", vel);
        }
      }
    }
    this.legState.prevY = y;
  }

  _getLaneGeometry(w, h) {
    const cardW = Math.min(185, w * 0.22);
    const cardH = 54;
    const gap = 16;
    const totalW = 3 * cardW + 2 * gap;
    const startX = (w - totalW) / 2;
    const cardY = h - cardH - 18;
    const ids = ["hihat", "snare", "kick"];
    const lanes = {};
    ids.forEach((id, idx) => {
      const x = startX + idx * (cardW + gap);
      lanes[id] = { x, cx: x + cardW / 2, w: cardW, cardY, cardH };
    });
    return { lanes, cardW, cardH, gap, startX, cardY };
  }

  _drawNoteHighway(w, h, dt) {
    const notes = this.getUpcomingNotes();
    if (!notes || notes.length === 0) return;

    const ctx = this.ctx;
    const { lanes, cardY } = this._getLaneGeometry(w, h);
    const topY = 82;
    const hitY = cardY - 4;
    const spanY = Math.max(120, hitY - topY);
    const lookaheadSec = 1.6;
    const autoKickOn = this.isAutoKick ? this.isAutoKick() : true;

    // 1. Subtle translucent lane tracks + hit line
    ctx.save();
    for (const id of ["hihat", "snare", "kick"]) {
      const lane = lanes[id];
      const grad = ctx.createLinearGradient(0, topY, 0, hitY);
      grad.addColorStop(0, "rgba(7, 11, 20, 0.0)");
      grad.addColorStop(0.25, "rgba(7, 11, 20, 0.24)");
      grad.addColorStop(1, "rgba(7, 11, 20, 0.42)");
      ctx.fillStyle = grad;
      ctx.fillRect(lane.x + 8, topY, lane.w - 16, spanY);

      // Center guide rail
      ctx.strokeStyle = `${DRUM_COLORS[id]}28`;
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.moveTo(lane.cx, topY + 12);
      ctx.lineTo(lane.cx, hitY);
      ctx.stroke();

      // Hit zone target line
      const flash = this.padFlash[id] || 0;
      ctx.strokeStyle = flash > 0.1 ? "#ffffff" : `${DRUM_COLORS[id]}88`;
      ctx.lineWidth = 2.5 + flash * 2;
      ctx.beginPath();
      ctx.moveTo(lane.x + 12, hitY);
      ctx.lineTo(lane.x + lane.w - 12, hitY);
      ctx.stroke();
    }

    // 2. Falling notes locked to Web Audio clock
    for (const n of notes) {
      const lane = lanes[n.drum];
      if (!lane) continue;
      if (n.timeUntil > lookaheadSec) continue;

      const progress = 1 - n.timeUntil / lookaheadSec; // 0 at topY, 1 at hitY
      const y = topY + progress * spanY;
      if (y < topY - 12 || y > hitY + 26) continue;

      const isKickAuto = n.drum === "kick" && autoKickOn;
      const inHitWindow = Math.abs(n.timeUntil) < 0.085;
      const fadeIn = Math.min(1, progress * 4.5);
      const fadeOut = n.timeUntil < 0 ? Math.max(0, 1 + n.timeUntil / 0.14) : 1;
      const alpha = fadeIn * fadeOut * (isKickAuto ? 0.38 : 0.96);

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

      // Crisp inner highlight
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

  _drawStrikePlane(w, h) {
    const ctx = this.ctx;
    const py = this.strikePlaneY * h;
    ctx.save();
    ctx.setLineDash([8, 8]);
    ctx.strokeStyle = "rgba(56, 189, 248, 0.38)";
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.moveTo(24, py);
    ctx.lineTo(w - 24, py);
    ctx.stroke();

    ctx.setLineDash([]);
    ctx.fillStyle = "rgba(56, 189, 248, 0.72)";
    ctx.font = "700 10px Inter, system-ui, sans-serif";
    ctx.textAlign = "right";
    ctx.fillText(`⚡ PREDICTED DRUMHEAD · ${this.predictionLookaheadMs}ms LEAD`, w - 28, py - 6);
    ctx.restore();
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
      const vel = Math.max(0.25, Math.min(1.0, r.velocity ?? 0.8));
      const dynScale = 0.6 + vel * 0.65;
      const progress = r.age / 0.38;
      const alpha = 1 - progress;
      const radius = (16 + progress * 70) * dynScale;

      ctx.save();
      ctx.beginPath();
      ctx.arc(r.x * w, r.y * h, radius, 0, Math.PI * 2);
      ctx.strokeStyle = vel >= 0.88 ? "#ffffff" : r.color;
      ctx.globalAlpha = alpha * (0.48 + vel * 0.5);
      ctx.lineWidth = (2.4 + vel * 3.0) * (1 - progress * 0.6);
      ctx.shadowColor = r.color;
      ctx.shadowBlur = 8 + vel * 18;
      ctx.stroke();

      ctx.shadowBlur = 0;
      ctx.fillStyle = "#ffffff";
      ctx.globalAlpha = alpha * (0.55 + vel * 0.45);
      const fontSize = Math.round(13 + vel * 5);
      ctx.font = `800 ${fontSize}px Inter, system-ui, sans-serif`;
      ctx.textAlign = "center";
      ctx.fillText(r.label, r.x * w, r.y * h - radius * 0.55);
      ctx.restore();
    }
  }

  _drawHands(w, h) {
    const ctx = this.ctx;
    const roles = [
      {
        id: "hihat",
        label: this.swapHands ? "L · HI-HAT" : "R · HI-HAT",
        color: DRUM_COLORS.hihat,
      },
      {
        id: "snare",
        label: this.swapHands ? "R · SNARE" : "L · SNARE",
        color: DRUM_COLORS.snare,
      },
    ];

    for (const r of roles) {
      const state = this.roleState[r.id];
      if (!state.pt) continue;

      // Motion trail
      ctx.save();
      for (let j = 0; j < state.trail.length; j++) {
        const pt = state.trail[j];
        const alpha = (j + 1) / state.trail.length;
        ctx.beginPath();
        ctx.arc(pt.x * w, pt.y * h, 4 + alpha * 7, 0, Math.PI * 2);
        ctx.fillStyle = r.color;
        ctx.globalAlpha = alpha * 0.75;
        ctx.fill();
      }
      ctx.restore();

      // Active hand ring + floating role pill
      const cx = state.pt.x * w;
      const cy = state.pt.y * h;
      const flash = this.padFlash[r.id] || 0;

      ctx.save();
      ctx.beginPath();
      ctx.arc(cx, cy, 18 + flash * 10, 0, Math.PI * 2);
      ctx.strokeStyle = r.color;
      ctx.lineWidth = 3 + flash * 3;
      ctx.shadowColor = r.color;
      ctx.shadowBlur = 12 + flash * 18;
      ctx.stroke();

      ctx.shadowBlur = 0;
      ctx.fillStyle = "rgba(7, 11, 20, 0.78)";
      ctx.fillRect(cx - 42, cy - 42, 84, 20);
      ctx.fillStyle = r.color;
      ctx.font = "700 11px Inter, system-ui, sans-serif";
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText(r.label, cx, cy - 32);
      ctx.restore();
    }
  }

  _drawLegTracker(w, h) {
    const ctx = this.ctx;
    if (!this.legState.pt) {
      // Helpful on-screen framing hint if leg/knee isn't visible yet
      ctx.save();
      ctx.fillStyle = "rgba(7, 11, 20, 0.78)";
      ctx.strokeStyle = "#fbbf24";
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.roundRect(w / 2 - 175, h - 108, 350, 28, 8);
      ctx.fill();
      ctx.stroke();
      ctx.fillStyle = "#fbbf24";
      ctx.font = "700 12px Inter, system-ui, sans-serif";
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText("🦵 Tilt camera slightly down so your right knee/leg is visible", w / 2, h - 94);
      ctx.restore();
      return;
    }

    const { x, y } = this.legState.pt;
    const flash = this.padFlash.kick || 0;
    ctx.save();
    ctx.beginPath();
    ctx.arc(x * w, y * h, 16 + flash * 8, 0, Math.PI * 2);
    ctx.strokeStyle = DRUM_COLORS.kick;
    ctx.lineWidth = 3 + flash * 3;
    ctx.shadowColor = DRUM_COLORS.kick;
    ctx.shadowBlur = 10 + flash * 16;
    ctx.stroke();
    ctx.shadowBlur = 0;
    ctx.fillStyle = "rgba(7, 11, 20, 0.8)";
    ctx.fillRect(x * w + 18, y * h - 11, 108, 22);
    ctx.fillStyle = DRUM_COLORS.kick;
    ctx.font = "700 12px Inter, system-ui, sans-serif";
    ctx.textAlign = "left";
    ctx.textBaseline = "middle";
    ctx.fillText(`🦵 ${this.legState.source || "LEG"} KICK`, x * w + 24, y * h);
    ctx.restore();
  }

  _drawBottomDrumStrip(w, h, dt) {
    const ctx = this.ctx;
    const items = [
      {
        id: "hihat",
        label: "HI-HAT",
        sub: this.swapHands ? "Left Hand" : "Right Hand",
        color: DRUM_COLORS.hihat,
      },
      {
        id: "snare",
        label: "SNARE",
        sub: this.swapHands ? "Right Hand" : "Left Hand",
        color: DRUM_COLORS.snare,
      },
      { id: "kick", label: "KICK", sub: "Auto / Space / Leg", color: DRUM_COLORS.kick },
    ];

    const cardW = Math.min(185, w * 0.22);
    const cardH = 54;
    const gap = 16;
    const totalW = items.length * cardW + (items.length - 1) * gap;
    const startX = (w - totalW) / 2;
    const y = h - cardH - 18;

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

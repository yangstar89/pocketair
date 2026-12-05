// PocketAir Gemini Live Audio WebSocket Client
// Streams 16kHz PCM mic audio + timing telemetry + optional video snapshots to FastAPI proxy,
// plays back 24kHz PCM voice audio from Gemini Live, and dispatches live tool calls.

function downsampleFloat32ToInt16(buffer, inputRate, outputRate = 16000) {
  if (inputRate === outputRate) {
    const out = new Int16Array(buffer.length);
    for (let i = 0; i < buffer.length; i++) {
      const s = Math.max(-1, Math.min(1, buffer[i]));
      out[i] = s < 0 ? s * 0x8000 : s * 0x7fff;
    }
    return out;
  }
  const ratio = inputRate / outputRate;
  const newLength = Math.round(buffer.length / ratio);
  const result = new Int16Array(newLength);
  let offsetResult = 0;
  let offsetBuffer = 0;
  while (offsetResult < result.length) {
    const nextOffsetBuffer = Math.round((offsetResult + 1) * ratio);
    let accum = 0;
    let count = 0;
    for (let i = offsetBuffer; i < nextOffsetBuffer && i < buffer.length; i++) {
      accum += buffer[i];
      count++;
    }
    const sample = count > 0 ? accum / count : 0;
    const s = Math.max(-1, Math.min(1, sample));
    result[offsetResult] = s < 0 ? s * 0x8000 : s * 0x7fff;
    offsetResult++;
    offsetBuffer = nextOffsetBuffer;
  }
  return result;
}

function arrayBufferToBase64(buffer) {
  const bytes = new Uint8Array(buffer);
  let binary = "";
  const chunkSize = 0x8000;
  for (let i = 0; i < bytes.length; i += chunkSize) {
    binary += String.fromCharCode.apply(null, bytes.subarray(i, i + chunkSize));
  }
  return btoa(binary);
}

function base64ToInt16Array(b64) {
  const binary = atob(b64);
  const bytes = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i++) {
    bytes[i] = binary.charCodeAt(i);
  }
  return new Int16Array(bytes.buffer);
}

export class GeminiLiveClient {
  constructor({ onStatus, onTranscript, onTurnComplete, onToolCall, onError }) {
    this.onStatus = onStatus || (() => {});
    this.onTranscript = onTranscript || (() => {});
    this.onTurnComplete = onTurnComplete || (() => {});
    this.onToolCall = onToolCall || (() => {});
    this.onError = onError || (() => {});

    this.ws = null;
    this.connected = false;
    this.micMuted = false;

    // Mic capture
    this.micStream = null;
    this.micCtx = null;
    this.micProcessor = null;

    // 24kHz PCM Playback queue
    this.playCtx = null;
    this.nextPlayTime = 0;
    this.activeSources = [];
    this.lastPlaybackEndTs = 0;
  }

  async connect() {
    if (this.connected) return;
    const proto = window.location.protocol === "https:" ? "wss" : "ws";
    const url = `${proto}://${window.location.host}/ws/gemini`;

    this.onStatus("Connecting to Gemini Live...");
    this.ws = new WebSocket(url);

    this.ws.onopen = async () => {
      try {
        await this._startMic();
      } catch (err) {
        this.onError(`Mic permission error: ${err.message}`);
      }
    };

    this.ws.onmessage = (event) => {
      const msg = JSON.parse(event.data);
      switch (msg.type) {
        case "connected":
          this.connected = true;
          this.onStatus(`Connected (${msg.model})`);
          break;
        case "audio":
          this._enqueuePcm24k(msg.data);
          break;
        case "interrupted":
          this._flushPlayback();
          this.onTurnComplete();
          break;
        case "turn_complete":
          this.onTurnComplete();
          break;
        case "user_transcript":
          this.onTranscript("user", msg.text);
          break;
        case "ai_transcript":
        case "ai_text":
          this.onTranscript("ai", msg.text);
          break;
        case "tool_call":
          this.onToolCall(msg.name, msg.args || {});
          break;
        case "error":
          this.onError(msg.message || "Unknown Gemini Live error");
          break;
      }
    };

    this.ws.onerror = () => {
      this.onError("WebSocket connection error");
    };

    this.ws.onclose = () => {
      this.connected = false;
      this._stopMic();
      this._flushPlayback();
      this.onStatus("Disconnected");
    };
  }

  disconnect() {
    if (this.ws) {
      this.ws.close();
      this.ws = null;
    }
    this.connected = false;
    this._stopMic();
    this._flushPlayback();
  }

  setMuted(muted) {
    this.micMuted = Boolean(muted);
  }

  sendTelemetry(summary, requestCoaching = false) {
    if (!this.connected || !this.ws || this.ws.readyState !== WebSocket.OPEN) return;
    this.ws.send(
      JSON.stringify({
        type: "telemetry",
        summary,
        requestCoaching,
      })
    );
  }

  sendText(text) {
    if (!this.connected || !this.ws || this.ws.readyState !== WebSocket.OPEN) return;
    this.ws.send(JSON.stringify({ type: "text", text }));
  }

  sendVideoFrame(jpegBase64) {
    if (!this.connected || !this.ws || this.ws.readyState !== WebSocket.OPEN || !jpegBase64) return;
    this.ws.send(JSON.stringify({ type: "video", data: jpegBase64 }));
  }

  async _startMic() {
    this.micStream = await navigator.mediaDevices.getUserMedia({
      audio: {
        channelCount: 1,
        echoCancellation: true,
        noiseSuppression: true,
        autoGainControl: true,
      },
      video: false,
    });

    const AudioCtx = window.AudioContext || window.webkitAudioContext;
    this.micCtx = new AudioCtx();
    const source = this.micCtx.createMediaStreamSource(this.micStream);

    // ScriptProcessorNode provides universal browser compatibility without extra worklet files
    this.micProcessor = this.micCtx.createScriptProcessor(4096, 1, 1);
    this.micProcessor.onaudioprocess = (e) => {
      if (!this.connected || this.micMuted || !this.ws || this.ws.readyState !== WebSocket.OPEN) {
        return;
      }
      // Hard echo-lockout: never stream mic while Gemini is speaking (or within 900ms tail)
      // so laptop/stage speakers can NEVER feed Gemini's own voice back into VAD!
      if (this.activeSources.length > 0 || performance.now() - this.lastPlaybackEndTs < 900) {
        return;
      }
      const inputData = e.inputBuffer.getChannelData(0);
      // Noise gate for busy hackathon rooms
      let sumSq = 0;
      for (let i = 0; i < inputData.length; i++) sumSq += inputData[i] * inputData[i];
      const rms = Math.sqrt(sumSq / inputData.length);
      if (rms < 0.02) return;

      const pcm16 = downsampleFloat32ToInt16(inputData, this.micCtx.sampleRate, 16000);
      const b64 = arrayBufferToBase64(pcm16.buffer);
      this.ws.send(JSON.stringify({ type: "audio", data: b64 }));
    };

    const silentGain = this.micCtx.createGain();
    silentGain.gain.value = 0;
    source.connect(this.micProcessor);
    this.micProcessor.connect(silentGain);
    silentGain.connect(this.micCtx.destination);
  }

  _stopMic() {
    if (this.micProcessor) {
      this.micProcessor.disconnect();
      this.micProcessor = null;
    }
    if (this.micCtx) {
      this.micCtx.close().catch(() => {});
      this.micCtx = null;
    }
    if (this.micStream) {
      this.micStream.getTracks().forEach((t) => t.stop());
      this.micStream = null;
    }
  }

  _enqueuePcm24k(b64Data) {
    if (!this.playCtx) {
      const AudioCtx = window.AudioContext || window.webkitAudioContext;
      this.playCtx = new AudioCtx({ sampleRate: 24000 });
      this.nextPlayTime = this.playCtx.currentTime;
    }
    if (this.playCtx.state === "suspended") {
      this.playCtx.resume();
    }

    const pcm16 = base64ToInt16Array(b64Data);
    const float32 = new Float32Array(pcm16.length);
    for (let i = 0; i < pcm16.length; i++) {
      float32[i] = pcm16[i] / 32768.0;
    }

    const audioBuffer = this.playCtx.createBuffer(1, float32.length, 24000);
    audioBuffer.copyToChannel(float32, 0);

    const source = this.playCtx.createBufferSource();
    source.buffer = audioBuffer;
    source.connect(this.playCtx.destination);

    const now = this.playCtx.currentTime;
    const startAt = Math.max(now + 0.02, this.nextPlayTime);
    source.start(startAt);
    this.nextPlayTime = startAt + audioBuffer.duration;

    this.activeSources.push(source);
    source.onended = () => {
      const idx = this.activeSources.indexOf(source);
      if (idx !== -1) this.activeSources.splice(idx, 1);
      if (this.activeSources.length === 0) {
        this.lastPlaybackEndTs = performance.now();
      }
    };
  }

  _flushPlayback() {
    for (const src of this.activeSources) {
      try {
        src.stop();
      } catch {}
    }
    this.activeSources = [];
    if (this.playCtx) {
      this.nextPlayTime = this.playCtx.currentTime;
    }
  }
}

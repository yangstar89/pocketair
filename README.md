# PocketAir — Zero-Gear Air Drum Studio & Live AI Bandmate

Play drums silently in any apartment with just a webcam and headphones, backed by a real-time **Gemini Live Audio** bandmate and rhythm coach.

## Design Philosophy: Natural Hand-Role Gestures (No Aiming at Circles)
Real drummers play crossed-hand by muscle memory — they don't aim at floating circles on a screen:
- **Right Hand downward snap → Hi-Hat** (with velocity dynamics)
- **Left Hand downward snap → Snare** (with velocity dynamics)
- **Kick Drum → Auto-Kick** (default groove-locked kick) + **Spacebar** manual kick + optional **Right-Leg Cam** toggle (MediaPipe Pose right-knee/ankle stomp detection)
- **Swap L/R toggle** for left-handed drummers or pre-mirrored webcams.

## Why Hybrid Architecture?
Real-time drumming requires **<20ms latency** and **30–60 FPS** velocity detection — far faster than any cloud video LLM loop (~1 FPS, 400ms+ round-trip). PocketAir splits the work cleanly:
- **Browser (<15ms):** MediaPipe Hand Landmarker (`handedness` classification + downstroke velocity state machine with re-arming & debounce so upstrokes never double-trigger) + optional MediaPipe Pose Landmarker (right-leg kick) + Web Audio synthesized drum kits (`Acoustic`, `Lo-Fi`, `808`) & backing-track sequencer + millisecond beat-grid timing analyzer (`Pocket Score %`, per-drum `avgDriftMs`).
- **Cloud Run + Gemini Live Audio (`server.py`):** Secure server-side WebSocket proxy streaming live 16kHz mic voice, periodic timing telemetry JSON, and webcam posture snapshots to Gemini Live. Gemini talks back hands-free (24kHz PCM with barge-in) while your hands are drumming and fires live function calls (`start_jam`, `set_drum_kit`, `toggle_auto_kick`, `stop_jam`) directly into your Web Audio studio.

## Local Setup
```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

copy .env.example .env
# Add your GEMINI_API_KEY in .env

uvicorn server:app --reload --port 8080
```
Open `http://localhost:8080` in Chrome/Edge (use headphones so speaker audio doesn't bleed into the mic).

## Deploy to Cloud Run
```bash
gcloud run deploy pocketair \
  --source . \
  --region asia-southeast1 \
  --allow-unauthenticated \
  --set-env-vars GEMINI_API_KEY="YOUR_KEY_HERE"
```

## License
MIT License — see [LICENSE](LICENSE).

## Demo
Demo Link: https://pocketair-mt32x7na7a-as.a.run.app/

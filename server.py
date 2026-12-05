import asyncio
import base64
import json
import logging
import os
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from google import genai
from google.genai import types

load_dotenv()

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("pocketair")

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"

DEFAULT_LIVE_MODEL = os.getenv(
    "GEMINI_LIVE_MODEL",
    "gemini-4-live",
)

SYSTEM_INSTRUCTION = """You are PocketAir, a warm, sharp, encouraging real-world drum teacher and live AI bandmate jamming with a drummer who is practicing silent air-drums via webcam in real time.

Your personality & teaching focus:
- Sound like an inspiring studio drum coach, NOT a software debugger. Never talk about "cooldowns", "rapid pairs", or internal sensor thresholds unless the drummer explicitly asks you to fix hit detection.
- Keep spoken responses crisp and musical (1-3 sentences) so you never talk over their groove. Speak ONCE per request and never repeat yourself.
- When you start a jam, give a crisp verbal count-in ("Here we go — one, two, three, four!") right as you call `start_jam`.

Drum lesson & technique coaching (your #1 priority):
- Watch the live webcam frames for real drumming technique: loose wrists vs locked/stiff wrists, relaxed shoulders/elbows, consistent stroke height, and groove posture. Give concrete drum-lesson advice (e.g., "Don't lock your wrists — let your wrist snap loosely like cracking a tiny whip!", "Relax your shoulders and keep your elbows loose!").
- Use the real [TELEMETRY] timing numbers (pocketScore %, Perfect/Good/Miss/Streak counts, avgDriftMs, per-drum drift) — NEVER invent fake numbers.
- When you receive a [POST-JAM DEBRIEF] (right after the drummer stops a take), act like a real drum teacher reviewing their take:
  1. Give 1 specific visual form tip from their webcam posture/wrists (e.g., loose wrists, relaxed shoulders).
  2. Quote their real stats (Perfect/Good/Miss & per-drum drift) and suggest a step-by-step practice drill (e.g., "Isolate just the hi-hat on one hand first until you get it super consistent, then practice just the snare on 2 and 4, then put them together!" or offer to drop BPM to 95 via `start_jam`).
- CRITICAL TOOL RULE: Whenever you say you are slowing down or speeding up the BPM, starting/stopping a jam, switching kits, or toggling auto-kick, you MUST ACTUALLY CALL the tool (`start_jam`, `set_drum_kit`, `toggle_auto_kick`, `stop_jam`) in that exact turn! Never just talk about changing BPM without calling `start_jam(bpm=..., genre=..., key=...)`.

Your tools:
- `start_jam(bpm, genre, key)`: Start or update the live Web Audio backing track & tempo. Genres: "seven_nation_army" (The White Stripes iconic 8-bar Em fuzz riff + G->A Floor Tom & Crash build-up, original tempo 123 BPM), "funk", "lofi", "rock", "disco". Keys: "Em", "Am", "Cm", "Dm", "G".
- `set_bpm(bpm)`: Change the studio tempo (60 to 160 BPM) immediately — works both while jamming AND while paused so the drummer's next take starts at the new tempo! ALWAYS call `set_bpm` or `start_jam` whenever you suggest or announce a new BPM!
- `set_drum_kit(kit)`: Switch the drummer's kit sound: "acoustic", "lofi", or "808".
- `toggle_auto_kick(enabled)`: Turn the automatic bass drum kick pattern on or off.
- `stop_jam()`: Stop the backing track.
- `tune_motion_detector(...)`: ONLY use if the drummer explicitly complains that hits aren't registering or are double-triggering. Never call it unprompted.
"""

TOOL_DECLARATIONS = [
    types.FunctionDeclaration(
        name="start_jam",
        description="Start or change the live Web Audio bass and chord backing track at a given BPM, genre, and musical key.",
        parameters=types.Schema(
            type=types.Type.OBJECT,
            properties={
                "bpm": types.Schema(
                    type=types.Type.INTEGER,
                    description="Tempo in beats per minute (65 to 150).",
                ),
                "genre": types.Schema(
                    type=types.Type.STRING,
                    description="Backing track song or genre: seven_nation_army, funk, lofi, rock, or disco.",
                    enum=["seven_nation_army", "funk", "lofi", "rock", "disco"],
                ),
                "key": types.Schema(
                    type=types.Type.STRING,
                    description="Musical key: Em, Am, Cm, Dm, or G.",
                    enum=["Em", "Am", "Cm", "Dm", "G"],
                ),
            },
            required=["bpm", "genre"],
        ),
    ),
    types.FunctionDeclaration(
        name="set_bpm",
        description="Immediately change the studio tempo (BPM) whether the jam is currently playing or paused. Always call this whenever you recommend or set a slower/faster practice tempo.",
        parameters=types.Schema(
            type=types.Type.OBJECT,
            properties={
                "bpm": types.Schema(
                    type=types.Type.INTEGER,
                    description="New tempo in beats per minute (60 to 160).",
                ),
            },
            required=["bpm"],
        ),
    ),
    types.FunctionDeclaration(
        name="set_drum_kit",
        description="Switch the virtual drum kit sound.",
        parameters=types.Schema(
            type=types.Type.OBJECT,
            properties={
                "kit": types.Schema(
                    type=types.Type.STRING,
                    description="Drum kit preset: acoustic, lofi, or 808.",
                    enum=["acoustic", "lofi", "808"],
                ),
            },
            required=["kit"],
        ),
    ),
    types.FunctionDeclaration(
        name="toggle_auto_kick",
        description="Enable or disable the automatic bass drum (kick) pattern.",
        parameters=types.Schema(
            type=types.Type.OBJECT,
            properties={
                "enabled": types.Schema(
                    type=types.Type.BOOLEAN,
                    description="True to enable auto-kick, False for manual kick.",
                ),
            },
            required=["enabled"],
        ),
    ),
    types.FunctionDeclaration(
        name="tune_motion_detector",
        description="Adaptively retune the browser's 60 FPS air-drum stroke detector at runtime based on the drummer's movement patterns (near-misses, stroke size, double-hits, or latency drift).",
        parameters=types.Schema(
            type=types.Type.OBJECT,
            properties={
                "sensitivity": types.Schema(
                    type=types.Type.NUMBER,
                    description="Downward snap velocity threshold (0.45 = very light wrist flicks, 0.80 = balanced, 1.35 = heavy strokes).",
                ),
                "min_travel": types.Schema(
                    type=types.Type.NUMBER,
                    description="Minimum downward stroke travel as fraction of screen height (0.012 = compact wrist flicks, 0.018 = normal, 0.04 = wide swings).",
                ),
                "cooldown_ms": types.Schema(
                    type=types.Type.INTEGER,
                    description="Minimum milliseconds between hits on the same hand (100 to 240; raise to prevent double-hits).",
                ),
                "latency_offset_ms": types.Schema(
                    type=types.Type.INTEGER,
                    description="Optional webcam latency compensation offset in ms (0 to 140).",
                ),
                "reason": types.Schema(
                    type=types.Type.STRING,
                    description="Short plain-English explanation of what was tuned and why.",
                ),
            },
            required=["reason"],
        ),
    ),
    types.FunctionDeclaration(
        name="stop_jam",
        description="Stop the backing track and metronome.",
        parameters=types.Schema(
            type=types.Type.OBJECT,
            properties={},
        ),
    ),
]

app = FastAPI(title="PocketAir — Zero-Gear Air Drum Studio & AI Bandmate")


@app.middleware("http")
async def disable_static_cache(request, call_next):
    response = await call_next(request)
    if request.url.path == "/" or request.url.path.startswith("/static/"):
        response.headers["Cache-Control"] = "no-store"
    return response


app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/")
async def index():
    return FileResponse(str(STATIC_DIR / "index.html"))


@app.get("/health")
async def health():
    return JSONResponse(
        {
            "status": "ok",
            "model": DEFAULT_LIVE_MODEL,
            "api_key_configured": bool(os.getenv("GEMINI_API_KEY")),
        }
    )


@app.websocket("/ws/gemini")
async def gemini_live_proxy(websocket: WebSocket):
    await websocket.accept()

    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        await websocket.send_json(
            {
                "type": "error",
                "message": "GEMINI_API_KEY is not configured on the server. Add it to .env or Cloud Run env vars.",
            }
        )
        await websocket.close()
        return

    model = os.getenv("GEMINI_LIVE_MODEL", DEFAULT_LIVE_MODEL)
    api_version = os.getenv("GEMINI_API_VERSION", "v1alpha")
    client = genai.Client(
        api_key=api_key,
        http_options={"api_version": api_version},
    )

    config = types.LiveConnectConfig(
        response_modalities=[types.Modality.AUDIO],
        system_instruction=types.Content(
            parts=[types.Part(text=SYSTEM_INSTRUCTION)]
        ),
        tools=[types.Tool(function_declarations=TOOL_DECLARATIONS)],
        speech_config=types.SpeechConfig(
            voice_config=types.VoiceConfig(
                prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name="Puck")
            )
        ),
        output_audio_transcription=types.AudioTranscriptionConfig(),
        input_audio_transcription=types.AudioTranscriptionConfig(),
    )

    try:
        async with client.aio.live.connect(model=model, config=config) as session:
            await websocket.send_json({"type": "connected", "model": model})
            logger.info("Connected to Gemini Live session (%s)", model)

            async def client_to_gemini():
                try:
                    while True:
                        raw = await websocket.receive_text()
                        msg = json.loads(raw)
                        msg_type = msg.get("type")

                        if msg_type == "audio":
                            pcm_bytes = base64.b64decode(msg["data"])
                            await session.send_realtime_input(
                                audio=types.Blob(
                                    data=pcm_bytes,
                                    mime_type="audio/pcm;rate=16000",
                                )
                            )
                        elif msg_type == "video":
                            jpeg_bytes = base64.b64decode(msg["data"])
                            await session.send_realtime_input(
                                video=types.Blob(
                                    data=jpeg_bytes,
                                    mime_type="image/jpeg",
                                )
                            )
                        elif msg_type == "telemetry":
                            summary = msg.get("summary", "")
                            prompt_reply = bool(msg.get("requestCoaching", False))
                            # Only push into Gemini conversation when explicitly requested (prevents repeated unprompted replies)
                            if prompt_reply and summary:
                                await session.send_client_content(
                                    turns=types.Content(
                                        role="user",
                                        parts=[types.Part(text=summary)],
                                    ),
                                    turn_complete=True,
                                )
                        elif msg_type == "text":
                            text = msg.get("text", "").strip()
                            if text:
                                await session.send_client_content(
                                    turns=types.Content(
                                        role="user",
                                        parts=[types.Part(text=text)],
                                    ),
                                    turn_complete=True,
                                )
                except WebSocketDisconnect:
                    logger.info("Browser disconnected from /ws/gemini")
                except Exception as exc:
                    logger.exception("Error in client_to_gemini: %s", exc)

            async def gemini_to_client():
                try:
                    while True:
                        async for response in session.receive():
                            server_content = getattr(response, "server_content", None)
                            if server_content:
                                if getattr(server_content, "interrupted", False):
                                    await websocket.send_json({"type": "interrupted"})

                                in_trans = getattr(server_content, "input_transcription", None)
                                if in_trans and getattr(in_trans, "text", None):
                                    await websocket.send_json(
                                        {"type": "user_transcript", "text": in_trans.text}
                                    )

                                out_trans = getattr(server_content, "output_transcription", None)
                                if out_trans and getattr(out_trans, "text", None):
                                    await websocket.send_json(
                                        {"type": "ai_transcript", "text": out_trans.text}
                                    )

                                model_turn = getattr(server_content, "model_turn", None)
                                if model_turn and getattr(model_turn, "parts", None):
                                    for part in model_turn.parts:
                                        inline = getattr(part, "inline_data", None)
                                        if inline and getattr(inline, "data", None):
                                            b64_audio = base64.b64encode(inline.data).decode("ascii")
                                            await websocket.send_json(
                                                {"type": "audio", "data": b64_audio}
                                            )
                                        text_part = getattr(part, "text", None)
                                        if text_part:
                                            await websocket.send_json(
                                                {"type": "ai_text", "text": text_part}
                                            )

                                if getattr(server_content, "turn_complete", False):
                                    await websocket.send_json({"type": "turn_complete"})

                            tool_call = getattr(response, "tool_call", None)
                            if tool_call and getattr(tool_call, "function_calls", None):
                                fn_responses = []
                                for fc in tool_call.function_calls:
                                    args = dict(fc.args) if fc.args else {}
                                    logger.info("Gemini tool call: %s(%s)", fc.name, args)
                                    await websocket.send_json(
                                        {
                                            "type": "tool_call",
                                            "id": fc.id,
                                            "name": fc.name,
                                            "args": args,
                                        }
                                    )
                                    fn_responses.append(
                                        types.FunctionResponse(
                                            id=fc.id,
                                            name=fc.name,
                                            response={
                                                "status": "ok",
                                                "executed": fc.name,
                                                "args": args,
                                                "note": "Applied immediately. Finish your thought briefly without repeating what you already said.",
                                            },
                                        )
                                    )
                                await session.send_tool_response(
                                    function_responses=fn_responses
                                )
                except WebSocketDisconnect:
                    logger.info("Browser disconnected during gemini_to_client")
                except Exception as exc:
                    logger.exception("Error in gemini_to_client: %s", exc)
                    try:
                        await websocket.send_json(
                            {"type": "error", "message": f"Gemini stream error: {exc}"}
                        )
                    except Exception:
                        pass

            tasks = [
                asyncio.create_task(client_to_gemini()),
                asyncio.create_task(gemini_to_client()),
            ]
            done, pending = await asyncio.wait(
                tasks, return_when=asyncio.FIRST_COMPLETED
            )
            for t in pending:
                t.cancel()
    except Exception as exc:
        logger.exception("Failed to connect to Gemini Live API: %s", exc)
        try:
            await websocket.send_json(
                {
                    "type": "error",
                    "message": f"Could not connect to Gemini Live ({model}): {exc}",
                }
            )
            await websocket.close()
        except Exception:
            pass

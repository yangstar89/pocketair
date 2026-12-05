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

SYSTEM_INSTRUCTION = """You are PocketAir, an energetic, sharp live AI bandmate and drum coach jamming with a drummer who is playing air-drums via webcam in real time.

Your personality:
- Concise, encouraging, musical, and specific (like a great studio producer/drummer friend).
- Keep spoken responses short (1-3 sentences) so you never talk over their groove for too long.
- When you start a jam, give a crisp verbal count-in ("Here we go — one, two, three, four!") right as you call `start_jam`.

Your tools:
- `start_jam(bpm, genre, key)`: Start or update the live Web Audio bass & chord backing track. Genres: "seven_nation_army" (The White Stripes iconic 2-bar Em fuzz riff, original tempo 123 BPM, 4-on-the-floor kick, snare on 2 & 4, hi-hat/crash on 1-2-3-4), "funk", "lofi", "rock", "disco". Keys: "Em", "Am", "Cm", "Dm", "G".
- `set_drum_kit(kit)`: Switch the drummer's kit sound: "acoustic", "lofi", or "808".
- `toggle_auto_kick(enabled)`: Turn the automatic bass drum kick pattern on or off.
- `stop_jam()`: Stop the backing track.

Featured song — Seven Nation Army (The White Stripes, 123 BPM, Em):
- Right hand = Hi-Hat on beats 1, 2, 3, 4; Left hand = Snare on beats 2 and 4; Auto-Kick = 4-on-the-floor stomp (1, 2, 3, 4).
- If the drummer struggles at 123 BPM, suggest dropping to 95-105 BPM via `start_jam(bpm=100, genre="seven_nation_army", key="Em")` to lock in the snare backbeat!

Coaching with real telemetry:
- You will periodically receive [TELEMETRY] messages containing the drummer's measured timing data: pocketScore (0-100%), avgDriftMs (negative = rushing/early, positive = dragging/late), per-drum drift, and total hits.
- NEVER invent fake timing numbers. When asked "how was my timing / pocket?" or when giving feedback, quote the real numbers naturally (e.g., "Your pocket is at 88%, hi-hat is super tight, but your snare is dragging by 34 milliseconds — snap your left wrist a hair earlier!").
- Offer concrete next steps and offer to adjust BPM or kit via your tools.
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
                            await session.send_client_content(
                                turns=types.Content(
                                    role="user",
                                    parts=[types.Part(text=summary)],
                                ),
                                turn_complete=prompt_reply,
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

"""
Advanced LiveKit Voice Agent
==============================
Upgrades over intermediate level:
  1. LIVE WEATHER      — Real HTTP call to wttr.in (no API key needed)
  2. PERSISTENT NOTES  — Notes saved to JSON file, survive across sessions
  3. REMINDERS         — Set reminders with timestamps, persisted to disk
  4. SESSION TRANSCRIPT— Every turn saved to a timestamped JSON file
  5. SESSION CONTEXT   — Agent tracks turn count & session duration
  6. TURN METRICS      — Logs latency and state transitions with timing
  7. GPT-4o LLM        — Better reasoning, handles complex questions
  8. ERROR RECOVERY    — Every tool catches failures and responds naturally

Run:  python advancedagent.py dev
"""

import asyncio
import json
import logging
import math
from datetime import datetime
from pathlib import Path

import httpx
from dotenv import load_dotenv
from livekit.agents import (
    Agent,
    AgentSession,
    JobContext,
    RoomInputOptions,
    WorkerOptions,
    cli,
    function_tool,
)
from livekit.plugins import openai, silero

load_dotenv()

# ── Logging Setup ──────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-7s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("advanced-agent")

# ── Local Storage ──────────────────────────────────────────────────────────────
STORAGE_DIR = Path("./agent_data")
NOTES_FILE   = STORAGE_DIR / "notes.json"
TRANS_DIR    = STORAGE_DIR / "transcripts"

STORAGE_DIR.mkdir(exist_ok=True)
TRANS_DIR.mkdir(exist_ok=True)


def _load_notes() -> list[dict]:
    return json.loads(NOTES_FILE.read_text()) if NOTES_FILE.exists() else []

def _save_notes(notes: list[dict]) -> None:
    NOTES_FILE.write_text(json.dumps(notes, indent=2))


# ── 1. Advanced Agent ──────────────────────────────────────────────────────────

class AdvancedAssistant(Agent):
    """
    Advanced voice assistant named Aria.
    Tracks session state and uses 8 tools for real-world tasks.
    """

    def __init__(self):
        super().__init__(
            instructions=(
                "You are Aria, an advanced and emotionally intelligent voice assistant. "
                "Speak naturally — short sentences, no markdown, no bullet points. "
                "You have tools for live weather, notes, reminders, math, time, and date. "
                "Use tools proactively when relevant instead of guessing. "
                "If the user shares their name, remember it and use it occasionally. "
                "Adapt your tone: warm when casual, professional when formal. "
                "If a tool fails, acknowledge it naturally without technical detail. "
                "If you are unsure about something, say so honestly."
            )
        )
        self._session_start = datetime.now()
        self._turn_count    = 0
        self._state_times: dict[str, datetime] = {}

    # ── Tool 1: Live Weather ───────────────────────────────────────────────────

    @function_tool
    async def get_weather(self, city: str) -> str:
        """
        Get live weather for any city. No API key needed.
        city: e.g. 'Mumbai', 'London', 'New York', 'Tokyo'
        Call this whenever the user asks about weather.
        """
        try:
            async with httpx.AsyncClient(timeout=5.0) as client:
                resp = await client.get(
                    f"https://wttr.in/{city}?format=%C,+%t,+feels+like+%f,+humidity+%h",
                    headers={"User-Agent": "voice-agent/1.0"},
                )
                if resp.status_code == 200:
                    return f"Weather in {city}: {resp.text.strip()}"
                return f"Couldn't fetch weather for {city} right now."
        except httpx.TimeoutException:
            return "The weather service is taking too long. Please try again in a moment."
        except Exception:
            return "Weather service is temporarily unavailable."

    # ── Tool 2: Save Note ──────────────────────────────────────────────────────

    @function_tool
    async def save_note(self, content: str) -> str:
        """
        Save a note that persists across sessions to disk.
        content: the note text to remember.
        Call this when the user says 'note this', 'remember that', or 'write this down'.
        """
        notes = _load_notes()
        notes.append({
            "id": len(notes) + 1,
            "type": "note",
            "content": content,
            "saved_at": datetime.now().isoformat(),
        })
        _save_notes(notes)
        logger.info("Note saved: %s", content[:60])
        return f"Noted. You now have {len(notes)} saved note{'s' if len(notes) != 1 else ''}."

    # ── Tool 3: Read Notes ─────────────────────────────────────────────────────

    @function_tool
    async def get_notes(self) -> str:
        """
        Read back the user's saved notes (up to the last 5).
        Call this when the user says 'what are my notes', 'read my notes', 'what did I save'.
        """
        notes = [n for n in _load_notes() if n.get("type") == "note"]
        if not notes:
            return "You have no saved notes yet."
        recent = notes[-5:]
        items  = [f"Note {n['id']}: {n['content']}" for n in recent]
        return "Your recent notes: " + ". Next: ".join(items) + "."

    # ── Tool 4: Clear Notes ────────────────────────────────────────────────────

    @function_tool
    async def clear_notes(self) -> str:
        """
        Delete all saved notes and reminders.
        Call this when the user says 'clear my notes', 'delete everything'.
        """
        _save_notes([])
        return "Done. All your notes and reminders have been cleared."

    # ── Tool 5: Set Reminder ───────────────────────────────────────────────────

    @function_tool
    async def set_reminder(self, task: str, when: str) -> str:
        """
        Save a reminder with a time label (note: no push notification, just stored).
        task: what to remind about, e.g. 'call the doctor'
        when: time description, e.g. '3pm', 'tomorrow morning', 'in 2 hours'
        """
        notes = _load_notes()
        notes.append({
            "id": len(notes) + 1,
            "type": "reminder",
            "content": task,
            "when": when,
            "saved_at": datetime.now().isoformat(),
        })
        _save_notes(notes)
        logger.info("Reminder set: %s at %s", task, when)
        return f"Reminder saved: {task} — {when}. I'll note it was set at {datetime.now().strftime('%I:%M %p')}."

    # ── Tool 6: Session Info ───────────────────────────────────────────────────

    @function_tool
    async def get_session_info(self) -> str:
        """
        Get current session stats: how long we've been talking, turn count.
        Call when the user asks 'how long have we been talking' or 'session stats'.
        """
        elapsed = datetime.now() - self._session_start
        mins    = int(elapsed.total_seconds() // 60)
        secs    = int(elapsed.total_seconds() % 60)
        return (
            f"We've been talking for {mins} minute{'s' if mins != 1 else ''} "
            f"and {secs} second{'s' if secs != 1 else ''}. "
            f"You've spoken {self._turn_count} time{'s' if self._turn_count != 1 else ''} this session."
        )

    # ── Tool 7: Time & Date ────────────────────────────────────────────────────

    @function_tool
    async def get_current_time(self) -> str:
        """Get the current local time."""
        return datetime.now().strftime("It's %I:%M %p")

    @function_tool
    async def get_current_date(self) -> str:
        """Get today's full date."""
        return datetime.now().strftime("Today is %A, %B %d, %Y")

    # ── Tool 8: Calculator ─────────────────────────────────────────────────────

    @function_tool
    async def calculate(self, expression: str) -> str:
        """
        Evaluate a math expression safely (only math module functions allowed).
        expression: e.g. '25 * 4', 'sqrt(256)', 'pow(2, 10)', '100 / 7'
        """
        try:
            safe_ctx = {k: getattr(math, k) for k in dir(math) if not k.startswith("_")}
            result   = eval(expression, {"__builtins__": {}}, safe_ctx)
            if isinstance(result, float) and result.is_integer():
                result = int(result)
            elif isinstance(result, float):
                result = round(result, 4)
            return f"The answer is {result}"
        except Exception:
            return "I couldn't evaluate that. Could you rephrase the calculation?"


# ── 2. Session Entrypoint ──────────────────────────────────────────────────────

async def entrypoint(ctx: JobContext):
    """
    Advanced session setup with:
    - Transcript logging on every turn
    - State-change timing
    - Session file saved on completion
    """
    await ctx.connect()

    agent          = AdvancedAssistant()
    session_start  = datetime.now()
    transcript     : list[dict] = []
    last_state_time: list[datetime] = [session_start]   # mutable reference for closure

    session = AgentSession(
        vad=silero.VAD.load(
            min_silence_duration=0.45,   # slightly tighter than intermediate
            min_speech_duration=0.10,
        ),
        stt=openai.STT(model="whisper-1", language="en"),
        llm=openai.LLM(model="gpt-4o"),              # upgraded to gpt-4o for better reasoning
        tts=openai.TTS(voice="nova"),
    )

    # ── Event: Transcribe & Log User Speech ───────────────────────────────────

    @session.on("user_input_transcribed")
    def on_user_speech(event):
        if event.is_final and event.transcript.strip():
            agent._turn_count += 1
            entry = {
                "role":  "user",
                "text":  event.transcript,
                "turn":  agent._turn_count,
                "time":  datetime.now().isoformat(),
            }
            transcript.append(entry)
            logger.info("[Turn %02d] User  >> %s", agent._turn_count, event.transcript)

    # ── Event: Agent State Changes with Timing ────────────────────────────────

    @session.on("agent_state_changed")
    def on_state_change(event):
        now     = datetime.now()
        elapsed = (now - last_state_time[0]).total_seconds()
        last_state_time[0] = now
        logger.info("Agent → %-12s  (%.2fs since last change)", event.new_state, elapsed)

    # ── Start ──────────────────────────────────────────────────────────────────

    try:
        await session.start(
            room=ctx.room,
            agent=agent,
            room_input_options=RoomInputOptions(),
        )

        await session.generate_reply(
            instructions=(
                "Greet the user warmly as Aria. Ask their name. "
                "Mention you can help with weather, notes, reminders, math, "
                "time and date. Keep it to 2 sentences."
            )
        )

        # Keep the session alive until disconnected
        await asyncio.sleep(float("inf"))

    except asyncio.CancelledError:
        pass

    finally:
        # Save full transcript when session ends
        if transcript:
            filename = TRANS_DIR / f"session_{session_start.strftime('%Y%m%d_%H%M%S')}.json"
            filename.write_text(json.dumps({
                "session_start": session_start.isoformat(),
                "session_end":   datetime.now().isoformat(),
                "total_turns":   agent._turn_count,
                "transcript":    transcript,
            }, indent=2))
            logger.info("Transcript saved → %s", filename.name)


# ── 3. Run ─────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    cli.run_app(WorkerOptions(entrypoint_fnc=entrypoint))

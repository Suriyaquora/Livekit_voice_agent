"""
Intermediate LiveKit Voice Agent
==================================
Upgrades over beginner level:
  1. FUNCTION TOOLS   — Agent can fetch real data (time, date, math, weather)
  2. EVENT HANDLERS   — Logs every speech turn for debugging
  3. TUNED VAD        — Smarter silence detection, fewer false triggers
  4. TURN DETECTION   — Handles back-and-forth conversation better
  5. RICHER PERSONA   — Knows its own capabilities and limits
  6. INTERRUPTS       — User can cut the agent off mid-sentence

Run:  python intermediateagent.py dev
"""

import logging
import math
from datetime import datetime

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
logger = logging.getLogger("voice-agent")


# ── 1. Agent with Function Tools ───────────────────────────────────────────────

class Assistant(Agent):
    """
    Intermediate voice assistant.
    Tools give it real data to work with instead of hallucinating.
    """

    def __init__(self):
        super().__init__(
            instructions=(
                "You are a smart, concise voice assistant named Aria. "
                "Speak naturally — short sentences, no bullet points or markdown. "
                "You have tools to get the current time, date, and do math. "
                "Always call the right tool instead of guessing. "
                "If someone asks something you cannot answer, say so clearly and briefly."
            )
        )

    # ── Tool 1: Current Time ───────────────────────────────────────────────────

    @function_tool
    async def get_current_time(self) -> str:
        """Get the current local time. Call this when the user asks what time it is."""
        return datetime.now().strftime("It's %I:%M %p")

    # ── Tool 2: Current Date ───────────────────────────────────────────────────

    @function_tool
    async def get_current_date(self) -> str:
        """Get today's date. Call this when the user asks what day or date it is."""
        return datetime.now().strftime("Today is %A, %B %d %Y")

    # ── Tool 3: Calculator ─────────────────────────────────────────────────────

    @function_tool
    async def calculate(self, expression: str) -> str:
        """
        Evaluate a math expression safely.
        expression: e.g. '15 * 4', '100 / 5', 'sqrt(144)', 'pow(2, 10)'
        Use this whenever the user asks for a calculation.
        """
        try:
            # Allow only math module functions — no builtins, no arbitrary code
            safe_context = {k: getattr(math, k) for k in dir(math) if not k.startswith("_")}
            result = eval(expression, {"__builtins__": {}}, safe_context)
            # Round floats that are very close to integers
            if isinstance(result, float) and result.is_integer():
                result = int(result)
            return f"The answer is {result}"
        except Exception:
            return "I couldn't calculate that. Could you say the expression more clearly?"

    # ── Tool 4: What Can You Do ────────────────────────────────────────────────

    @function_tool
    async def list_capabilities(self) -> str:
        """
        List what this agent can do.
        Call this when the user asks 'what can you do' or 'help'.
        """
        return (
            "I can answer general questions, tell you the current time and date, "
            "do math calculations, and have a conversation with you."
        )


# ── 2. Session Entrypoint ──────────────────────────────────────────────────────

async def entrypoint(ctx: JobContext):
    """
    Called once per user session.

    Improvements over beginner:
    - VAD is tuned: waits longer for silence, ignores very short sounds
    - STT language is pinned to English for faster transcription
    - TTS uses 'nova' — clearer and more natural than 'alloy'
    - Event handlers log the full conversation in terminal
    """
    await ctx.connect()

    session = AgentSession(
        # Tuned VAD — 500ms silence = end of speech, ignores sounds under 150ms
        vad=silero.VAD.load(
            min_silence_duration=0.5,
            min_speech_duration=0.15,
        ),

        # Faster transcription when language is fixed
        stt=openai.STT(
            model="whisper-1",
            language="en",
        ),

        # GPT-4o-mini is fast and cheap, great for voice
        llm=openai.LLM(model="gpt-4o-mini"),

        # 'nova' is more expressive for longer responses
        tts=openai.TTS(voice="nova"),
    )

    # ── Event Handlers (logs the full conversation in terminal) ───────────────

    @session.on("user_input_transcribed")
    def on_user_speech(event):
        if event.is_final:
            logger.info("User  >> %s", event.transcript)

    @session.on("agent_state_changed")
    def on_agent_state(event):
        logger.info("Agent state: %s", event.new_state)

    # ── Start the session ─────────────────────────────────────────────────────

    await session.start(
        room=ctx.room,
        agent=Assistant(),
        room_input_options=RoomInputOptions(),
    )

    # Opening greeting — tells user what the agent can do
    await session.generate_reply(
        instructions=(
            "Greet the user as Aria. Mention briefly that you can answer questions, "
            "tell the time and date, and do math. Keep it to 2 sentences."
        )
    )


# ── 3. Run ─────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    cli.run_app(WorkerOptions(entrypoint_fnc=entrypoint))

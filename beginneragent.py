"""
Beginner-Friendly LiveKit Voice Agent
======================================
A simple AI voice assistant that:
  1. LISTENS  — Speech-to-Text  (OpenAI Whisper)
  2. THINKS   — Language Model  (GPT-4o-mini)
  3. SPEAKS   — Text-to-Speech  (OpenAI TTS)

Setup:
  1. Copy .env.example → .env and fill in your keys
  2. uv run python beginneragent.py dev   ← starts the agent in dev mode

How it works:
  - The agent runs as a LiveKit Worker that waits for users to join a room
  - When a user joins, entrypoint() is called automatically
  - The voice pipeline handles the full listen → think → speak loop for you
"""

from dotenv import load_dotenv
from livekit.agents import (
    Agent,
    AgentSession,
    JobContext,
    RoomInputOptions,
    WorkerOptions,
    cli,
)
from livekit.plugins import openai, silero

load_dotenv()


# ── 1. Define Your Agent ───────────────────────────────────────────────────────

class Assistant(Agent):
    """
    The AI personality of your voice agent.
    Change 'instructions' to change how the agent behaves.
    """

    def __init__(self):
        super().__init__(
            instructions=(
                "You are a friendly and helpful voice assistant. "
                "Keep your answers short and conversational — "
                "you are speaking out loud, not writing. "
                "Avoid bullet points, markdown, or long explanations."
            )
        )


# ── 2. Session Entrypoint ──────────────────────────────────────────────────────

async def entrypoint(ctx: JobContext):
    """
    Called once each time a user connects to the LiveKit room.

    The voice pipeline has 4 components:
      VAD  — Voice Activity Detection: knows when the user starts / stops talking
      STT  — Speech-to-Text:          converts the user's voice into text
      LLM  — Language Model:          generates an AI response from the text
      TTS  — Text-to-Speech:          speaks the AI response back to the user
    """
    # Connect to the LiveKit room
    await ctx.connect()

    # Build the voice pipeline
    session = AgentSession(
        vad=silero.VAD.load(),                    # detects speech vs silence
        stt=openai.STT(model="whisper-1"),         # voice → text
        llm=openai.LLM(model="gpt-4o-mini"),       # text → AI response
        tts=openai.TTS(voice="alloy"),             # AI response → voice
    )

    # Attach the agent and start listening
    await session.start(
        room=ctx.room,
        agent=Assistant(),
        room_input_options=RoomInputOptions(),
    )

    # Say hello when the user first connects
    await session.generate_reply(
        instructions="Greet the user warmly and ask how you can help today."
    )


# ── 3. Run ─────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    # Start the worker. Run with:  python beginneragent.py dev
    cli.run_app(WorkerOptions(entrypoint_fnc=entrypoint))

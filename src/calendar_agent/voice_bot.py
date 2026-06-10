"""Real-time voice agent: Pipecat + Gemini Live (native audio).

Browser mode (default — SmallWebRTC, no audio libraries needed):
    python -m calendar_agent.voice_bot
    # open http://localhost:7860, click Connect, talk to "Cal"

Cekura eval mode (raw-PCM WebSocket, one fresh pipeline per call):
    python -m calendar_agent.voice_bot --cekura
    # exposes ws://0.0.0.0:7861/ws
    # then: ngrok http 7861
    # use wss://<ngrok-id>.ngrok.io/ws as --bot-url in cekura_runner.py

Both modes share the same system prompt and tool dispatcher as the text
core (core.py), so eval findings transfer directly to what you ship.
"""

from __future__ import annotations

from . import config
from .calendar_store import CalendarStore
from .tools import execute_tool, pipecat_tools_schema


# ---------------------------------------------------------------------------
# Raw-PCM serializer for Cekura (16 kHz, 16-bit signed, mono, no container)
# ---------------------------------------------------------------------------

from pipecat.frames.frames import Frame, InputAudioRawFrame, OutputAudioRawFrame
from pipecat.serializers.base_serializer import FrameSerializer


class _RawPCMSerializer(FrameSerializer):
    """Converts raw PCM bytes ↔ Pipecat audio frames for Cekura's WebSocket protocol."""

    async def serialize(self, frame: Frame) -> bytes | None:
        if isinstance(frame, OutputAudioRawFrame):
            return frame.audio
        return None

    async def deserialize(self, data: bytes | str) -> Frame | None:
        if isinstance(data, bytes) and data:
            return InputAudioRawFrame(audio=data, sample_rate=16_000, num_channels=1)
        return None


# ---------------------------------------------------------------------------
# Browser bot — unchanged, called by the Pipecat runner once per connection
# ---------------------------------------------------------------------------

async def bot(runner_args) -> None:
    """Entry point the Pipecat runner invokes once a browser client connects."""
    from datetime import date

    from pipecat.audio.vad.silero import SileroVADAnalyzer
    from pipecat.frames.frames import LLMRunFrame
    from pipecat.pipeline.pipeline import Pipeline
    from pipecat.pipeline.runner import PipelineRunner
    from pipecat.pipeline.task import PipelineParams, PipelineTask
    from pipecat.processors.aggregators.llm_context import LLMContext
    from pipecat.processors.aggregators.llm_response_universal import (
        LLMContextAggregatorPair,
    )
    from pipecat.runner.utils import create_transport
    from pipecat.services.google.gemini_live.llm import GeminiLiveLLMService
    from pipecat.transports.base_transport import TransportParams

    # The runner hands us a connection; build the matching transport with VAD for turn-taking.
    transport = await create_transport(
        runner_args,
        {
            "webrtc": lambda: TransportParams(
                audio_in_enabled=True,
                audio_out_enabled=True,
                vad_analyzer=SileroVADAnalyzer(),
            ),
        },
    )

    # One calendar store per call; same dispatcher the text core uses.
    store = CalendarStore()
    tools = pipecat_tools_schema()

    # Anchor "today" so relative dates ("tomorrow") line up with the seeded events,
    # mirroring what the text core does. (Uses the real current date.)
    system_instruction = (
        f"{config.SYSTEM_INSTRUCTION}\nThe current date is {date.today().isoformat()}."
    )

    llm = GeminiLiveLLMService(
        api_key=config.get_api_key(),
        model=config.DEFAULT_VOICE_MODEL,
        system_instruction=system_instruction,
        tools=tools,
    )

    async def handle_tool(params):
        """Single handler for both tools → shared execute_tool."""
        result = execute_tool(store, params.function_name, params.arguments)
        await params.result_callback(result)

    for name in ("list_events", "create_event"):
        llm.register_function(name, handle_tool)

    context = LLMContext(tools=tools)
    aggregator = LLMContextAggregatorPair(context)

    pipeline = Pipeline(
        [
            transport.input(),
            aggregator.user(),
            llm,
            transport.output(),
            aggregator.assistant(),
        ]
    )
    task = PipelineTask(pipeline, params=PipelineParams(allow_interruptions=True))

    @transport.event_handler("on_client_connected")
    async def on_client_connected(transport, client):
        # This is the missing kickoff: the LLMRunFrame is what makes Gemini actually
        # start generating. Without it the bot connects but never speaks — and the
        # browser just shows "Waiting for messages…".
        context.add_message(
            {
                "role": "developer",
                "content": "Greet the user in one short sentence and ask how you can help with their calendar.",
            }
        )
        await task.queue_frames([LLMRunFrame()])

    @transport.event_handler("on_client_disconnected")
    async def on_client_disconnected(transport, client):
        await task.cancel()

    await PipelineRunner(handle_sigint=runner_args.handle_sigint).run(task)


# ---------------------------------------------------------------------------
# Cekura WebSocket handler — one fresh pipeline per incoming connection
# ---------------------------------------------------------------------------

async def _cekura_ws_handler(websocket) -> None:
    """Handle one Cekura WebSocket connection with a fresh pipeline per call."""
    from datetime import date

    from pipecat.audio.vad.silero import SileroVADAnalyzer
    from pipecat.frames.frames import LLMRunFrame
    from pipecat.pipeline.pipeline import Pipeline
    from pipecat.pipeline.runner import PipelineRunner
    from pipecat.pipeline.task import PipelineParams, PipelineTask
    from pipecat.processors.aggregators.llm_context import LLMContext
    from pipecat.processors.aggregators.llm_response_universal import (
        LLMContextAggregatorPair,
    )
    from pipecat.services.google.gemini_live.llm import GeminiLiveLLMService
    from pipecat.transports.websocket.fastapi import (
        FastAPIWebsocketParams,
        FastAPIWebsocketTransport,
    )

    await websocket.accept()

    transport = FastAPIWebsocketTransport(
        websocket=websocket,
        params=FastAPIWebsocketParams(
            audio_in_enabled=True,
            audio_out_enabled=True,
            audio_in_sample_rate=16_000,
            audio_out_sample_rate=16_000,
            vad_analyzer=SileroVADAnalyzer(),
            serializer=_RawPCMSerializer(),
        ),
    )

    # Fresh store + context for every call so scenarios don't bleed into each other.
    store = CalendarStore()
    tools = pipecat_tools_schema()
    system_instruction = (
        f"{config.SYSTEM_INSTRUCTION}\nThe current date is {date.today().isoformat()}."
    )

    llm = GeminiLiveLLMService(
        api_key=config.get_api_key(),
        model=config.DEFAULT_VOICE_MODEL,
        system_instruction=system_instruction,
        tools=tools,
    )

    async def handle_tool(params):
        result = execute_tool(store, params.function_name, params.arguments)
        await params.result_callback(result)

    for name in ("list_events", "create_event"):
        llm.register_function(name, handle_tool)

    context = LLMContext(tools=tools)
    aggregator = LLMContextAggregatorPair(context)

    pipeline = Pipeline(
        [
            transport.input(),
            aggregator.user(),
            llm,
            transport.output(),
            aggregator.assistant(),
        ]
    )
    task = PipelineTask(pipeline, params=PipelineParams(allow_interruptions=True))

    @transport.event_handler("on_client_connected")
    async def on_client_connected(transport, ws):
        context.add_message(
            {
                "role": "developer",
                "content": "Greet the caller in one short sentence and ask how you can help with their calendar.",
            }
        )
        await task.queue_frames([LLMRunFrame()])

    @transport.event_handler("on_client_disconnected")
    async def on_client_disconnected(transport, ws):
        await task.cancel()

    await PipelineRunner(handle_sigint=False).run(task)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys

    # Peek for --cekura before the Pipecat runner grabs sys.argv.
    cekura_mode = "--cekura" in sys.argv
    if cekura_mode:
        sys.argv = [a for a in sys.argv if a != "--cekura"]

    if cekura_mode:
        import uvicorn
        from fastapi import FastAPI, WebSocket

        if not config.get_api_key():
            print("⚠️  GOOGLE_API_KEY not set — set it in .env before connecting.")

        app = FastAPI()

        @app.websocket("/ws")
        async def ws_endpoint(websocket: WebSocket):
            await _cekura_ws_handler(websocket)

        print("Cekura WebSocket server → ws://0.0.0.0:7861/ws")
        print("Expose with:  ngrok http 7861")
        print("Then pass:    wss://<ngrok-id>.ngrok.io/ws  as --bot-url in cekura_runner.py")
        uvicorn.run(app, host="0.0.0.0", port=7861)
    else:
        if not config.get_api_key():
            print("⚠️  GOOGLE_API_KEY not set — set it in .env before connecting, or Cal can't talk.")
        from pipecat.runner.run import main
        main()

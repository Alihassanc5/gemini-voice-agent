"""Real-time voice agent: Pipecat + Gemini Live (native audio), talked to in the browser.

Run it (all wheels — no portaudio / compiler needed):

    pip install -e ".[voice]"
    python -m calendar_agent.voice_bot
    # open the printed URL (http://localhost:7860), click Connect, and talk to "Cal"

It uses Pipecat's development runner with a **SmallWebRTC** transport, so audio goes through
the browser instead of a local mic library. The bot wraps the SAME system prompt
(`config.SYSTEM_INSTRUCTION`) and the SAME tool dispatcher (`tools.execute_tool`) as the
text core, so what the eval suite checks is what this voice agent runs.

Prefer a real mic over the browser? Install the `local` extra (`pip install
'pipecat-ai[local]'` + `brew install portaudio`) and swap `create_transport` for a
`LocalAudioTransport`. This module is intentionally NOT imported by the eval suite.
"""

from __future__ import annotations

from . import config
from .calendar_store import CalendarStore
from .tools import execute_tool, pipecat_tools_schema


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


if __name__ == "__main__":
    if not config.get_api_key():
        # The server still starts; Gemini is only contacted once you click Connect.
        print("⚠️  GOOGLE_API_KEY not set — set it in .env before connecting, or Cal can't talk.")
    from pipecat.runner.run import main

    main()

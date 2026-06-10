# Gemini Calendar Voice Agent + Eval Harness

A deliberately simple **Gemini Live voice agent** (it can list and create calendar events)
whose real purpose is to be a **test subject for voice-agent evaluation**. The agent is the
means; the two-layer eval harness is the point.

```
src/calendar_agent/
  config.py          one system prompt + model ids, shared everywhere
  calendar_store.py  static, in-memory calendar (deterministic → reproducible evals)
  tools.py           list_events / create_event — ONE source of truth, two adapters
  core.py            text "brain": send() returns reply + structured tool calls  ← evaluated
  voice_bot.py       Pipecat + Gemini Live native-audio pipeline                 ← shipped
evals/
  deepeval/          Layer 1 — owned, free, runs in CI every PR
  sim_platform/      Layer 2 — commercial voice-native simulation (Coval/Cekura/Hamming)
scripts/run_text_agent.py   chat with the brain in your terminal (no audio)
```

The key design choice: the **text core and the voice bot share the same system prompt and
the same tool dispatcher**. So evals on the cheap, deterministic text core are meaningful
for the audio agent you actually ship.

## Why two layers

| | Layer 1 — DeepEval (this repo) | Layer 2 — Sim platform |
|---|---|---|
| Runs | every commit, free, offline-capable | pre-release / nightly, paid |
| Channel | text core | real audio (phone/WebRTC) |
| Catches | wrong tool/args, task not completed, hallucinated events | latency, barge-in, WER, accents, turn-taking |

Both are driven by the **same scenarios** (`evals/deepeval/scenarios.py`). See
[`evals/sim_platform/README.md`](evals/sim_platform/README.md) for the audio layer.

## Models

| Role | Model | Override |
|---|---|---|
| Text brain / simulated user / judge | `gemini-3.5-flash` | `GEMINI_TEXT_MODEL` |
| Voice (native audio) | `gemini-2.5-flash-native-audio-preview-12-2025` | `GEMINI_VOICE_MODEL` |

## Setup

Use Python 3.12 (best wheel coverage for the eval + voice deps).

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -e ".[eval]"          # core + DeepEval
cp .env.example .env              # then paste your GOOGLE_API_KEY (optional; only live tests need it)
```

## Run the eval suite

```bash
pytest                 # no key in .env  -> offline tests run GREEN, live tests auto-skip
pytest -m "not live"   # force offline-only even when a key is present
pytest                 # key in .env     -> runs everything (offline + live)
```

- **Offline / no key (6 tests):** `test_tool_correctness.py` checks Tool Correctness and
  Argument Correctness against frozen recordings (`recorded_runs.py`) — deterministic, no
  network, no secrets. `live` tests auto-skip (see `conftest.py`).
- **Live / with key (7 tests):** the simulated caller (`simulated_user.py`) actually talks
  to the agent; GEval judges **task completion** and **groundedness** (no invented events).
  Each scenario's conversation is cached (run once, reused across metrics) and transient
  Gemini `503`/`429`s are retried with backoff (`src/calendar_agent/_retry.py`), so the
  suite is stable under load.

## Try the agent

```bash
# text REPL — no audio, prints every tool call (needs GOOGLE_API_KEY):
python scripts/run_text_agent.py

# voice — talk to it in your browser (all wheels, no portaudio/compiler):
pip install -e ".[voice]"
python -m calendar_agent.voice_bot
# open http://localhost:7860, click Connect, and talk to "Cal"
```

The voice bot uses Pipecat's dev runner with a **SmallWebRTC** transport (browser mic), so
there are no native audio libraries to build. Prefer a real mic? Install `pipecat-ai[local]`
(+ `brew install portaudio`) and swap in a `LocalAudioTransport`.

## Where to go next

- Add scenarios in `evals/deepeval/scenarios.py` — both layers pick them up automatically.
- Swap `CalendarStore` for a real Google Calendar client; the agent and evals don't change.
- Wire `pytest` into CI as a merge gate; run Layer 2 nightly against a deployed voice bot.

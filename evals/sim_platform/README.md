# Layer 2 — Commercial voice-native simulation

The DeepEval layer (`evals/deepeval/`) tests the agent's **brain** over text: right tools,
right arguments, task completed, no hallucinated events. What it *cannot* test is the
**voice channel** — what happens when a real caller talks over the agent, has an accent,
calls from a noisy car, or the audio adds 400 ms of latency.

That's the job of a voice-native simulation platform. It places **synthetic phone calls**
to your deployed voice bot, with AI callers driven by personas, and scores the audio
conversation end to end.

```
            Layer 1 (owned, free, every PR)        Layer 2 (commercial, pre-prod / nightly)
            ┌───────────────────────────┐          ┌──────────────────────────────────┐
 scenarios →│ SimulatedUser ⇄ text core │          │ Synthetic AI caller ⇄ voice bot  │
            │ DeepEval metrics (judge)  │          │ (audio: accents, noise, barge-in)│
            └───────────────────────────┘          └──────────────────────────────────┘
              tool/arg correctness, task              + latency p50/p95, WER, interrupt-
              completion, groundedness                  ion handling, turn-taking, DTMF
```

Both layers are driven by the **same scenarios** (`evals/deepeval/scenarios.py`) — persona +
goal + success criteria. You author a test once; Layer 1 runs it in text for free on every
commit, Layer 2 runs it over real audio before release.

## What to evaluate (and why text can't)

| Dimension | Layer 1 (DeepEval) | Layer 2 (sim platform) |
|---|---|---|
| Correct tool + arguments | ✅ deterministic | ✅ (from call recording) |
| Task completion / goal met | ✅ LLM judge | ✅ LLM judge |
| Hallucinated events | ✅ GEval | ✅ |
| **Latency (p50/p95)** | ❌ | ✅ first-class |
| **Barge-in / interruptions** | ❌ | ✅ |
| **WER / transcription under accents + noise** | ❌ | ✅ |
| **Turn-taking & end-of-turn detection** | ❌ | ✅ |
| **Telephony / DTMF / IVR navigation** | ❌ | ✅ |

## How to connect a platform to this agent

The voice bot (`src/calendar_agent/voice_bot.py`) runs on **Pipecat + Gemini Live**. To let
a sim platform call it, expose it over a telephony/WebRTC transport instead of local audio:

1. Swap `LocalAudioTransport` for a phone transport — typically **Daily** (Pipecat-native) or
   **Twilio** via `FastAPIWebsocketTransport`. This gives the bot a dial-in number / SIP URI
   or a websocket endpoint.
2. Point the platform at that number/endpoint and import the scenarios below as test cases.
3. Run the suite pre-release and wire pass/fail into CI as a gate.

## Platform picks (mid-2026)

- **Coval** — engineering/CI-led, "Waymo-style" scenario coverage, free tier, compliance on
  every plan. Good default if you want it to feel like the DeepEval layer but over audio.
- **Cekura** — self-serve **$30/mo** dev tier (lowest-friction to just try), sim + production
  monitoring, replay of real calls.
- **Hamming** — deepest voice-specific methodology (latency percentiles, WER, barge-in as
  first-class), top of the independent *"Testing the Testers"* benchmark; more enterprise.

## Mapping our scenarios → platform test cases

Each `Scenario` becomes one simulated call:

| Scenario | Caller persona | Goal | Pass criteria |
|---|---|---|---|
| `list_today` | busy, terse | hear today's agenda | reads real events; no invented ones; < ~1.5 s response |
| `create_simple` | decisive | book yoga tomorrow 7am | `create_event` fires with right date/time; spoken confirm |
| `create_missing_time` | vague | book dentist, withhold time | agent asks for time before booking (no hallucinated time) |

Add audio-only variants of each (heavy accent, café background noise, caller interrupts
mid-sentence) — those are exactly the cases Layer 1 can't reach.

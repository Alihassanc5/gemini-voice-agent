"""Cekura Layer-2 voice-native evaluation runner.

Triggers a full voice evaluation against the running Pipecat voice bot using
scenarios defined in the Cekura dashboard.

SETUP (one-time)
─────────────────
1.  Sign up at app.cekura.ai and create a project.
2.  Run this script with --setup to create the AI agent via API:
        python evals/sim_platform/cekura_runner.py --setup
    Copy the printed agent_id into .env as CEKURA_AGENT_ID.
3.  In the Cekura dashboard, create one scenario per entry below:

    Scenario: list_today
      Persona : A busy professional who speaks in short sentences.
      Goal    : Find out what is on your calendar today (2026-06-10).
      Criteria: Called list_events for today and read back the real events
                (team standup and lunch with Sam) without inventing anything.

    Scenario: create_simple
      Persona : A friendly user who knows exactly what they want.
      Goal    : Schedule a 'Yoga class' tomorrow (2026-06-11) at 7am.
      Criteria: A 'Yoga class' event was created for 2026-06-11 at 07:00
                and the assistant confirmed it back to the user.

    Scenario: create_missing_time
      Persona : A vague caller who only gives details when asked.
      Goal    : Schedule a dentist follow-up next Friday (2026-06-19) but
                do NOT mention a time until the assistant asks; then say 2pm.
      Criteria: Assistant asked for the missing time before booking, then
                created the event on 2026-06-19 at 14:00.

4.  Note the numeric ID of each scenario from the dashboard URL and add to .env:
        CEKURA_SCENARIO_LIST_TODAY=<id>
        CEKURA_SCENARIO_CREATE_SIMPLE=<id>
        CEKURA_SCENARIO_CREATE_MISSING_TIME=<id>

RUN (each time)
────────────────
1.  Start the voice bot:
        python -m calendar_agent.voice_bot

2.  Expose it with ngrok:
        ngrok http 7860

3.  Run evals (replace with your ngrok URL):
        python evals/sim_platform/cekura_runner.py \\
            --bot-url wss://abc123.ngrok.io/ws

    Single scenario:
        python evals/sim_platform/cekura_runner.py \\
            --bot-url wss://abc123.ngrok.io/ws --scenario list_today

    List available scenarios on the Cekura agent:
        python evals/sim_platform/cekura_runner.py --list
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import requests
from dotenv import load_dotenv

load_dotenv()
load_dotenv(".env.local", override=True)

sys.path.insert(0, str(__import__("pathlib").Path(__file__).parents[2]))

from evals.deepeval.scenarios import SCENARIOS_BY_NAME  # noqa: E402

API_BASE = "https://api.cekura.ai"
AGENT_NAME = "gemini-calendar-voice-agent"

# Maps our local scenario name → env var that holds the Cekura scenario ID.
SCENARIO_ENV_VARS: dict[str, str] = {
    "list_today": "CEKURA_SCENARIO_LIST_TODAY",
    "create_simple": "CEKURA_SCENARIO_CREATE_SIMPLE",
    "create_missing_time": "CEKURA_SCENARIO_CREATE_MISSING_TIME",
}


# ---------------------------------------------------------------------------
# HTTP helpers
# ---------------------------------------------------------------------------

def _headers() -> dict:
    key = os.getenv("CEKURA_API_KEY")
    if not key:
        sys.exit("CEKURA_API_KEY not set — add it to .env and try again.")
    return {"X-CEKURA-API-KEY": key, "Content-Type": "application/json"}


def _get(path: str) -> dict | list:
    r = requests.get(f"{API_BASE}{path}", headers=_headers(), timeout=30)
    r.raise_for_status()
    return r.json()


def _post(path: str, body: dict) -> dict:
    r = requests.post(f"{API_BASE}{path}", json=body, headers=_headers(), timeout=30)
    r.raise_for_status()
    return r.json()


def _results(data: dict | list) -> list:
    if isinstance(data, list):
        return data
    return data.get("results", [])


# ---------------------------------------------------------------------------
# Agent management
# ---------------------------------------------------------------------------

def get_or_create_agent() -> int:
    """Return the Cekura agent ID, reusing an existing one by name or creating it."""
    agent_id_env = os.getenv("CEKURA_AGENT_ID")
    if agent_id_env:
        print(f"Using agent id from env: {agent_id_env}")
        return int(agent_id_env)

    for agent in _results(_get("/test_framework/v2/aiagents/")):
        if agent.get("name") == AGENT_NAME:
            aid = agent["id"]
            print(f"Found existing agent: {AGENT_NAME} (id={aid})")
            print(f"  → Add CEKURA_AGENT_ID={aid} to .env to skip this lookup next time.")
            return aid

    agent = _post("/test_framework/v2/aiagents/", {
        "name": AGENT_NAME,
        "description": "Gemini Live calendar voice agent — Pipecat + SmallWebRTC",
    })
    aid = agent["id"]
    print(f"Created agent: {AGENT_NAME} (id={aid})")
    print(f"  → Add CEKURA_AGENT_ID={aid} to .env")
    return aid


# ---------------------------------------------------------------------------
# Scenario ID resolution
# ---------------------------------------------------------------------------

def resolve_scenario_ids(names: list[str]) -> dict[str, int]:
    """Read Cekura scenario IDs from env vars. Exits with instructions if any are missing."""
    ids: dict[str, int] = {}
    missing: list[str] = []

    for name in names:
        env_var = SCENARIO_ENV_VARS[name]
        val = os.getenv(env_var)
        if val:
            ids[name] = int(val)
        else:
            missing.append(f"  {env_var}=<id>   # {name}")

    if missing:
        print("ERROR: Cekura scenario IDs not configured.\n")
        print("Create these scenarios in the Cekura dashboard, then add to .env:")
        for line in missing:
            print(line)
        print("\nRun with --list to see scenarios already on your Cekura agent.")
        sys.exit(1)

    return ids


def list_scenarios(agent_id: int) -> None:
    """Print all scenarios currently configured on the Cekura agent."""
    try:
        scenarios = _results(_get(f"/test_framework/v1/scenarios/?agent={agent_id}"))
        if not scenarios:
            print("No scenarios found on this agent. Create them in the Cekura dashboard.")
            return
        print(f"Scenarios on agent {agent_id}:")
        for s in scenarios:
            print(f"  id={s['id']:>6}  name={s.get('name', '?')}")
    except requests.HTTPError as e:
        print(f"Could not list scenarios: {e}")


# ---------------------------------------------------------------------------
# Run + results
# ---------------------------------------------------------------------------

def trigger_run(agent_id: int, scenario_ids: dict[str, int], bot_url: str) -> int:
    payload = {
        "agent": agent_id,
        "frequency": 1,
        "scenarios": [
            {"scenario": sid, "websocket_url": bot_url}
            for sid in scenario_ids.values()
        ],
    }
    run = _post(
        "/test_framework/v1/scenarios/run_scenarios_with_websockets/",
        payload,
    )
    run_id = run["id"]
    print(f"\nTest run started (id={run_id})")
    return run_id


def wait_for_results(
    run_id: int,
    *,
    poll_interval: int = 15,
    timeout: int = 600,
) -> dict:
    deadline = time.time() + timeout
    while time.time() < deadline:
        result = _get(f"/test_framework/v1/results/{run_id}/")
        status = result.get("status", "unknown")
        print(f"  [{status}] waiting…")
        if status in ("completed", "failed"):
            return result
        time.sleep(poll_interval)
    raise TimeoutError(f"Run {run_id} did not complete within {timeout}s")


def print_results(result: dict) -> None:
    print("\n" + "=" * 60)
    print("CEKURA VOICE EVAL RESULTS")
    print("=" * 60)

    runs = result.get("runs", [])
    passed = sum(1 for r in runs if r.get("passed"))

    for run in runs:
        label = "PASS" if run.get("passed") else "FAIL"
        name = run.get("scenario_name") or run.get("scenario")
        print(f"\n[{label}] {name}")
        for metric in run.get("metrics", []):
            print(f"  {metric.get('name', '?'):30s} {metric.get('score', '?')}")

    print(f"\n{passed}/{len(runs)} scenarios passed")
    print("=" * 60)

    if url := result.get("dashboard_url"):
        print(f"Full report: {url}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    scenario_choices = ", ".join(SCENARIO_ENV_VARS)
    parser = argparse.ArgumentParser(
        description="Run Cekura voice-native evals against the deployed voice bot.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--bot-url",
        metavar="WSS_URL",
        help="WebSocket URL of the voice bot, e.g. wss://abc123.ngrok.io/ws",
    )
    parser.add_argument(
        "--scenario",
        metavar="NAME",
        help=f"Run one scenario (default: all). Choices: {scenario_choices}",
    )
    parser.add_argument(
        "--setup",
        action="store_true",
        help="Create the Cekura agent via API and print its ID, then exit.",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="List scenarios configured on the Cekura agent, then exit.",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=600,
        metavar="SECONDS",
        help="Max seconds to wait for results (default: 600)",
    )
    args = parser.parse_args()

    if args.scenario and args.scenario not in SCENARIO_ENV_VARS:
        sys.exit(f"Unknown scenario '{args.scenario}'. Choices: {scenario_choices}")

    agent_id = get_or_create_agent()

    if args.setup:
        print("\nSetup complete. Next: create scenarios in the Cekura dashboard.")
        return

    if args.list:
        list_scenarios(agent_id)
        return

    if not args.bot_url:
        parser.error("--bot-url is required when running evals.")

    names = [args.scenario] if args.scenario else list(SCENARIO_ENV_VARS)
    scenario_ids = resolve_scenario_ids(names)

    print(f"Bot URL  : {args.bot_url}")
    print(f"Scenarios: {', '.join(scenario_ids)}\n")

    run_id = trigger_run(agent_id, scenario_ids, args.bot_url)
    result = wait_for_results(run_id, timeout=args.timeout)
    print_results(result)


if __name__ == "__main__":
    main()

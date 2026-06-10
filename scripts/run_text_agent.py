"""Chat with the calendar agent's text brain — no audio, no voice deps.

    python scripts/run_text_agent.py

Useful for eyeballing tool calls before you wire up the mic or run the evals.
Needs GOOGLE_API_KEY (in your environment or .env).
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from calendar_agent import CalendarAgent, config  # noqa: E402


def main() -> None:
    if not config.get_api_key():
        raise SystemExit("Set GOOGLE_API_KEY in your environment or .env first.")

    # Fixed reference date so 'tomorrow' lines up with the seeded demo events.
    agent = CalendarAgent(reference_date="2026-06-10")
    print("Cal (text mode). Try: \"what's on my calendar today?\"  (Ctrl+C / 'quit' to exit)\n")

    while True:
        try:
            user = input("you > ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if user.lower() in {"quit", "exit"}:
            break
        if not user:
            continue

        result = agent.send(user)
        for call in result.tool_calls:
            print(f"  · tool: {call.name}({call.args}) -> {call.result}")
        print(f"cal > {result.reply}\n")


if __name__ == "__main__":
    main()

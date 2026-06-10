"""Tool definitions — one source of truth, two consumers.

``TOOL_SPECS`` is plain JSON-Schema-ish data. From it we derive:
  * ``google_tool()``          -> ``google.genai.types.Tool`` for the text core.
  * ``pipecat_tools_schema()`` -> Pipecat ``ToolsSchema`` for the voice bot.

This guarantees the text agent we evaluate and the voice agent we ship expose the
exact same tools. ``execute_tool`` is the shared dispatcher both call.
"""

from __future__ import annotations

from typing import Any

from .calendar_store import CalendarStore

# --- Single source of truth -------------------------------------------------

TOOL_SPECS: list[dict[str, Any]] = [
    {
        "name": "list_events",
        "description": (
            "List calendar events, optionally filtered by a single day or an inclusive "
            "date range. Returns events sorted by date then start time."
        ),
        "properties": {
            "date": {"type": "string", "description": "Single day to list, ISO YYYY-MM-DD."},
            "start_date": {"type": "string", "description": "Inclusive range start, ISO YYYY-MM-DD."},
            "end_date": {"type": "string", "description": "Inclusive range end, ISO YYYY-MM-DD."},
        },
        "required": [],
    },
    {
        "name": "create_event",
        "description": "Create a new calendar event. Requires a title, date, and start time.",
        "properties": {
            "title": {"type": "string", "description": "Short event title."},
            "date": {"type": "string", "description": "Event date, ISO YYYY-MM-DD."},
            "start_time": {"type": "string", "description": "Start time, 24h HH:MM."},
            "end_time": {"type": "string", "description": "Optional end time, 24h HH:MM."},
            "location": {"type": "string", "description": "Optional location."},
            "attendees": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Optional list of attendee names or emails.",
            },
        },
        "required": ["title", "date", "start_time"],
    },
]

TOOL_NAMES = [spec["name"] for spec in TOOL_SPECS]


# --- google-genai adapter ---------------------------------------------------

def _to_genai_schema(prop: dict[str, Any]):
    from google.genai import types

    type_map = {
        "string": types.Type.STRING,
        "array": types.Type.ARRAY,
        "object": types.Type.OBJECT,
        "integer": types.Type.INTEGER,
        "number": types.Type.NUMBER,
        "boolean": types.Type.BOOLEAN,
    }
    schema = types.Schema(
        type=type_map[prop["type"]],
        description=prop.get("description"),
    )
    if prop["type"] == "array":
        schema.items = _to_genai_schema(prop["items"])
    return schema


def google_tool():
    """Build a ``google.genai.types.Tool`` from TOOL_SPECS (imported lazily)."""
    from google.genai import types

    declarations = [
        types.FunctionDeclaration(
            name=spec["name"],
            description=spec["description"],
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={k: _to_genai_schema(v) for k, v in spec["properties"].items()},
                required=spec["required"] or None,
            ),
        )
        for spec in TOOL_SPECS
    ]
    return types.Tool(function_declarations=declarations)


# --- Pipecat adapter --------------------------------------------------------

def pipecat_tools_schema():
    """Build a Pipecat ``ToolsSchema`` from TOOL_SPECS (imported lazily)."""
    from pipecat.adapters.schemas.function_schema import FunctionSchema
    from pipecat.adapters.schemas.tools_schema import ToolsSchema

    functions = [
        FunctionSchema(
            name=spec["name"],
            description=spec["description"],
            properties=spec["properties"],
            required=spec["required"],
        )
        for spec in TOOL_SPECS
    ]
    return ToolsSchema(standard_tools=functions)


# --- Shared dispatcher ------------------------------------------------------

def execute_tool(store: CalendarStore, name: str, args: dict[str, Any]) -> dict[str, Any]:
    """Run a tool call against the store and return a JSON-serializable result."""
    args = args or {}
    if name == "list_events":
        events = store.list_events(
            date=args.get("date"),
            start_date=args.get("start_date"),
            end_date=args.get("end_date"),
        )
        return {"events": [e.to_dict() for e in events], "count": len(events)}

    if name == "create_event":
        missing = [f for f in ("title", "date", "start_time") if not args.get(f)]
        if missing:
            return {"error": f"missing required field(s): {', '.join(missing)}"}
        event = store.create_event(
            title=args["title"],
            date=args["date"],
            start_time=args["start_time"],
            end_time=args.get("end_time"),
            location=args.get("location"),
            attendees=args.get("attendees"),
        )
        return {"status": "created", "event": event.to_dict()}

    return {"error": f"unknown tool: {name}"}

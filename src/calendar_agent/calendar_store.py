"""A static, in-memory calendar.

Deterministic on purpose: the same seed data every run means evals are reproducible.
Swap this class for a real Google Calendar client later without touching the agent.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field


@dataclass
class Event:
    id: str
    title: str
    date: str  # ISO date, YYYY-MM-DD
    start_time: str  # 24h, HH:MM
    end_time: str | None = None
    location: str | None = None
    attendees: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def default_seed_events() -> list[Event]:
    """A few events around 2026-06-10 so list_events has something to return."""
    return [
        Event("evt-001", "Team standup", "2026-06-10", "09:30", "09:45", "Zoom"),
        Event("evt-002", "Lunch with Sam", "2026-06-10", "12:30", "13:30", "Cafe Roma"),
        Event("evt-003", "Dentist appointment", "2026-06-12", "15:00", "16:00", "Downtown Dental"),
    ]


def _id_num(event_id: str) -> int:
    try:
        return int(event_id.rsplit("-", 1)[-1])
    except ValueError:
        return 0


class CalendarStore:
    """In-memory calendar with just the two operations the agent needs."""

    def __init__(self, seed_events: list[Event] | None = None):
        events = default_seed_events() if seed_events is None else seed_events
        self._events: dict[str, Event] = {e.id: e for e in events}
        self._counter = max((_id_num(e.id) for e in events), default=0)

    def list_events(
        self,
        date: str | None = None,
        start_date: str | None = None,
        end_date: str | None = None,
    ) -> list[Event]:
        """Return events, optionally filtered by an exact date or an inclusive range."""
        events = list(self._events.values())
        if date is not None:
            events = [e for e in events if e.date == date]
        if start_date is not None:
            events = [e for e in events if e.date >= start_date]
        if end_date is not None:
            events = [e for e in events if e.date <= end_date]
        return sorted(events, key=lambda e: (e.date, e.start_time))

    def create_event(
        self,
        title: str,
        date: str,
        start_time: str,
        end_time: str | None = None,
        location: str | None = None,
        attendees: list[str] | None = None,
    ) -> Event:
        self._counter += 1
        event = Event(
            id=f"evt-{self._counter:03d}",
            title=title,
            date=date,
            start_time=start_time,
            end_time=end_time,
            location=location,
            attendees=list(attendees) if attendees else [],
        )
        self._events[event.id] = event
        return event

"""In-memory map (dict) store for chatbot conversation state and history."""

from typing import Any


class ConversationMemoryMap:
    """Stores per-session conversation history and Gemini interaction IDs in a dict map."""

    def __init__(self) -> None:
        self._store: dict[str, dict[str, Any]] = {}

    def get_or_create(self, session_id: str) -> dict[str, Any]:
        """Return the session entry, creating it if absent."""
        if session_id not in self._store:
            self._store[session_id] = {
                "previous_interaction_id": None,
                "messages": [],
            }
        return self._store[session_id]

    def get_previous_interaction_id(self, session_id: str) -> str | None:
        """Return the last Gemini interaction ID for a session, or None."""
        return self.get_or_create(session_id)["previous_interaction_id"]

    def record_turn(
        self,
        session_id: str,
        user_message: str,
        bot_reply: str,
        interaction_id: str | None,
    ) -> None:
        """Save a user/bot turn and update the session's previous_interaction_id."""
        session = self.get_or_create(session_id)
        session["previous_interaction_id"] = interaction_id
        session["messages"].append({"role": "user", "text": user_message})
        session["messages"].append({"role": "assistant", "text": bot_reply})

    def clear_session(self, session_id: str) -> bool:
        """Remove a session from the map. Returns True if it existed."""
        return self._store.pop(session_id, None) is not None

    def snapshot(self) -> dict[str, dict[str, Any]]:
        """Return a shallow snapshot of all sessions in the memory map."""
        return {
            sid: {
                "previous_interaction_id": data["previous_interaction_id"],
                "turn_count": len(data["messages"]) // 2,
                "messages": list(data["messages"]),
            }
            for sid, data in self._store.items()
        }

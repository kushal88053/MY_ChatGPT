"""Conversation memory store: Supabase, Firebase Firestore, or in-memory dict map."""

import json
import os
from typing import Any

from dotenv import load_dotenv

load_dotenv()


def _init_supabase():
    """Initialize Supabase client if SUPABASE_URL and a Supabase key are configured."""
    url = os.getenv("SUPABASE_URL")
    key = (
        os.getenv("SUPABASE_KEY")
        or os.getenv("SUPABASE_SERVICE_ROLE_KEY")
        or os.getenv("SUPABASE_PUBLISHABLE_KEY")
        or os.getenv("SUPABASE_ANON_KEY")
    )
    if not url or not key:
        return None

    from supabase import create_client

    return create_client(url, key)


def _init_firestore():
    """Initialize Firestore client if Firebase credentials are configured."""
    cred_json = os.getenv("FIREBASE_CREDENTIALS_JSON")
    cred_path = os.getenv("FIREBASE_CREDENTIALS_PATH") or os.getenv("GOOGLE_APPLICATION_CREDENTIALS")
    if not cred_json and not cred_path:
        return None

    import firebase_admin
    from firebase_admin import credentials, firestore

    if not firebase_admin._apps:
        if cred_json:
            cred = credentials.Certificate(json.loads(cred_json))
        else:
            cred = credentials.Certificate(cred_path)
        firebase_admin.initialize_app(cred)

    return firestore.client()


class ConversationMemoryMap:
    """Stores per-session history and Gemini interaction IDs in Supabase, Firestore, or a dict map."""

    def __init__(self, table_name: str = "chat_sessions") -> None:
        self._store: dict[str, dict[str, Any]] = {}
        self._table_name = table_name
        self._supabase = _init_supabase()
        self._db = None if self._supabase is not None else _init_firestore()
        self._fallback_reason: str | None = None

    def _handle_supabase_error(self, exc: Exception) -> None:
        """Disable Supabase and fall back to in-memory map if the table is missing."""
        msg = str(exc)
        if "PGRST205" in msg or "chat_sessions" in msg:
            self._fallback_reason = "supabase table 'chat_sessions' missing; using in-memory-map"
            self._supabase = None
            return
        raise exc

    @property
    def backend_name(self) -> str:
        """Return active storage backend name."""
        if self._supabase is not None:
            return "supabase"
        if self._db is not None:
            return "firestore"
        if self._fallback_reason:
            return f"in-memory-map ({self._fallback_reason})"
        return "in-memory-map"

    def get_or_create(self, session_id: str) -> dict[str, Any]:
        """Return the session entry from the active backend, creating if absent."""
        if self._supabase is not None:
            try:
                res = (
                    self._supabase.table(self._table_name)
                    .select("previous_interaction_id, messages")
                    .eq("session_id", session_id)
                    .limit(1)
                    .execute()
                )
                if res.data:
                    row = res.data[0]
                    entry = {
                        "previous_interaction_id": row.get("previous_interaction_id"),
                        "messages": list(row.get("messages") or []),
                    }
                else:
                    entry = {"previous_interaction_id": None, "messages": []}
                self._store[session_id] = entry
                return entry
            except Exception as exc:
                self._handle_supabase_error(exc)

        if self._db is not None:
            doc = self._db.collection(self._table_name).document(session_id).get()
            if doc.exists:
                data = doc.to_dict() or {}
                entry = {
                    "previous_interaction_id": data.get("previous_interaction_id"),
                    "messages": list(data.get("messages", [])),
                }
            else:
                entry = {"previous_interaction_id": None, "messages": []}
            self._store[session_id] = entry
            return entry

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
        """Save a user/bot turn and update previous_interaction_id."""
        session = self.get_or_create(session_id)
        session["previous_interaction_id"] = interaction_id
        session["messages"].append({"role": "user", "text": user_message})
        session["messages"].append({"role": "assistant", "text": bot_reply})

        if self._supabase is not None:
            try:
                self._supabase.table(self._table_name).upsert(
                    {
                        "session_id": session_id,
                        "previous_interaction_id": interaction_id,
                        "messages": session["messages"],
                    }
                ).execute()
            except Exception as exc:
                self._handle_supabase_error(exc)
        elif self._db is not None:
            self._db.collection(self._table_name).document(session_id).set(session)

    def clear_session(self, session_id: str) -> bool:
        """Remove a session from the active backend."""
        existed = self._store.pop(session_id, None) is not None
        if self._supabase is not None:
            try:
                res = (
                    self._supabase.table(self._table_name)
                    .delete()
                    .eq("session_id", session_id)
                    .execute()
                )
                if res.data:
                    existed = True
            except Exception as exc:
                self._handle_supabase_error(exc)
        elif self._db is not None:
            ref = self._db.collection(self._table_name).document(session_id)
            if ref.get().exists:
                ref.delete()
                existed = True
        return existed

    def snapshot(self) -> dict[str, dict[str, Any]]:
        """Return a snapshot of all sessions."""
        if self._supabase is not None:
            try:
                res = (
                    self._supabase.table(self._table_name)
                    .select("session_id, previous_interaction_id, messages")
                    .execute()
                )
                result: dict[str, dict[str, Any]] = {}
                for row in res.data or []:
                    msgs = list(row.get("messages") or [])
                    result[row["session_id"]] = {
                        "previous_interaction_id": row.get("previous_interaction_id"),
                        "turn_count": len(msgs) // 2,
                        "messages": msgs,
                    }
                return result
            except Exception as exc:
                self._handle_supabase_error(exc)

        if self._db is not None:
            docs = self._db.collection(self._table_name).stream()
            result = {}
            for doc in docs:
                data = doc.to_dict() or {}
                msgs = list(data.get("messages", []))
                result[doc.id] = {
                    "previous_interaction_id": data.get("previous_interaction_id"),
                    "turn_count": len(msgs) // 2,
                    "messages": msgs,
                }
            return result

        return {
            sid: {
                "previous_interaction_id": data["previous_interaction_id"],
                "turn_count": len(data["messages"]) // 2,
                "messages": list(data["messages"]),
            }
            for sid, data in self._store.items()
        }

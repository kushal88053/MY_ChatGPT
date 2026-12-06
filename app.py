"""FastAPI backend for the Gemini chatbot with in-memory map state."""

from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from gemini_client import generate_reply
from memory_map import ConversationMemoryMap

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"

app = FastAPI(title="My Custom Chatbot", version="1.0.0")
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

memory_map = ConversationMemoryMap()


class ChatRequest(BaseModel):
    session_id: str = Field(default="default", min_length=1, max_length=64)
    message: str = Field(..., min_length=1, max_length=8000)


class ResetRequest(BaseModel):
    session_id: str = Field(default="default", min_length=1, max_length=64)


@app.get("/")
def serve_ui() -> FileResponse:
    """Serve the dummy chatbot UI page."""
    return FileResponse(STATIC_DIR / "index.html")


@app.post("/api/chat")
def chat(req: ChatRequest) -> dict:
    """Call Gemini using the session's previous interaction ID from the memory map."""
    try:
        session = memory_map.get_or_create(req.session_id)
        prev_id = session["previous_interaction_id"]
        history = session["messages"]
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Memory store error: {exc}") from exc

    try:
        reply, interaction_id = generate_reply(
            message=req.message,
            previous_interaction_id=prev_id,
            history=history,
        )
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Gemini API error: {exc}") from exc

    try:
        memory_map.record_turn(
            session_id=req.session_id,
            user_message=req.message,
            bot_reply=reply,
            interaction_id=interaction_id,
        )
        session = memory_map.get_or_create(req.session_id)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Memory store error: {exc}") from exc

    return {
        "session_id": req.session_id,
        "reply": reply,
        "interaction_id": interaction_id,
        "messages": session["messages"],
    }


@app.get("/api/memory")
def get_memory() -> dict:
    """Inspect the session memory store (Firestore or in-memory map)."""
    try:
        sessions = memory_map.snapshot()
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Memory store error: {exc}") from exc
    return {
        "backend": memory_map.backend_name,
        "sessions": sessions,
    }


@app.post("/api/reset")
def reset_session(req: ResetRequest) -> dict:
    """Clear a session from the in-memory map."""
    try:
        removed = memory_map.clear_session(req.session_id)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Memory store error: {exc}") from exc
    return {"session_id": req.session_id, "cleared": removed}

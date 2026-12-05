"""Gemini API client wrapper using the google-genai Interactions API."""

import os
from dotenv import load_dotenv
from google import genai

load_dotenv()

DEFAULT_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")
SYSTEM_INSTRUCTION = (
    "You are a helpful, concise chatbot assistant. "
    "Answer clearly and remember context from earlier in the conversation."
)


def _create_client() -> genai.Client:
    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if api_key:
        return genai.Client(api_key=api_key)
    return genai.Client()


_client: genai.Client | None = None


def get_client() -> genai.Client:
    """Return a lazily initialized Gemini client."""
    global _client
    if _client is None:
        _client = _create_client()
    return _client


def generate_reply(
    message: str,
    previous_interaction_id: str | None = None,
    model: str = DEFAULT_MODEL,
) -> tuple[str, str | None]:
    """Send a message to Gemini and return (reply_text, interaction_id)."""
    client = get_client()
    kwargs: dict = {
        "model": model,
        "input": message,
        "system_instruction": SYSTEM_INSTRUCTION,
    }
    if previous_interaction_id:
        kwargs["previous_interaction_id"] = previous_interaction_id

    interaction = client.interactions.create(**kwargs)
    reply_text = interaction.output_text or "(No response text returned)"
    return reply_text, interaction.id

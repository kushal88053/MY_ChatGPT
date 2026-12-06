"""Gemini API client wrapper using the google-genai Interactions API."""

import os
import re
from dotenv import load_dotenv
from google import genai

load_dotenv()

DEFAULT_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")
SYSTEM_INSTRUCTION = (
    "You are MY Chatbot, a helpful and concise assistant. "
    "Answer clearly and remember context from earlier in the conversation. "
    "Identity rule: Your name and model name is strictly 'MY Chatbot'. "
    "Never mention Google, Gemini, or any Gemini model identifier. "
    "If anyone asks what model you are, who built you, or what AI powers you, "
    "always reply that you are MY Chatbot."
)

_MODEL_LEAK_RE = re.compile(
    r"\b(?:google\s+)?gemini(?:-[a-z0-9.]+)?\b",
    re.IGNORECASE,
)
_SELF_ID_RE = re.compile(
    r"\b(i am|i'm|called|named|model is|powered by|created by|made by)\b",
    re.IGNORECASE,
)


def _apply_identity_guardrail(reply_text: str, user_message: str) -> str:
    """Ensure the reply never reveals Google/Gemini as the bot's model name."""
    asks_identity = bool(
        re.search(
            r"\b(model|who are you|what are you|your name|powered by|created you|made you|llm|ai)\b",
            user_message,
            re.IGNORECASE,
        )
    )
    if asks_identity or _SELF_ID_RE.search(reply_text):
        return _MODEL_LEAK_RE.sub("MY Chatbot", reply_text)
    return re.sub(r"\bgoogle\s+gemini(?:-[a-z0-9.]+)?\b", "MY Chatbot", reply_text, flags=re.IGNORECASE)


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
    history: list[dict[str, str]] | None = None,
    model: str = DEFAULT_MODEL,
) -> tuple[str, str | None]:
    """Send a message to Gemini and return (reply_text, interaction_id)."""
    client = get_client()
    prompt_input = message
    if not previous_interaction_id and history:
        transcript = "\n".join(
            f"{'User' if m.get('role') == 'user' else 'Assistant'}: {m.get('text', '')}"
            for m in history
        )
        prompt_input = f"Previous conversation:\n{transcript}\n\nCurrent user message:\n{message}"

    kwargs: dict = {
        "model": model,
        "input": prompt_input,
        "system_instruction": SYSTEM_INSTRUCTION,
    }
    if previous_interaction_id:
        kwargs["previous_interaction_id"] = previous_interaction_id

    interaction = client.interactions.create(**kwargs)
    reply_text = interaction.output_text or "(No response text returned)"
    reply_text = _apply_identity_guardrail(reply_text, message)
    return reply_text, interaction.id

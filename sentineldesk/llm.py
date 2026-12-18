"""Single wrapper for all Gemini calls. Tries each model in turn; returns None if all fail."""
import json
import os

from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()
_primary = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
_backups = os.getenv("GEMINI_FALLBACKS", "gemini-2.5-flash-lite,gemini-2.5-flash").split(",")
MODELS = list(dict.fromkeys([_primary] + [m.strip() for m in _backups if m.strip()]))
_client = None


def _get_client():
    global _client
    if _client is None and os.getenv("GEMINI_API_KEY"):
        _client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"),
                               http_options=types.HttpOptions(timeout=15_000))
    return _client


def generate_json(system, prompt, schema):
    client = _get_client()
    if client is None:
        return None
    for model in MODELS:   # overloaded (503), rate-limited (429) or timed out: try the next model
        try:
            response = client.models.generate_content(
                model=model, contents=prompt,
                config=types.GenerateContentConfig(
                    system_instruction=system, temperature=0.2,
                    response_mime_type="application/json", response_schema=schema))
            return json.loads(response.text)
        except Exception as err:
            print(f"[llm] {model} failed: {str(err)[:100]}")
    return None

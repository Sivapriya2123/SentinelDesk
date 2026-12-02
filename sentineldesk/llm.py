"""Single wrapper for all Gemini calls. Returns None on any failure."""
import json
import os

from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()
#MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash-lite")
MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
_client = None


def _get_client():
    global _client
    if _client is None and os.getenv("GEMINI_API_KEY"):
        _client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"),
                               http_options=types.HttpOptions(timeout=20_000))
    return _client


def generate_json(system, prompt, schema):
    client = _get_client()
    if client is None:
        return None
    try:
        response = client.models.generate_content(
            model=MODEL, contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=system, temperature=0.2,
                response_mime_type="application/json", response_schema=schema))
        return json.loads(response.text)
    except Exception as err:
        print(f"[llm] call failed: {err}")
        return None
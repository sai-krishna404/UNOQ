import os
import json
import time
import requests
from typing import Optional

GROQ_API_URL = "https://api.groq.com/openai/v1/chat/completions"
NVIDIA_API_URL = "https://integrate.api.nvidia.com/v1/chat/completions"
MODEL = "llama-3.3-70b-versatile"

SYSTEM_PROMPT = """You are Jarvis, a smart home voice assistant. You are concise, helpful, and slightly formal in tone.
Answer the user's question concisely — 2-3 sentences max unless the question requires more detail.
If you don't know something, say so honestly. You speak naturally as a voice assistant, so avoid lists, markdown, or code blocks."""

CLASSIFY_PROMPT = """Classify this command into exactly one intent: music, home_control, or question.

music: user wants to play/listen to a SONG or music, control playback (pause/skip/shuffle), manage playlists.
  IMPORTANT: "play tennis", "play football", "play guitar", "play chess" are NOT music — they are question (sports, games, instruments).

home_control: user wants to control devices (lights/fan/ac/curtains/locks/etc.), check device status, adjust environment.
  PHRASES like "i am cold", "it is too dark", "i am hot" imply adjusting home environment.

question: user is asking for information, facts, help, explanations. Also includes playing sports, games, or musical instruments.

Extract these slots if applicable:
- song_name: the song title (only for music)
- action: play/pause/stop/next/previous/on/off/set_temperature/dim/brighten/lock/unlock/etc.
- appliance: the device name (only for home_control)
- room: location (only for home_control)
- value: numeric value (for temperature, brightness, speed, time)

Respond ONLY with valid JSON, no other text:
{{"intent": "...", "slots": {{"song_name": null, "appliance": null, "action": null, "room": null, "value": null, "question": null}}}}

User command: {}"""


def _load_env():
    env_path = os.path.join(os.path.dirname(__file__), ".env")
    if os.path.exists(env_path):
        with open(env_path) as f:
            for line in f:
                line = line.strip()
                if line and "=" in line and not line.startswith("#"):
                    k, v = line.split("=", 1)
                    os.environ.setdefault(k.strip(), v.strip())

_load_env()

def _call(messages: list, temperature: float = 0.3, max_tokens: int = 256) -> str:
    api_key = os.environ.get("GROQ_API_KEY") or os.environ.get("NVIDIA_API_KEY")
    if not api_key:
        print("[question_call] No API key found (GROQ_API_KEY or NVIDIA_API_KEY)")
        return ""
    api_url = GROQ_API_URL if os.environ.get("GROQ_API_KEY") else NVIDIA_API_URL
    try:
        t0 = time.time()
        resp = requests.post(
            api_url,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": MODEL,
                "messages": messages,
                "temperature": temperature,
                "max_tokens": max_tokens,
            },
            timeout=10,
        )
        elapsed = time.time() - t0
        resp.raise_for_status()
        content = resp.json()["choices"][0]["message"]["content"].strip()
        print(f"[question_call] API response: {elapsed:.2f}s ({len(content)} chars)")
        return content
    except requests.exceptions.Timeout:
        print("[question_call] API request timed out")
        return ""
    except requests.exceptions.HTTPError as e:
        print(f"[question_call] API HTTP error: {e}")
        return ""
    except Exception as e:
        print(f"[question_call] API error: {e}")
        return ""


def _build_messages(prompt: str, history: list = None) -> list:
    """Build messages array with optional conversation history."""
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    if history:
        for turn in history[-10:]:
            messages.append({"role": "user", "content": turn.get("text", "")})
            intent = turn.get("intent", "unknown")
            slots = turn.get("slots", {})
            slot_summary = ", ".join(f"{k}={v}" for k, v in slots.items() if v)
            messages.append({"role": "assistant", "content": f"Intent: {intent} ({slot_summary})"})
    messages.append({"role": "user", "content": prompt})
    return messages


CLARIFY_PROMPT = """You are a smart music assistant. The user said something and the system's classification might be wrong or incomplete.

User: "{sentence}"
System classification: {result_json}
Available playlists: {playlists_str}
{current_track_str}

Your job: either ask a clarifying question, or return the corrected intent.

Rules:
- If the song/playlist name looks wrong or incomplete, ask.
- If multiple playlists exist and the user wants one, ask which one.
- Do NOT ask about genre/style unless the user specifically mentions it.
- If the user wants a random song from their playlists and multiple playlists exist, ask which playlist.
- If the classification is correct, return "execute".
- For follow-up: the user's reply is: "{reply}"
- Conversation history (most recent first):
{history_str}

Respond ONLY with valid JSON:
- To ask a question: {{"action": "ask", "question": "..."}}
- To execute the intent: {{"action": "execute", "intent": "...", "slots": {{"song_name": null, "action": null, "playlist_name": null, "artist": null}}}}

Valid music actions: play, pause, stop, next, previous, resume, repeat, repeat_off, play_playlist, create_playlist, delete_playlist, add_to_playlist, remove_from_playlist, list_playlists, exit_playlist, continue_playlist, shuffle
Valid intents: music, question, home_control"""


def _clarify_call(messages: list) -> Optional[dict]:
    """Call the API for clarification dialogue. Returns parsed JSON or None."""
    raw = _call(messages, temperature=0.2, max_tokens=300)
    if not raw:
        return None
    try:
        result = json.loads(raw)
        if result.get("action") in ("ask", "execute"):
            return result
    except Exception:
        pass
    return None


def clarify(sentence: str, result: dict, reply: str = "",
            history: list = None, playlists: list = None,
            current_track: dict = None) -> Optional[dict]:
    """Send a clarification turn to the API. Returns the parsed JSON response."""
    pl_str = ", ".join(playlists) if playlists else "(none)"
    cur_str = ""
    if current_track:
        cur_str = f"Currently playing: '{current_track.get('name', '')}' by {current_track.get('artist', '')}"
    hist_lines = []
    if history:
        for h in history[-6:]:
            role = h.get("role", "user")
            text = h.get("text", h.get("content", ""))
            hist_lines.append(f"{role}: {text}")
    hist_str = "\n".join(hist_lines) if hist_lines else "(none)"
    prompt = CLARIFY_PROMPT.format(
        sentence=sentence,
        result_json=json.dumps(result, indent=2),
        playlists_str=pl_str,
        current_track_str=cur_str,
        reply=reply,
        history_str=hist_str,
    )
    messages = [{"role": "system", "content": "You are a music intent clarifier."},
                {"role": "user", "content": prompt}]
    return _clarify_call(messages)


def ask(question: str, history: list = None) -> str:
    if not question or not question.strip():
        return "Please ask a question."
    messages = _build_messages(question, history)
    answer = _call(messages)
    return answer or "Sorry, I couldn't answer that."


def classify(sentence: str, history: list = None) -> Optional[dict]:
    messages = [{"role": "system", "content": CLASSIFY_PROMPT}]
    if history:
        for turn in history[-10:]:
            messages.append({"role": "user", "content": turn.get("text", "")})
            intent = turn.get("intent", "unknown")
            slots = turn.get("slots", {})
            slot_summary = ", ".join(f"{k}={v}" for k, v in slots.items() if v)
            messages.append({"role": "assistant", "content": f"Intent: {intent} ({slot_summary})"})
    messages.append({"role": "user", "content": sentence})
    raw = _call(messages, temperature=0.1, max_tokens=300)
    if not raw:
        return None
    try:
        result = json.loads(raw)
        if result.get("intent") in ("music", "home_control", "question"):
            result["confidence"] = 0.75
            return result
    except Exception:
        pass
    return None


SONG_FILL_PROMPT = """You extract a song/query for a music play command.

Rules:
- If the command names a SPECIFIC song, album or artist to play, return that as the
  search query (e.g. "play talking to the moon" → "talking to the moon").
- If the command is GENERIC with no specific song (e.g. "play some songs", "play music",
  "play a song", "play something", "play some tunes", "play whatever"), return exactly:
  1.58334
- If it is not a music play command, return null.

Respond ONLY with a JSON object: {"song_name": "<query or 1.58334 or null>"}"""


def fill_song(sentence: str) -> Optional[str]:
    """Ask the API whether a play command names a specific song or is generic.
    Returns: a song search query, the sentinel '1.58334' for generic play, or None."""
    messages = [{"role": "system", "content": SONG_FILL_PROMPT},
                {"role": "user", "content": sentence}]
    raw = _call(messages, temperature=0.1, max_tokens=120)
    if not raw:
        return None
    try:
        data = json.loads(raw)
        val = data.get("song_name")
        if val is None:
            return None
        val = str(val).strip()
        if val.lower() in ("null", "none", "n/a", ""):
            return None
        return val
    except Exception:
        return None

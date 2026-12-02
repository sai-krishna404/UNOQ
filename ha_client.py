"""
ha_client.py — Home Assistant integration for home_control intents.

Resolves (appliance, room, action, value) slots produced by intent.py
into Home Assistant entities and service calls over the REST API.

Config (via .env next to this file or environment):
  HA_URL   = http://localhost:8123
  HA_TOKEN = <long-lived access token from HA profile>

Optional manual entity mapping in ha_entity_map.json:
  {"lights": {"living_room": "light.living_room_light", ...}}
Manual entries take priority over auto-discovery.
"""

import os
import re
import json
import time
from pathlib import Path

import requests

_ENV_LOADED = False


def _load_env():
    global _ENV_LOADED
    if _ENV_LOADED:
        return
    _ENV_LOADED = True
    env_path = Path(__file__).parent / ".env"
    if env_path.exists():
        for line in env_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip())


_load_env()

BASE_URL = os.environ.get("HA_URL", "http://localhost:8123").rstrip("/")
TOKEN = os.environ.get("HA_TOKEN", "")
HEADERS = {"Authorization": f"Bearer {TOKEN}", "Content-Type": "application/json"}

_ENTITY_MAP_PATH = Path(__file__).parent / "ha_entity_map.json"

_catalog_cache = None
_catalog_ts = 0.0
_CATALOG_TTL = 5.0

_ROOM_TOKENS = {
    "bedroom": ["bedroom", "master bed", "bed room"],
    "living_room": ["living", "lounge", "hall", "family room", "sitting"],
    "kitchen": ["kitchen", "cooking area", "pantry"],
    "bathroom": ["bathroom", "washroom", "restroom", "bath"],
    "study": ["study", "office", "den", "library"],
    "dining_room": ["dining", "breakfast"],
    "guest_room": ["guest"],
    "kids_room": ["kids", "children", "nursery", "playroom", "baby"],
    "laundry_room": ["laundry", "utility", "mud"],
    "garage": ["garage", "carport"],
    "hallway": ["hallway", "corridor", "entry", "foyer", "stairs", "landing"],
    "balcony": ["balcony", "terrace", "patio", "deck", "porch"],
    "garden": ["garden", "backyard", "yard", "lawn", "outdoor", "outside"],
    "pool": ["pool", "hot tub", "spa"],
    "gym": ["gym", "workout", "exercise", "fitness"],
    "basement": ["basement", "cellar", "lower level"],
    "attic": ["attic", "loft"],
    "home_theater": ["theater", "theatre", "cinema", "media room", "movie"],
    "sunroom": ["sunroom", "solarium", "conservatory"],
    "office": ["office", "workspace", "desk"],
    "storage": ["storage", "closet", "wardrobe", "cupboard"],
    "master_bath": ["master bath", "ensuite"],
    "music_room": ["music", "studio", "jam"],
    "game_room": ["game", "arcade", "billiard", "gaming"],
    "wine_cellar": ["wine", "cellar", "bar"],
    "prayer_room": ["prayer", "puja", "pooja", "temple", "mandir"],
}

_APPLIANCE_DOMAINS = {
    "lights": ["light"],
    "fan": ["fan", "switch"],
    "ac": ["climate", "switch"],
    "curtains": ["cover", "switch"],
    "tv": ["media_player"],
    "speaker": ["media_player"],
    "router": ["switch"],
    "gate": ["cover", "switch"],
    "plants": ["switch"],
    "coffee_machine": ["switch"],
    "heater": ["climate", "switch"],
    "humidifier": ["humidifier", "switch"],
    "dehumidifier": ["dehumidifier", "switch"],
    "vacuum": ["vacuum", "switch"],
    "washer": ["switch"],
    "dryer": ["switch"],
    "camera": ["camera", "switch"],
    "door_lock": ["lock", "switch"],
    "garage_door": ["cover", "switch"],
    "sprinkler": ["switch"],
    "alarm_system": ["alarm_control_panel", "switch"],
    "pet_feeder": ["switch"],
    "projector": ["switch", "media_player"],
    "computer": ["switch"],
    "printer": ["switch"],
    "monitor": ["switch"],
    "kettle": ["switch"],
    "blender": ["switch"],
    "oven": ["switch"],
    "ev_charger": ["switch"],
    "pool": ["switch"],
    "sensor": ["sensor", "binary_sensor"],
    "smart_plug": ["switch", "light"],
    "doorbell": ["switch"],
    "dishwasher": ["switch"],
    "fridge": ["switch"],
    "stove": ["switch"],
    "bed": ["switch"],
    "garage": ["cover", "switch"],
}

_APPLIANCE_TOKENS = {
    "lights": ["light", "lamp", "bulb", "sconce", "chandelier", "led"],
    "fan": ["fan"],
    "ac": ["ac", "air condition", "cooler", "hvac", "thermostat", "climate"],
    "curtains": ["curtain", "blind", "shade", "drape"],
    "tv": ["tv", "television", "screen"],
    "speaker": ["speaker", "soundbar", "sound system", "speakers"],
    "router": ["router", "modem", "wifi"],
    "gate": ["gate"],
    "plants": ["plant", "sprinkler", "irrigation", "water"],
    "coffee_machine": ["coffee", "espresso"],
    "heater": ["heater", "radiator", "geyser", "heat"],
    "humidifier": ["humidifier"],
    "dehumidifier": ["dehumidifier"],
    "vacuum": ["vacuum", "roomba", "vac"],
    "washer": ["washer", "washing"],
    "dryer": ["dryer"],
    "camera": ["camera", "cctv", "cam"],
    "door_lock": ["lock", "deadbolt"],
    "garage_door": ["garage"],
    "sprinkler": ["sprinkler", "irrigation", "water"],
    "alarm_system": ["alarm", "siren"],
    "pet_feeder": ["pet", "feeder"],
    "projector": ["projector", "projection"],
    "computer": ["computer", "desktop", "laptop", "pc", "server"],
    "printer": ["printer"],
    "monitor": ["monitor", "display"],
    "kettle": ["kettle"],
    "blender": ["blender", "juicer"],
    "oven": ["oven", "microwave", "toaster", "air fryer"],
    "ev_charger": ["ev", "charger", "charging"],
    "pool": ["pool", "pump"],
    "sensor": ["sensor", "detector"],
    "smart_plug": ["plug", "outlet", "switch"],
    "doorbell": ["doorbell", "door bell", "chime"],
    "dishwasher": ["dishwasher", "dish washer"],
    "fridge": ["fridge", "refrigerator", "freezer"],
    "stove": ["stove", "cooktop", "oven"],
    "bed": ["bed"],
}

_BRIGHTNESS_STEP = 15

_APPLIANCE_LABELS = {
    "lights": "lights", "fan": "fan", "ac": "AC", "curtains": "curtains",
    "tv": "TV", "speaker": "speaker", "router": "router", "gate": "gate",
    "plants": "plants", "coffee_machine": "coffee machine", "heater": "heater",
    "humidifier": "humidifier", "dehumidifier": "dehumidifier", "vacuum": "vacuum",
    "washer": "washer", "dryer": "dryer", "camera": "camera", "door_lock": "door lock",
    "garage_door": "garage door", "sprinkler": "sprinkler", "alarm_system": "alarm system",
    "pet_feeder": "pet feeder", "projector": "projector", "computer": "computer",
    "printer": "printer", "monitor": "monitor", "kettle": "kettle", "blender": "blender",
    "oven": "oven", "ev_charger": "EV charger", "pool": "pool", "sensor": "sensor",
    "smart_plug": "smart plug", "doorbell": "doorbell", "dishwasher": "dishwasher",
    "fridge": "fridge", "stove": "stove", "bed": "bed", "garage": "garage",
}


def _label(appliance: str) -> str:
    if not appliance:
        return "device"
    return _APPLIANCE_LABELS.get(appliance, appliance.replace("_", " "))


def _display(entity_id: str, appliance: str) -> str:
    if entity_id:
        for entity in get_catalog():
            if entity.get("entity_id") == entity_id:
                name = entity.get("attributes", {}).get("friendly_name")
                if name:
                    return name
    return _label(appliance)


def _load_entity_map() -> dict:
    if not _ENTITY_MAP_PATH.exists():
        return {}
    try:
        return json.loads(_ENTITY_MAP_PATH.read_text(encoding="utf-8"))
    except Exception:
        return {}


def get_catalog(force=False) -> list:
    global _catalog_cache, _catalog_ts
    now = time.time()
    if not force and _catalog_cache is not None and now - _catalog_ts < _CATALOG_TTL:
        return _catalog_cache
    if not TOKEN:
        return []
    try:
        resp = requests.get(f"{BASE_URL}/api/states", headers=HEADERS, timeout=5)
        resp.raise_for_status()
        _catalog_cache = resp.json()
        _catalog_ts = now
        return _catalog_cache
    except Exception:
        return []


def _entity_tokens(entity: dict) -> str:
    friendly = entity.get("attributes", {}).get("friendly_name", "")
    return f"{entity.get('entity_id', '')} {friendly}".lower()


def _matches_any(text: str, tokens) -> bool:
    for token in tokens:
        if re.search(r'\b' + re.escape(token) + r'\b', text):
            return True
    return False


def resolve_entity(appliance: str, room: str = None) -> str:
    manual = _load_entity_map()
    if appliance in manual:
        if room and room in manual[appliance]:
            return manual[appliance][room]
        fallback = manual[appliance].get("*")
        if fallback:
            return fallback
        first = next(iter(manual[appliance].values()), None)
        if first:
            return first

    catalog = get_catalog()
    if not catalog:
        return None

    room_tokens = _ROOM_TOKENS.get(room, []) if room else []
    app_tokens = _APPLIANCE_TOKENS.get(appliance, [appliance.replace("_", " ")]) if appliance else []
    domains = _APPLIANCE_DOMAINS.get(appliance, []) if appliance else []

    best = None
    best_score = 0
    for entity in catalog:
        text = _entity_tokens(entity)
        domain = entity.get("entity_id", "").split(".")[0]
        if domains and domain not in domains and domain != "input_boolean":
            continue
        if app_tokens and not _matches_any(text, app_tokens):
            continue
        room_hit = 1 if (room_tokens and _matches_any(text, room_tokens)) else 0
        domain_hit = 1 if domain in domains else 0
        score = 2 * room_hit + domain_hit
        if score > best_score:
            best_score = score
            best = entity.get("entity_id")
    return best


def _state(entity_id: str) -> dict:
    try:
        resp = requests.get(
            f"{BASE_URL}/api/states/{entity_id}", headers=HEADERS, timeout=5
        )
        resp.raise_for_status()
        return resp.json()
    except Exception:
        return {}


def _call(domain: str, service: str, entity_id: str, data: dict = None) -> bool:
    try:
        payload = {"entity_id": entity_id}
        if data:
            payload.update(data)
        resp = requests.post(
            f"{BASE_URL}/api/services/{domain}/{service}",
            headers=HEADERS, json=payload, timeout=10,
        )
        resp.raise_for_status()
        return True
    except Exception:
        return False


def _turn(entity_id: str, on: bool) -> str:
    domain = entity_id.split(".")[0]
    service = "turn_on" if on else "turn_off"
    if domain == "script":
        service = "turn_on"
    if _call(domain, service, entity_id):
        return "on" if on else "off"
    return None


def _friendly_state(entity_id: str) -> str:
    state = _state(entity_id)
    if not state:
        return None
    domain = entity_id.split(".")[0]
    s = state.get("state", "unknown")
    attrs = state.get("attributes", {})
    name = attrs.get("friendly_name") or entity_id
    if domain == "light":
        brightness = attrs.get("brightness_pct")
        if s == "on":
            return f"{name} is on at {brightness}% brightness" if brightness else f"{name} is on"
        return f"{name} is off"
    if domain in ("climate",):
        temp = attrs.get("temperature")
        if s == "heat" or s == "cool" or s == "on":
            return f"{name} is {s} at {temp} degrees" if temp else f"{name} is {s}"
        return f"{name} is {s}"
    if domain == "media_player":
        vol = attrs.get("volume_level")
        vol_pct = int(round(vol * 100)) if isinstance(vol, (int, float)) else None
        src = attrs.get("source") or attrs.get("media_title")
        text = f"{name} is {s}"
        if src:
            text += f" on {src}"
        if vol_pct is not None:
            text += f" at {vol_pct}% volume"
        return text
    if domain in ("sensor", "binary_sensor"):
        return f"{name} reads {s}{attrs.get('unit_of_measurement', '')}"
    return f"{name} is {s}"


def _current_brightness(entity_id: str):
    attrs = _state(entity_id).get("attributes", {})
    return attrs.get("brightness_pct")


def _match_source(entity_id: str, value: str) -> str:
    sources = _state(entity_id).get("attributes", {}).get("source_list") or []
    if not sources:
        return value
    value_l = str(value).strip().lower().replace(" ", "")
    for src in sources:
        src_s = str(src).strip()
        if src_s.lower().replace(" ", "") == value_l:
            return src_s
    for src in sources:
        if value_l in str(src).lower().replace(" ", ""):
            return str(src).strip()
    return value


def handle_home_control(result: dict) -> str:
    if not TOKEN:
        return ("Home Assistant is not connected. Add a HA_TOKEN to the .env file.")

    slots = result.get("slots", {})
    appliance = slots.get("appliance")
    action = slots.get("action")
    room = slots.get("room")
    value = slots.get("value")
    label = _label(appliance) if appliance else "device"

    if action == "check_status":
        entity_id = resolve_entity(appliance, room) if appliance else None
        if not entity_id:
            return f"Sorry, the {label} status is not listed in your Home Assistant."
        status = _friendly_state(entity_id)
        return status if status else f"I couldn't read the {label} status."

    if not action:
        return f"Sorry, I didn't understand what to do with the {label}."

    if action in ("set_brightness", "increase_brightness", "decrease_brightness"):
        entity_id = resolve_entity(appliance, room)
        name = _display(entity_id, appliance)
        if not entity_id:
            return f"Sorry, the {label} is not listed as a device in your Home Assistant."
        if action == "set_brightness":
            if value is None:
                return "What brightness level should I set?"
            ok = _call("light", "turn_on", entity_id, {"brightness_pct": value})
            return f"Set {name} to {value}% brightness." if ok else f"Failed to adjust {name}."
        target = _current_brightness(entity_id)
        target = (target or 0) + (_BRIGHTNESS_STEP if action == "increase_brightness" else -_BRIGHTNESS_STEP)
        target = max(0, min(100, target))
        ok = _call("light", "turn_on", entity_id, {"brightness_pct": target})
        return f"Set {name} to {target}% brightness." if ok else f"Failed to adjust {name}."

    if action == "set_temperature":
        entity_id = resolve_entity(appliance, room)
        name = _display(entity_id, appliance)
        if not entity_id:
            return f"Sorry, the {label} is not listed as a device in your Home Assistant."
        if value is None:
            return "What temperature should I set?"
        ok = _call("climate", "set_temperature", entity_id, {"temperature": value})
        if ok:
            return f"Set {name} to {value} degrees."
        return f"Failed to set the {name} temperature."

    if action in ("set_speed", "increase_speed", "decrease_speed"):
        entity_id = resolve_entity(appliance, room)
        name = _display(entity_id, appliance)
        if not entity_id:
            return f"Sorry, the {label} is not listed as a device in your Home Assistant."
        if action == "set_speed" and value is not None:
            ok = _call("fan", "set_percentage", entity_id, {"percentage": value})
            return f"Set {name} to speed {value}." if ok else f"Failed to set {name} speed."
        service = "increase_speed" if action == "increase_speed" else "decrease_speed"
        ok = _call("fan", service, entity_id)
        return f"Adjusted {name} speed." if ok else f"Failed to adjust {name} speed."

    if action in ("increase_volume", "decrease_volume"):
        entity_id = resolve_entity(appliance, room)
        name = _display(entity_id, appliance)
        if not entity_id:
            return f"Sorry, the {label} is not listed as a device in your Home Assistant."
        service = "volume_up" if action == "increase_volume" else "volume_down"
        ok = _call("media_player", service, entity_id)
        return f"Adjusted {name} volume." if ok else f"Failed to adjust {name} volume."

    if action == "set_volume":
        entity_id = resolve_entity(appliance, room)
        name = _display(entity_id, appliance)
        if not entity_id:
            return f"Sorry, the {label} is not listed as a device in your Home Assistant."
        if value is None:
            return "What volume should I set?"
        level = max(0, min(100, int(value))) / 100.0
        ok = _call("media_player", "volume_set", entity_id, {"volume_level": level})
        pct = int(round(level * 100))
        return f"Set {name} volume to {pct}%." if ok else f"Failed to set {name} volume."

    if action == "change_input":
        entity_id = resolve_entity(appliance, room)
        name = _display(entity_id, appliance)
        if not entity_id:
            return f"Sorry, the {label} is not listed as a device in your Home Assistant."
        if value is None:
            sources = _state(entity_id).get("attributes", {}).get("source_list") or []
            if sources:
                return f"{name} supports sources: {', '.join(str(s) for s in sources)}."
            return "What input should I switch to?"
        target = _match_source(entity_id, str(value))
        ok = _call("media_player", "select_source", entity_id, {"source": target})
        return f"Switched {name} to {target}." if ok else f"Failed to switch {name} input."

    if action in ("mute", "unmute"):
        entity_id = resolve_entity(appliance, room)
        name = _display(entity_id, appliance)
        if not entity_id:
            return f"Sorry, the {label} is not listed as a device in your Home Assistant."
        ok = _call("media_player", "volume_mute", entity_id, {"is_volume_muted": action == "mute"})
        return f"Muted {name}." if ok else f"Failed to mute {name}."

    if action in ("play", "pause", "stop", "next", "previous"):
        entity_id = resolve_entity(appliance, room)
        name = _display(entity_id, appliance)
        if not entity_id:
            return f"Sorry, the {label} is not listed as a device in your Home Assistant."
        service = {
            "play": "media_play", "pause": "media_pause", "stop": "media_stop",
            "next": "media_next_track", "previous": "media_previous_track",
        }[action]
        ok = _call("media_player", service, entity_id)
        return f"Playing on {name}." if ok else f"Failed to control {name}."

    if action in ("open", "close"):
        entity_id = resolve_entity(appliance, room)
        name = _display(entity_id, appliance)
        if not entity_id:
            return f"Sorry, the {label} is not listed as a device in your Home Assistant."
        domain = entity_id.split(".")[0]
        if domain == "cover":
            service = "open_cover" if action == "open" else "close_cover"
            ok = _call("cover", service, entity_id)
            return f"Opened the {name}." if ok else f"Failed to {action} the {name}."
        return _turn_reply(entity_id, action == "open", name)

    if action in ("lock", "unlock"):
        entity_id = resolve_entity(appliance, room)
        name = _display(entity_id, appliance)
        if not entity_id:
            return f"Sorry, the {label} is not listed as a device in your Home Assistant."
        domain = entity_id.split(".")[0]
        service = "lock" if action == "lock" else "unlock"
        ok = _call(domain, service, entity_id) if domain == "lock" else _turn(entity_id, action == "unlock")
        return f"Locked the {name}." if ok else f"Failed to {action} the {name}."

    if action == "water":
        entity_id = resolve_entity(appliance, room)
        name = _display(entity_id, appliance)
        if not entity_id:
            return f"Sorry, the {label} is not listed as a device in your Home Assistant."
        ok = _turn(entity_id, True)
        return f"Watered the {name}." if ok else f"Failed to water the {name}."

    if action == "restart":
        entity_id = resolve_entity(appliance, room)
        name = _display(entity_id, appliance)
        if not entity_id:
            return f"Sorry, the {label} is not listed as a device in your Home Assistant."
        off = _turn(entity_id, False)
        on = _turn(entity_id, True)
        return f"Restarted the {name}." if (off and on) else f"Failed to restart the {name}."

    if action in ("on", "off"):
        entity_id = resolve_entity(appliance, room)
        name = _display(entity_id, appliance)
        if not entity_id:
            return f"Sorry, the {label} is not listed as a device in your Home Assistant."
        return _turn_reply(entity_id, action == "on", name)

    return f"Sorry, I don't support the action {action} yet."


def _turn_reply(entity_id: str, on: bool, name: str) -> str:
    state = _turn(entity_id, on)
    if state is None:
        return f"Failed to turn {action_name(on)} the {name}."
    return f"Turned {state} the {name}."


def action_name(on: bool) -> str:
    return "on" if on else "off"


def handle(sentence: str, result: dict) -> str:
    return handle_home_control(result)


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        from intent import detect_command
        probe = detect_command(" ".join(sys.argv[1:]))
        print(json.dumps(probe, indent=2, default=str))
        if probe.get("intent") == "home_control":
            print("\nREPLY:", handle_home_control(probe))
    else:
        print("Usage: python ha_client.py 'turn on the bedroom light'")

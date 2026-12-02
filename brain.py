import os
os.environ.setdefault("JOBLIB_START_METHOD", "spawn")
# Prevent libraries from creating thread pools that conflict with fork
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("BLIS_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import sys
import json
import re
import time
import faulthandler
import traceback
import threading
import numpy as np

faulthandler.enable(file=sys.stderr, all_threads=True)

# Use spawn for multiprocessing — prevents loky/joblib fork-after-thread SIGTRAP
import multiprocessing as _mp
try:
    _mp.set_start_method('spawn', force=True)
except RuntimeError:
    pass

# Fully initialize transformers/sentence_transformers synchronously in the main
# thread BEFORE any import that kicks off intent.py's background engine thread
# (music_player/ha_client import intent).  Otherwise that thread can race the
# splitter import below and trip transformers' circular import
# ('is_tokenizers_available') intermittently.
import transformers  # noqa: E402,F401
import sentence_transformers  # noqa: E402,F401

import tts
import music_player
import question_call
import ha_client

from speech import listen

from splitter import split_intent
from intent import detect_command, get_context
from audio_processing import get_audio_processor

# Force joblib/sklearn to use threading backend — never fork
try:
    from joblib import parallel_backend
    parallel_backend('threading')
except Exception:
    pass

# Limit PyTorch to single thread to prevent fork conflicts
try:
    import torch
    torch.set_num_threads(1)
except Exception:
    pass

_music_paused_event = threading.Event()  # set = music was paused for command
_wake_detector = None  # set in main(), used for dialogue mode
_play_all_cancel = threading.Event()  # set to cancel _play_all thread
_play_all_started_here = False  # True while the current command initiated play-all

# Sentinel song_name meaning "generic play command, no specific song" →
# play from the saved playlists. The API returns this when it decides a
# request is just generic music playback.
_PLAY_FROM_PLAYLIST_CODE = "1.58334"


def _enter_dialogue(timeout: float = 8.0):
    """Wait for TTS to finish, then enter dialogue mode."""
    tts.wait_until_done()
    time.sleep(0.15)
    if _wake_detector is not None:
        _wake_detector.enter_dialogue(timeout)


def _clarify_with_api(sentence: str, result: dict, playlists: list = None) -> bool:
    """Multi-turn API clarification dialogue. Modifies result in-place. Returns True if clarified."""
    history = []
    track = music_player.get_current_track()
    reply = ""
    for turn in range(3):
        api_resp = question_call.clarify(
            sentence, result, reply=reply,
            history=history, playlists=playlists,
            current_track=track,
        )
        if not api_resp:
            return False
        if api_resp.get("action") == "execute":
            new_intent = api_resp.get("intent")
            if new_intent:
                result["intent"] = new_intent
            for k, v in api_resp.get("slots", {}).items():
                if v is not None and v != ".":
                    result["slots"][k] = v
            return True
        elif api_resp.get("action") == "ask":
            question = api_resp.get("question", "")
            if question:
                print(f"[brain] API asks: {question}")
                tts.say_answer(question)
                tts.wait_until_done()
                _enter_dialogue()
                reply = listen() or ""
                if not reply:
                    return False
                history.append({"role": "assistant", "text": question})
                history.append({"role": "user", "text": reply})
    return False


def _ask_song_slot(result: dict) -> bool:
    """Ask the user which song to play (dialogue, no wakeword needed).
    Fills result's song_name/action. Returns True if a song was captured."""
    prompt = "What song would you like to play?"
    print(f"[brain] {prompt}")
    tts.say_answer(prompt)
    tts.wait_until_done()
    _enter_dialogue()
    reply = listen()
    if not reply:
        return False
    text = reply.strip().strip(".!?")
    low = text.lower()
    if low in ("no", "nothing", "nevermind", "never mind", "cancel", "skip", "stop", "none"):
        return False
    if _is_generic_play(text):
        result["slots"]["song_name"] = _PLAY_FROM_PLAYLIST_CODE
        result["slots"]["action"] = "play"
        print("[brain] User replied with a generic play request → playlists")
        return True
    from intent import extract_song, is_vague
    song = extract_song(text)
    if not song:
        song = _extract_play_entity(text)
    if not song and text and not is_vague(text):
        song = text
    if not song:
        return False
    result["slots"]["song_name"] = song
    result["slots"]["action"] = "play"
    print(f"[brain] Song from dialogue: '{song}'")
    return True


def _confirm_local(result: dict) -> bool:
    """Offline fallback confirmation: 'Did you mean to play X?' On a 'no',
    re-asks for the song. Returns True when it is safe to proceed."""
    song = result["slots"].get("song_name")
    if not song:
        return True
    prompt = f"Did you mean to play {song}?"
    print(f"[brain] {prompt}")
    tts.say_answer(prompt)
    tts.wait_until_done()
    _enter_dialogue()
    reply = listen()
    if not reply:
        return True
    low = reply.lower().strip().strip(".!?")
    if low.startswith(("no", "nope", "nah", "not", "don't", "dont", "cancel", "stop")):
        return _ask_song_slot(result)
    return True


def execute_music(sentence: str, result: dict):
    status = music_player.handle(result)
    if status:
        action = result["slots"].get("action")
        playlist_name = result["slots"].get("playlist_name", "")
        song = result["slots"].get("song_name")
        track = music_player.get_current_track()
        track_name = track.get("name", "") if track else (song or "")

        playlist_messages = {
            "created": f"Playlist '{playlist_name}' created.",
            "already_exists": f"Playlist '{playlist_name}' already exists.",
            "deleted": f"Playlist '{playlist_name}' deleted.",
            "renamed": f"Playlist renamed.",
            "added": f"Added {track_name} to {playlist_name}.",
            "duplicate": f"{track_name} is already in your {playlist_name} playlist.",
            "no_song": "No song is currently playing to add.",
            "removed": f"Removed from {playlist_name}.",
            "listed": "",
            "listed_songs": "",
            "empty": "You don't have any playlists yet.",
            "playing": f"Playing playlist '{playlist_name}'.",
            "no_name": "",
            "not_found": f"Couldn't find {track_name} on YouTube.",
            "playlist_not_found": f"Playlist '{playlist_name}' not found.",
            "search_error": "Sorry, I had trouble searching for that song.",
            "exited": "Exited playlist.",
            "no_playlist": "No active playlist.",
            "playlist_paused": "Playlist paused.",
            "playlist_stopped": "Playlist stopped.",
            "playlist_resumed": "Playlist resumed.",
            "playlist_next": "",
            "playlist_prev": "",
        }
        msg = playlist_messages.get(status)
        if msg:
            print(f"\n{msg}\n")
            tts.say_answer(msg)


def _play_all_songs(all_songs, all_names):
    """Play all songs from all playlists sequentially. Shared logic for play-all."""
    global _play_all_started_here
    import random
    random.shuffle(all_songs)
    msg = f"Playing {len(all_songs)} songs from {len(all_names)} playlist{'s' if len(all_names) != 1 else ''}"
    print(f"[brain] {msg}")
    tts.say_answer(msg)
    _play_all_cancel.clear()
    _play_all_started_here = True
    music_player.play_song(all_songs[0]["title"])
    if len(all_songs) > 1:
        def _play_all():
            for t in all_songs[1:]:
                while music_player.is_playing() and not _play_all_cancel.is_set():
                    time.sleep(0.2)
                if _play_all_cancel.is_set():
                    print("[brain] Play-all cancelled")
                    break
                print(f"[brain] Next: {t['title']}")
                music_player.play_song(t["title"])
        threading.Thread(target=_play_all, daemon=True).start()


def _extract_play_entity(sentence: str) -> str:
    """Extract the entity after a play-command prefix, or '' for generic
    music ("play music", "play", "play something")."""
    from intent import normalize, GENRE_WORDS, VAGUE_WORDS
    text = normalize(sentence or "").strip().rstrip(".!?")
    prefixes = (
        "play the song ", "play me ", "play the ", "start playing ",
        "put on ", "listen to ", "queue up ", "hear ", "play ",
    )
    for p in prefixes:
        if text.startswith(p):
            text = text[len(p):].strip().rstrip(".!?")
            break
    if not text:
        return ""
    words = set(text.split())
    if text in VAGUE_WORDS or text in GENRE_WORDS or words.issubset(VAGUE_WORDS | GENRE_WORDS):
        return ""
    return text


_GENERIC_PLAY_PHRASES = (
    "play some songs", "play some music", "play music", "play a song",
    "play some tunes", "play some beats", "play some tracks", "play something",
    "play anything", "play songs", "play a few songs", "play random",
    "play random songs", "play some", "play me a song", "play me some music",
    "play me something", "play my music", "play a few", "play tracks",
    "play songs for me", "play music for me", "put on some music",
    "put some music on", "start the music", "start music", "start some music",
    "turn on the music", "play whatever", "play whatever you want",
    "surprise me", "play a mix", "play a playlist",
)


def _is_generic_play(sentence: str) -> bool:
    """True for 'play some songs' style commands with no specific song."""
    from intent import normalize
    text = normalize(sentence or "").strip().strip(".!?")
    return text in _GENERIC_PLAY_PHRASES


def _api_fill_song(sentence: str) -> str:
    """Ask the API whether a play command names a specific song or is generic.
    Returns a song query, the sentinel _PLAY_FROM_PLAYLIST_CODE for generic
    play, or '' when the API is unreachable/undecided."""
    try:
        return question_call.fill_song(sentence)
    except Exception:
        return None


def _play_from_playlists():
    """Generic 'play some songs' → play every song saved in the playlists."""
    from playlist_manager import get_playlist_manager
    mgr = get_playlist_manager()
    all_songs = []
    seen = set()
    for pl_name in mgr.get_playlist_names():
        for t in mgr.get_playlist(pl_name):
            key = (t.get("video_id", ""), t.get("title", ""))
            if key not in seen:
                seen.add(key)
                all_songs.append(t)
    if not all_songs:
        msg = "You don't have any songs in your playlists yet."
        print(f"[brain] {msg}")
        tts.say_answer(msg)
        return
    msg = "Playing songs from your playlist."
    print(f"[brain] {msg}")
    tts.say_answer(msg)
    music_player.play_song(all_songs[0]["title"])
    if len(all_songs) > 1:
        def _play_all():
            for t in all_songs[1:]:
                while music_player.is_playing() and not _play_all_cancel.is_set():
                    time.sleep(0.2)
                if _play_all_cancel.is_set():
                    print("[brain] Play-all cancelled")
                    break
                print(f"[brain] Next: {t['title']}")
                music_player.play_song(t["title"])
        threading.Thread(target=_play_all, daemon=True).start()


def _ask_playlist_or_song(result: dict, playlist_name: str, sentence: str):
    """Ask whether the user wants the playlist or the song, then execute."""
    prompt = f"Did you mean your {playlist_name} playlist, or the song {playlist_name}?"
    print(f"[brain] {prompt}")
    tts.say_answer(prompt)
    tts.wait_until_done()
    _enter_dialogue()
    reply = listen()
    if not reply:
        print("[brain] No reply, defaulting to song")
        result["slots"]["action"] = None
        result["slots"]["song_name"] = playlist_name
        result["slots"]["playlist_name"] = None
        execute_music(sentence, result)
        return
    low = reply.lower().strip().strip(".!?")
    wants_song = ("song" in low) or low.startswith(("play the song", "the song", "just the song"))
    wants_playlist = ("playlist" in low) or low.startswith(
        ("yes", "yeah", "yep", "sure", "okay", "ok", "the playlist", "play the playlist", "playlist"))
    if wants_playlist and not wants_song:
        result["slots"]["action"] = "play_playlist"
        result["slots"]["playlist_name"] = playlist_name
        result["slots"]["song_name"] = None
        print(f"[brain] User chose playlist '{playlist_name}'")
    else:
        result["slots"]["action"] = None
        result["slots"]["song_name"] = playlist_name
        result["slots"]["playlist_name"] = None
        print(f"[brain] User chose song '{playlist_name}'")
    execute_music(sentence, result)


def execute(sentence: str, result: dict):
    intent = result.get("intent")
    if intent == "music":
        action = result["slots"].get("action")
        song = result["slots"].get("song_name")
        playlist_name = result["slots"].get("playlist_name")
        if action == "play" and song is None and playlist_name:
            _ask_playlist_or_song(result, playlist_name, sentence)
        elif action == "play_playlist" and playlist_name:
            execute_music(sentence, result)
        elif song == _PLAY_FROM_PLAYLIST_CODE:
            _play_from_playlists()
        elif action in (None, "play") and song is None:
            if _ask_song_slot(result):
                execute_music(sentence, result)
            else:
                msg = "Sorry, I didn't catch which song you wanted."
                print(f"[brain] {msg}")
                tts.say_answer(msg)
        else:
            execute_music(sentence, result)
    elif intent in ("question", "unknown"):
        track = music_player.get_current_track()
        history = get_context().get_recent_turns(10)
        if track and ("this song" in sentence.lower() or "this track" in sentence.lower()
                      or "current song" in sentence.lower() or "currently playing" in sentence.lower()):
            ctx = f"I'm currently playing '{track['name']}' by {track['artist']}. "
            answer = question_call.ask(ctx + sentence, history=history)
        else:
            answer = question_call.ask(sentence, history=history)
        print(f"\n{answer}\n")
        tts.say_answer(answer)
    elif intent == "home_control":
        reply = ha_client.handle(sentence, result)
        print(f"\n{reply}\n")
        tts.say_answer(reply)


def _execute_command(command: dict):
    sentence = command["text"]

    t0 = time.time()
    result = detect_command(sentence)
    t_class = time.time() - t0

    # Fill a missing song slot for play-commands: extract locally first; if
    # nothing comes out, ask the user in a dialogue (no wakeword needed).
    # Never fall back to auto-playing playlists.
    song_filled_via_dialogue = False
    if (result["intent"] == "music"
            and result["slots"].get("song_name") is None
            and result["slots"].get("action") in (None, "play")
            and not result["slots"].get("playlist_name")):
        from intent import extract_song
        candidate = _extract_play_entity(sentence)
        matched_pl = None
        if candidate:
            from playlist_manager import get_playlist_manager
            for pl in get_playlist_manager().get_playlist_names():
                if pl.lower() == candidate.lower():
                    matched_pl = pl
                    break
        if matched_pl:
            result["slots"]["playlist_name"] = matched_pl
            print(f"[brain] '{candidate}' matches playlist '{matched_pl}'")
        else:
            song = extract_song(sentence)
            if song:
                result["slots"]["song_name"] = song
                result["slots"]["action"] = "play"
                print(f"[brain] Filled song slot: '{song}'")
            else:
                # No song name extracted: ask the API to decide between a
                # specific song and generic "play some songs" (sentinel →
                # play from playlists). Local phrase check as offline fallback.
                song = _api_fill_song(sentence)
                if not song and _is_generic_play(sentence):
                    song = _PLAY_FROM_PLAYLIST_CODE
                if song == _PLAY_FROM_PLAYLIST_CODE:
                    result["slots"]["song_name"] = _PLAY_FROM_PLAYLIST_CODE
                    result["slots"]["action"] = "play"
                    print("[brain] Generic play command → playing from playlists")
                elif song:
                    result["slots"]["song_name"] = song
                    result["slots"]["action"] = "play"
                    print(f"[brain] API filled song slot: '{song}'")
                else:
                    tts.wait_until_done()
                    if _ask_song_slot(result):
                        song_filled_via_dialogue = True
                        print("  [Slot fill dialogue]")
                    else:
                        msg = "Sorry, I didn't catch which song you wanted."
                        print(f"[brain] {msg}")
                        tts.say_answer(msg)
                        return

    if result["intent"] == "music" and result["slots"].get("song_name"):
        song_fetched = result["slots"]["song_name"]
        if song_fetched != _PLAY_FROM_PLAYLIST_CODE:
            try:
                music_player.pre_fetch_song(song_fetched)
            except Exception:
                pass

    confidence = result.get("confidence", {})
    if isinstance(confidence, dict):
        intent_conf = confidence.get("intent", 0)
    elif isinstance(confidence, (int, float)):
        intent_conf = float(confidence) if confidence else 0
    else:
        intent_conf = 0
    playlist_actions = {
        "create_playlist", "delete_playlist", "add_to_playlist",
        "remove_from_playlist", "play_playlist", "rename_playlist",
        "play_playlist_repeat", "exit_playlist", "continue_playlist",
    }
    has_playlist_action = result["slots"].get("action") in playlist_actions
    has_music_song = (result["intent"] == "music"
                      and result["slots"].get("song_name") is not None)
    if (intent_conf < 0.20 or result["intent"] == "unknown") and not has_playlist_action and not has_music_song:
        t0_api = time.time()
        history = get_context().get_recent_turns(10)
        api_result = question_call.classify(sentence, history=history)
        print(f"  [API   {time.time()-t0_api:.2f}s]", end="")
        if api_result:
            api_conf = api_result.get("confidence", 0)
            api_intent = api_result.get("intent")
            if api_intent and api_conf > intent_conf:
                print(f" override ({intent_conf:.2f}→{api_conf:.2f})", end="")
                result["intent"] = api_intent
                for k, v in api_result.get("slots", {}).items():
                    if v is not None and v != ".":
                        result["slots"][k] = v
                if not isinstance(result.get("confidence"), dict):
                    result["confidence"] = {}
                result["confidence"]["intent"] = api_conf
        print()

    # API clarification for ambiguous playlist references
    if (result["intent"] == "music"
            and result["slots"].get("action") == "play_playlist"
            and result["slots"].get("playlist_name")):
        from playlist_manager import get_playlist_manager
        existing = get_playlist_manager().get_playlist_names()
        if result["slots"]["playlist_name"] not in existing and existing:
            tts.wait_until_done()
            if _clarify_with_api(sentence, result, playlists=existing):
                print(f"  [Clarify API dialogue]")

    # API clarification for ambiguous song references (partial names, low confidence).
    # Skipped when the user just told us the song name in the slot-fill dialogue.
    if (result["intent"] == "music"
            and result["slots"].get("action") == "play"
            and result["slots"].get("song_name")
            and result["slots"]["song_name"] != _PLAY_FROM_PLAYLIST_CODE
            and intent_conf < 0.70
            and not song_filled_via_dialogue):
        tts.wait_until_done()
        if _clarify_with_api(sentence, result):
            print(f"  [Clarify API dialogue]")
        elif not _confirm_local(result):
            print("[brain] User declined and no new song was captured")
            return

    print(f"  [Class {t_class:.2f}s]")

    def convert(obj):
        if isinstance(obj, np.generic): return obj.item()
        return str(obj)

    intent = result.get("intent")
    is_music_play_nosong = (
        intent == "music"
        and result["slots"].get("action") == "play"
        and result["slots"].get("song_name") is None
    )

    if not is_music_play_nosong:
        print("\n---------------------------")
        print("Command :", sentence)
        print("Intent  :", json.dumps(result, indent=2, default=convert))
        print("---------------------------")

    _playlist_actions_need_name = {
        "create_playlist", "delete_playlist", "add_to_playlist",
        "remove_from_playlist", "play_playlist", "rename_playlist",
        "play_playlist_repeat", "list_playlists",
    }
    if (intent == "music"
            and result["slots"].get("action") in _playlist_actions_need_name
            and not result["slots"].get("playlist_name")):
        action = result["slots"]["action"]
        from playlist_manager import get_playlist_manager
        existing = get_playlist_manager().get_playlist_names()

        if action == "create_playlist":
            prompt = "What should I name the playlist?"
            print(f"[brain] Asking for playlist name: {prompt}")
            tts.say_answer(prompt)
            tts.wait_until_done()
            _enter_dialogue()
            name_text = listen()
            if name_text and name_text.strip():
                result["slots"]["playlist_name"] = name_text.strip().rstrip('.')
                print(f"[brain] Playlist name: {result['slots']['playlist_name']}")
            else:
                print("[brain] No playlist name received, skipping")
                return

        elif action == "rename_playlist":
            if len(existing) == 1:
                result["slots"]["playlist_name"] = existing[0]
                print(f"[brain] Auto-selected playlist: {existing[0]}")
                prompt = "What should the new name be?"
                print(f"[brain] {prompt}")
                tts.say_answer(prompt)
                tts.wait_until_done()
                _enter_dialogue()
                name_text = listen()
                if name_text and name_text.strip():
                    result["slots"]["new_playlist_name"] = name_text.strip().rstrip('.')
                else:
                    print("[brain] No new name received, skipping")
                    return
            elif len(existing) == 0:
                msg = "You don't have any playlists yet."
                print(f"[brain] {msg}")
                tts.say_answer(msg)
                return
            else:
                names_str = ", ".join(existing)
                prompt = f"Which playlist do you want to rename, and what should the new name be?"
                print(f"[brain] {prompt}")
                tts.say_answer(prompt)
                tts.wait_until_done()
                _enter_dialogue()
                name_text = listen()
                if name_text and name_text.strip():
                    name_text = name_text.strip()
                    if " to " in name_text.lower() or " as " in name_text.lower():
                        parts = re.split(r'\s+(?:to|as)\s+', name_text, maxsplit=1, flags=re.IGNORECASE)
                        old_name = parts[0].strip()
                        for prefix in ("rename ", "renamed ", "renaming "):
                            if old_name.lower().startswith(prefix):
                                old_name = old_name[len(prefix):]
                        result["slots"]["playlist_name"] = old_name
                        result["slots"]["new_playlist_name"] = parts[1].strip()
                    else:
                        result["slots"]["playlist_name"] = name_text
                    print(f"[brain] Playlist name: {result['slots']['playlist_name']}")
                else:
                    print("[brain] No playlist name received, skipping")
                    return

        elif action == "add_to_playlist":
            if len(existing) == 1:
                result["slots"]["playlist_name"] = existing[0]
                print(f"[brain] Auto-selected playlist: {existing[0]}")
            elif len(existing) == 0:
                prompt = "You don't have any playlists yet. What should I name the new playlist?"
                print(f"[brain] {prompt}")
                tts.say_answer(prompt)
                tts.wait_until_done()
                _enter_dialogue()
                name_text = listen()
                if name_text and name_text.strip():
                    new_pl_name = name_text.strip().rstrip('.')
                    result["slots"]["playlist_name"] = new_pl_name
                    result["slots"]["action"] = "create_playlist"
                    print(f"[brain] Will create playlist '{new_pl_name}' and add the song")
                else:
                    print("[brain] No playlist name received, skipping")
                    return
            else:
                names_str = ", ".join(existing)
                prompt = f"You have these playlists: {names_str}. Which one?"
                print(f"[brain] {prompt}")
                tts.say_answer(prompt)
                tts.wait_until_done()
                _enter_dialogue()
                name_text = listen()
                if name_text and name_text.strip():
                    name_text = name_text.strip()
                    lower_name = name_text.lower()
                    create_match = re.search(r'(?:create|make|new)\s+(?:a\s+)?playlist\s+(?:called|named|titled)\s+(.+)', lower_name)
                    if create_match:
                        new_pl_name = create_match.group(1).strip().rstrip('.')
                        result["slots"]["playlist_name"] = new_pl_name
                        result["slots"]["action"] = "create_playlist"
                        print(f"[brain] Will create playlist '{new_pl_name}' and add the song")
                    elif any(kw in lower_name for kw in ("create", "new playlist", "make a playlist")):
                        prompt2 = "What should I name the new playlist?"
                        print(f"[brain] {prompt2}")
                        tts.say_answer(prompt2)
                        tts.wait_until_done()
                        _enter_dialogue()
                        name2 = listen()
                        if name2 and name2.strip():
                            new_pl_name = name2.strip().rstrip('.')
                            result["slots"]["playlist_name"] = new_pl_name
                            result["slots"]["action"] = "create_playlist"
                            print(f"[brain] Will create playlist '{new_pl_name}' and add the song")
                        else:
                            print("[brain] No name received for new playlist, skipping")
                            return
                    else:
                        result["slots"]["playlist_name"] = name_text
                else:
                    print("[brain] No playlist name received, skipping")
                    return

        elif action in ("play_playlist", "play_playlist_repeat"):
            if len(existing) == 1:
                result["slots"]["playlist_name"] = existing[0]
                print(f"[brain] Auto-selected playlist: {existing[0]}")
            elif len(existing) == 0:
                msg = "You don't have any playlists yet."
                print(f"[brain] {msg}")
                tts.say_answer(msg)
                return
            else:
                names_str = ", ".join(existing)
                prompt = f"Which playlist? {names_str}"
                print(f"[brain] {prompt}")
                tts.say_answer(prompt)
                tts.wait_until_done()
                _enter_dialogue()
                name_text = listen()
                if name_text and name_text.strip():
                    lower_name = name_text.strip().lower()
                    matched = None
                    for pl_name in existing:
                        if pl_name.lower() == lower_name:
                            matched = pl_name
                            break
                    if matched:
                        result["slots"]["playlist_name"] = matched
                        print(f"[brain] Selected playlist: {matched}")
                    else:
                        msg = f"Playlist '{name_text.strip()}' not found."
                        print(f"[brain] {msg}")
                        tts.say_answer(msg)
                        return
                else:
                    print("[brain] No playlist name received, skipping")
                    return

        elif action == "delete_playlist":
            if len(existing) == 1:
                result["slots"]["playlist_name"] = existing[0]
                print(f"[brain] Auto-selected playlist: {existing[0]}")
            elif len(existing) == 0:
                msg = "You don't have any playlists yet."
                print(f"[brain] {msg}")
                tts.say_answer(msg)
                return
            else:
                names_str = ", ".join(existing)
                prompt = f"Which playlist should I delete? {names_str}"
                print(f"[brain] {prompt}")
                tts.say_answer(prompt)
                tts.wait_until_done()
                _enter_dialogue()
                name_text = listen()
                if name_text and name_text.strip():
                    lower_name = name_text.strip().lower()
                    matched = None
                    for pl_name in existing:
                        if pl_name.lower() == lower_name:
                            matched = pl_name
                            break
                    if matched:
                        result["slots"]["playlist_name"] = matched
                        print(f"[brain] Selected playlist: {matched}")
                    else:
                        msg = f"Playlist '{name_text.strip()}' not found."
                        print(f"[brain] {msg}")
                        tts.say_answer(msg)
                        return
                else:
                    print("[brain] No playlist name received, skipping")
                    return

        elif action == "list_playlists":
            if len(existing) == 1:
                result["slots"]["playlist_name"] = existing[0]
                print(f"[brain] Auto-selected playlist: {existing[0]}")

        else:
            if len(existing) == 1:
                result["slots"]["playlist_name"] = existing[0]
                print(f"[brain] Auto-selected playlist: {existing[0]}")
            elif len(existing) == 0:
                msg = "You don't have any playlists yet."
                print(f"[brain] {msg}")
                tts.say_answer(msg)
                return
            else:
                names_str = ", ".join(existing)
                prompt = f"Which playlist? {names_str}"
                print(f"[brain] {prompt}")
                tts.say_answer(prompt)
                tts.wait_until_done()
                _enter_dialogue()
                name_text = listen()
                if name_text and name_text.strip():
                    result["slots"]["playlist_name"] = name_text.strip()
                    print(f"[brain] Playlist name: {result['slots']['playlist_name']}")
                else:
                    print("[brain] No playlist name received, skipping")
                    return

    t0 = time.time()
    execute(sentence, result)
    exec_time = time.time() - t0
    print(f"  [Exec  {exec_time:.2f}s]")

    ctx = get_context()
    ctx.update(result, sentence)
    if result["intent"] == "music":
        track_info = music_player.get_current_track()
        if track_info:
            ctx.mark_song_played(track_info["name"])
    if intent == "music" and result["slots"].get("action") in (
        "play", "next", "previous", "skip", "stop", "pause",
        "resume", "continue", "repeat", "repeat_off",
        "play_playlist", "play_playlist_repeat", "exit_playlist", "continue_playlist",
    ):
        if result["slots"].get("action") in ("stop", "pause", "exit_playlist"):
            _music_paused_event.clear()
        global _play_all_started_here
        if _play_all_started_here:
            _play_all_started_here = False
        else:
            _play_all_cancel.set()
    t0 = time.time()
    tts_time = 0.0
    if intent != "music":
        tts.wait_until_done()
        tts_time = time.time() - t0
        print(f"  [TTS   {tts_time:.2f}s]")
    else:
        print(f"  [TTS   async]")
    print(f"  [Total {exec_time + tts_time:.2f}s]")
    return {"command": sentence, "intent": intent, "exec_time": exec_time, "tts_time": tts_time}


def main():
    import led_matrix
    led_matrix.start()
    led_matrix.set_speaking_source(tts.is_speaking)

    import board_mic
    if board_mic.use_board_mic():
        try:
            board_mic.setup_board_mic()
            print("[brain] Board mic mixer configured (Mic2/MAX9814)")
        except Exception as e:
            print(f"[brain] Mic setup warning: {e}")

    processor = get_audio_processor()

    from wakeword import WakeWordDetector
    wake = WakeWordDetector(audio_processor=processor)
    global _wake_detector
    _wake_detector = wake

    def _on_interrupt():
        try:
            tts.stop()
        except Exception:
            pass
        try:
            if music_player.is_playing():
                _music_paused_event.set()
                music_player.pause()
        except Exception:
            pass

    wake.on_interrupt(_on_interrupt)

    def _on_no_speech():
        # A trigger that was really just music/ambient noise: undo the pause.
        if _music_paused_event.is_set():
            _music_paused_event.clear()
            try:
                if not music_player.is_playing():
                    music_player.resume()
                    print("(music resumed after false trigger)")
            except Exception:
                pass

    wake.on_no_speech(_on_no_speech)
    wake.set_voice_over_source(tts.is_speaking)
    wake.start()

    import speech as _speech_mod
    _speech_mod._global_stt = _speech_mod.OptimizedSTT(
        wake_detector=wake,
    )

    print("Initializing music backend...")
    try:
        music_player.ensure_ready(timeout=30)
    except Exception as e:
        print(f"[brain] Warning: Music backend init failed: {e}")

    print("UNOQ is ready. Say 'jarvis' to activate.\n")

    while True:
        try:
            text = listen()

            if not text:
                if _music_paused_event.is_set():
                    _music_paused_event.clear()
                    try:
                        if not music_player.is_playing():
                            music_player.resume()
                            print("(music resumed after empty transcript)")
                    except Exception:
                        pass
                continue

            wake.set_processing(True)
            led_matrix.set_state("processing")

            print(f"\nYou: {text}")

            time.sleep(0.05)  # Metal GPU yield before intent classification

            try:
                t0 = time.time()
                commands = split_intent(text)["commands"]
                print(f"  [Split {time.time()-t0:.2f}s]")
            except Exception as e:
                print(f"[brain] Split error: {e}")
                traceback.print_exc()
                wake.set_processing(False)
                continue

            if not commands:
                wake.set_processing(False)
                continue

            if len(commands) > 1:
                deduped = []
                for cmd in commands:
                    dup = False
                    t1 = cmd["text"].strip().lower()
                    for existing in deduped:
                        if cmd["intent"] != existing["intent"]:
                            continue
                        t2 = existing["text"].strip().lower()
                        if t1 == t2 or t1 in t2 or t2 in t1:
                            dup = True
                            break
                        e1 = {k: v for k, v in cmd.get("entities", {}).items() if v}
                        e2 = {k: v for k, v in existing.get("entities", {}).items() if v}
                        if e1 and e1 == e2:
                            w1 = set(t1.split())
                            w2 = set(t2.split())
                            if len(w1 & w2) / max(len(w1), len(w2)) > 0.5:
                                dup = True
                                break
                    if not dup:
                        deduped.append(cmd)
                commands = deduped

            for cmd in commands:
                try:
                    _execute_command(cmd)
                except Exception as e:
                    print(f"[brain] Command error: {e}")
                    traceback.print_exc()

            if _music_paused_event.is_set():
                try:
                    already_playing = music_player.is_playing()
                except Exception:
                    already_playing = False
                _music_paused_event.clear()
                cmd_texts = [c["text"].lower().strip() for c in commands]
                if not already_playing and not any(
                    any(kw in t for kw in ("pause", "stop")) for t in cmd_texts
                ):
                    try:
                        music_player.resume()
                        print("(music resumed)")
                    except Exception:
                        pass

            try:
                music_playing = music_player.is_playing()
            except Exception:
                music_playing = False

            wake.set_music_playing(music_playing)
            try:
                wake.set_voice_over(tts.is_speaking())
            except Exception:
                pass
            wake.set_processing(False)
            led_matrix.set_state("idle")

            time.sleep(0.05)  # Metal GPU yield before next listen cycle

        except KeyboardInterrupt:
            wake.set_music_playing(False)
            wake.set_voice_over(False)
            wake.set_processing(False)
            led_matrix.set_state("idle")
            _play_all_cancel.set()
            try:
                music_player.stop()
            except Exception:
                pass
            led_matrix.stop()
            wake.stop()
            print("\nGoodbye!")
            tts.say_goodbye()
            try:
                tts.wait_until_done(timeout=5)
            except Exception:
                pass
            break

        except Exception:
            try:
                wake.set_music_playing(music_player.is_playing())
                wake.set_voice_over(tts.is_speaking())
            except Exception:
                pass
            wake.set_processing(False)
            traceback.print_exc()


if __name__ == "__main__":
    main()

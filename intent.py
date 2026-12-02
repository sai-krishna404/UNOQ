"""
UNOQ Semantic Engine v3 — Human-like Intent Understanding

Understands and categorizes sentences the way a human would:
  - Handles implicit meaning ("I'm cold" → adjust temperature)
  - Understands casual speech ("gonna", "wanna", "gotta")
  - Detects negations ("don't turn on" → off)
  - Uses ensemble embedding scoring (centroid + max-pool + top-k)
  - Calibrates confidence via margin analysis + entropy penalty
"""
from __future__ import annotations

import numpy as np
import os
import json
import re
import time
import threading
from functools import lru_cache
from collections import OrderedDict
from sklearn.metrics.pairwise import cosine_similarity

_model = None
_engine_ready = threading.Event()

def _wait_ready():
    """Block until the semantic engine is fully loaded."""
    _engine_ready.wait()

# Cache for embeddings to avoid re-computation

_MAX_CACHE = 1000
_embedding_cache: OrderedDict = OrderedDict()
_cache_lock = threading.Lock()

def get_embedding(text: str) -> np.ndarray:
    """Get cached embedding for text."""
    if _model is None:
        _engine_ready.wait()
    if _model is None:
        raise RuntimeError("Semantic engine failed to initialize; check startup logs")
    with _cache_lock:
        if text in _embedding_cache:
            _embedding_cache.move_to_end(text)
            return _embedding_cache[text]
        emb = _model.encode(text, normalize_embeddings=True, show_progress_bar=False)
        _embedding_cache[text] = emb
        if len(_embedding_cache) > _MAX_CACHE:
            _embedding_cache.popitem(last=False)
        return emb

def clear_embedding_cache():
    """Clear embedding cache."""
    with _cache_lock:
        _embedding_cache.clear()

def get_model() -> SentenceTransformer:
    """Get the shared model instance."""
    return _model

# ==========================================================
# NORMALIZATION MAPS
# ==========================================================

SPOKEN_CONTRACTIONS = {
    "gonna": "going to", "wanna": "want to", "gotta": "got to",
    "lemme": "let me", "gimme": "give me", "kinda": "kind of",
    "sorta": "sort of", "lotsa": "lots of", "outta": "out of",
    "dunno": "do not know", "hafta": "have to", "coulda": "could have",
    "shoulda": "should have", "woulda": "would have", "mighta": "might have",
    "musta": "must have", "couldve": "could have", "shouldve": "should have",
    "wouldve": "would have", "mightve": "might have",
    "im": "i am", "ive": "i have",
    "thats": "that is", "whats": "what is", "whos": "who is",
    "whens": "when is", "wheres": "where is", "whys": "why is",
    "hows": "how is", "theres": "there is", "heres": "here is",
    "dont": "do not", "doesnt": "does not", "didnt": "did not",
    "wont": "will not", "wouldnt": "would not", "couldnt": "could not",
    "shouldnt": "should not", "cant": "cannot", "isnt": "is not",
    "arent": "are not", "wasnt": "was not", "werent": "were not",
    "hasnt": "has not", "havent": "have not", "hadnt": "had not",
    "mustnt": "must not", "neednt": "need not",
    "youll": "you will",
    "theyll": "they will", "lets": "let us",
    "yall": "you all", "aint": "is not",
    "don't": "do not", "doesn't": "does not", "didn't": "did not",
    "won't": "will not", "wouldn't": "would not", "couldn't": "could not",
    "shouldn't": "should not", "can't": "cannot", "isn't": "is not",
    "aren't": "are not", "wasn't": "was not", "weren't": "were not",
    "hasn't": "has not", "haven't": "have not", "hadn't": "had not",
    "mustn't": "must not", "needn't": "need not",
    "i'm": "i am", "i've": "i have",
    "that's": "that is", "what's": "what is", "who's": "who is",
    "when's": "when is", "where's": "where is", "why's": "why is",
    "how's": "how is", "there's": "there is", "here's": "here is",
    "you'll": "you will", "they'll": "they will", "let's": "let us",
    "y'all": "you all",
}

COMMON_TYPOS = {
    "lite": "light", "lightss": "lights", "fann": "fan",
    "lght": "light", "lgts": "lights", "fna": "fan",
    "temp": "temperature", "temprature": "temperature",
    "temperture": "temperature", "brightness": "brightness",
    "brighness": "brightness", "vol": "volume",
    "volum": "volume", "loudr": "louder",
    "quite": "quiet", "curt": "curtain", "curtins": "curtains",
    "curtian": "curtain", "curtians": "curtains",
    "bedrom": "bedroom", "bathrom": "bathroom",
    "kitchin": "kitchen", "livin": "living",
    "musik": "music", "musc": "music",
    "plz": "please", "pls": "please",
    "turn of": "turn off", "switch of": "switch off",
}

# ==========================================================
# IMPLICIT INTENT PATTERNS
# ==========================================================

IMPLICIT_INTENTS = {
    "music": [
        "i am bored", "i'm bored", "im bored", "i am feeling bored",
        "i want to relax", "i need to relax", "i need some music",
        "i feel like listening to something", "it is too quiet",
        "it's too quiet", "too quiet in here", "this place is dead",
        "i need some tunes", "something to listen to",
        "i need background music", "i want to hear something",
        "i want to listen to something", "put on something good",
        "lets have some music", "let's have some music",
        "i feel like singing", "i want to sing",
        "entertain me", "i need entertainment",
        "i want to dance", "i feel like dancing",
        "i need a song", "give me a song",
        "recommend me something", "suggest something to listen to",
        "i am in the mood for music", "i want to groove",
        "start the party", "let's get this party started",
        "i want a mood boost", "i need cheering up",
        "cheer me up with music", "i am feeling sad play something",
        "i need a pick me up", "i had a bad day play something nice",
        "music will fix my mood", "some vibes please",
        "drop some beats", "make my day with music",
        "i want to vibe", "i need good vibes",
        "spice up the room with music", "this needs a soundtrack",
        "every moment needs music", "life needs a background score",
        "set the mood", "ambience please",
        "i need a distraction", "take my mind off things",
        "let me escape with music",
        "i feel like nostalgia", "take me back with music",
        "i miss the old days play something",
        "road trip vibes", "chill vibes only",
        "i need a beat", "give me rhythm",
        "i want to feel the music", "music makes everything better",
        "a day without music is wasted", "music is life",
        "i crave music", "my ears need feeding",
        "i am in a musical mood", "feeling musical today",
        "blindfold me and play something nice",
        "surprise me with a song", "play something i have never heard",
        "expand my musical horizons", "educate my ears",
        "i want a music suggestion", "recommend a track",
        "play unstoppable", "play happy", "play hello",
        "play someone like you", "play rolling in the deep",
        "play blinding lights", "play save your tears", "play starboy",
        "play lost in the fire", "play sidewalks", "play dark times",
        "play party monster", "play scorpion", "play dakiti",
        "play sad but true", "play superheroes", "play stan", "play zeze",
        "play fire meet gasoline", "play one",
        "play blowin in the wind", "play rehab",
        "play when the party is over", "play show must go on",
        "play poker face", "play bad romance",
        "play apologize", "play mockinbird",
        "play i love fortnite",
    ],
    "home_control": [
        "i am cold", "i'm cold", "im cold", "i am feeling cold",
        "it is cold in here", "it's cold in here", "too cold",
        "i am freezing", "i'm freezing", "freezing in here",
        "i am hot", "i'm hot", "im hot", "i am feeling hot",
        "it is hot", "it's hot", "it is hot in here", "it's hot in here", "too hot",
        "i am sweating", "i'm sweating",
        "it is too warm", "it's too warm", "it is too hot",
        "it is dark in here", "it's dark in here", "too dark",
        "i cannot see", "i can't see", "i cant see", "cannot see", "can't see", "cant see",
        "it is too bright", "it's too bright",
        "it is stuffy in here", "it's stuffy in here",
        "i cannot breathe", "i can't breathe", "cannot breathe",
        "it is noisy", "it's noisy", "too noisy",
        "i am trying to sleep", "i need silence",
        "i am going to sleep", "going to bed",
        "i am leaving", "i'm leaving", "im leaving",
        "i am going out", "i'm going out",
        "goodnight", "good night", "night night",
        "wake me up", "good morning",
        "i am hungry", "i'm hungry",
        "i want to cook", "i need to cook",
        "it smells bad", "it stinks in here",
        "i am tired", "i'm tired",
        "i need to focus", "i need to concentrate",
        "movie time", "time for a movie",
        "i want to watch something",
        "it is humid", "too humid", "it is too humid",
        "it is dry", "too dry", "the air is dry",
        "my throat is dry", "i feel dehydrated",
        "the room feels damp", "it is musty in here",
        "there is a draft", "i feel a draft",
        "my eyes are dry", "i cannot sleep", "cannot sleep",
        "it is freezing in here", "it is an oven in here",
        "i am roasting", "i am dying of heat",
        "i am shivering", "my teeth are chattering",
        "blinding me with light", "i am blinded",
        "the sunlight is too strong", "too much glare",
        "i need fresh air", "air out the room",
        "ventilate this place", "it needs airing",
        "power saving mode", "save electricity",
        "energy saving time", "reduce consumption",
        "i am leaving the house", "i am home",
        "i just got home", "i am back",
        "arriving home", "leaving for work",
        "going on vacation", "coming back from vacation",
        "i have guests coming", "guests are here",
        "it is date night", "romantic evening",
        "dinner party tonight", "having a party",
        "cleaning day", "time to clean",
        "i need to study", "study time",
        "workout time", "time to exercise",
        "yoga time", "meditation time",
        "reading time", "i want to read",
        "nap time", "time for a nap",
        "my back hurts from this chair", "i need ambience",
        "i am scared", "i feel unsafe",
        "i heard a noise", "what was that sound",
        "is anyone there", "i am home alone",
        "i have a headache", "my head hurts",
        "i feel sick", "i am not feeling well",
    ],
}

# ==========================================================
# NEGATION HANDLING
# ==========================================================

NEGATION_PREFIXES = [
    "don't", "do not", "dont", "doesn't", "does not", "doesnt",
    "didn't", "did not", "didnt", "won't", "will not", "wont",
    "wouldn't", "would not", "wouldnt", "shouldn't", "should not", "shouldnt",
    "couldn't", "could not", "couldnt", "can't", "cannot", "cant",
    "isn't", "is not", "isnt", "aren't", "are not", "arent",
    "wasn't", "was not", "wasnt", "weren't", "were not", "werent",
    "hasn't", "has not", "hasnt", "haven't", "have not", "havent",
    "hadn't", "had not", "hadnt", "never", "no", "not",
    "quit", "cease",
]

ACTION_INVERSION_MAP = {
    "on": "off", "off": "on",
    "increase_brightness": "decrease_brightness",
    "decrease_brightness": "increase_brightness",
    "increase_volume": "decrease_volume",
    "decrease_volume": "increase_volume",
    "mute": "unmute", "unmute": "mute",
    "increase_speed": "decrease_speed",
    "decrease_speed": "increase_speed",
    "set_temperature": "set_temperature",
    "open": "close", "close": "open",
    "lock": "unlock", "unlock": "lock",
    "play": "pause", "pause": "play",
}

# ==========================================================
# INTENT EXAMPLES
# ==========================================================

intent_examples = {
    "music": [
        "play music", "play a song", "play spotify", "play apple music",
        "play my playlist", "play believer", "play shape of you",
        "play talking to the moon", "listen to music", "put on music",
        "play imagine dragons", "play the weeknd", "play arijit singh",
        "start music", "play my favourite song", "i want to hear a song",
        "i want to listen to music", "can you play a song", "please play music",
        "play some tunes", "play something good", "put on some music",
        "turn on the music", "start the music", "crank up the music",
        "i want to hear some music", "play me a song", "play my liked songs",
        "shuffle my playlist", "play the radio", "play some jazz",
        "play relaxing music", "put on some beats", "drop some tracks",
        "fire up some music", "spin some tunes", "play my discover weekly",
        "play my release radar", "play my daily mix", "play my liked songs",
        "queue up this song", "add this to my queue", "play it next",
        "play this later", "save this song", "add to my playlist",
        "create a new playlist", "make a playlist called", "rename my playlist",
        "delete my playlist", "share this song", "what song is this",
        "who sings this song", "skip this track", "skip this song",
        "i love this song", "i hate this song", "play it again",
        "play that song from earlier", "play something from my library",
        "play songs by ed sheeran", "play an album by coldplay",
        "play some 90s music", "play something from the 80s",
        "play workout music", "play study music", "play sleep music",
        "play meditation music", "play focus music", "play party music",
        "play dinner music", "play background music",
        "play calm", "play chill", "play country", "play edm",
        "play rnb", "play drum and bass", "play energetic", "play live",
        "play peaceful", "play relaxing", "play instrumental",
        "play the top hits", "play today's top songs",
        "play the billboard hot 100", "play my recently played",
        "shuffle my library", "shuffle everything",
        "play this on repeat", "loop this song", "repeat this track",
        "play music in the living room", "play music everywhere",
        "play on the patio speakers", "play through the whole house",
        "recommend me something to listen to",
        "what should i listen to", "suggest a song for me",
        "play something i would like",
        "i want to discover new music", "find me new songs",
        "play music like this", "play more songs like this",
        "resume music", "resume where i left off", "continue my playlist",
        "play my audiobook", "play my podcast",
        "play the next episode", "go to the next chapter",
        "rewind 15 seconds", "fast forward 30 seconds",
        "go back 10 seconds", "skip ahead 20 seconds",
        "play the previous track", "go to the next song",
        "what is the most popular song right now",
        "what song is trending on tiktok",
        "show me the lyrics", "what are the lyrics to this song",
        "i want to sing along", "play a karaoke version",
        "i need a beat to dance to",
        "something with a great bass drop",
        "give me those loud electric guitar riffs",
        "i need vocal warmup songs",
        "i want to hear that violin part",
        "can you find the song that goes like",
        "there is this tune stuck in my head",
        "what is that one song that everyone is talking about",
        "do you know that viral audio",
        "surprise me with something from your collection",
        "play the radio but only good stuff",
        "i want to discover underground artists",
        "show me something i have never heard before",
        "recommend a deep cut",
        "give me album recommendations",
        "i miss the music from last decade",
        "take me back to the 2000s",
        "i am in a nostalgic mood today",
        "i need a song that matches my vibe right now",
        "find me something that hits different",
        "i want music that makes me feel like i am in a movie",
        "something to cry to",
        "something to scream in the car",
        "i need hype music to get ready",
        "calm me down with some instrumentals",
        "i need white noise to sleep",
        "play something my mom would like",
        "find a song for my road trip playlist",
        "i want a song for my workout",
        "give me study music without lyrics",
        "i want the background score of my life",
        "match the music to my mood",
        "read my mood and play something",
        "throw on some lofi hip hop",
        "i am feeling jazzy today",
        "drop a classic rock anthem",
        "spin something from the 90s",
        "play that tiktok song everyone uses",
        "is there a remix of this",
        "do you have the acoustic version",
        "find the original version of this cover",
        "i like this artist show me more like them",
        "if i like the weeknd who else would i like",
        "build me a playlist based on my taste",
        "categorize my playlist by mood",
    ],
    "home_control": [
        "turn on the lights", "turn off the lights", "switch on the fan",
        "switch off the fan", "set ac to 22 degrees", "make room cooler",
        "make room warmer", "increase brightness", "decrease brightness",
        "brighten the room", "dim the lights", "dim the room",
        "open curtains", "close curtains", "increase fan speed",
        "reduce fan speed", "turn on television", "turn off television",
        "mute the system", "unmute the system", "restart the router",
        "open the gate", "close the gate", "water the plants",
        "start coffee machine", "brew some coffee", "make me coffee",
        "increase volume", "decrease volume", "volume up", "volume down",
        "turn it up", "turn it down", "make it louder", "make it quieter",
        "set the thermostat", "adjust the temperature", "turn on heater",
        "turn off heater", "turn on ac", "turn off ac",
        "turn on the lights in the bedroom",
        "turn off all lights", "turn everything off",
        "turn on the kitchen light", "turn off the bathroom fan",
        "set the bedroom light to 50 percent",
        "dim the living room lights", "brighten the kitchen",
        "close all curtains", "open all windows",
        "lock the door", "unlock the door",
        "lock the front door", "unlock the back door",
        "lock all doors", "close the garage", "open the garage door",
        "turn on the coffee maker", "brew a cup",
        "start the dishwasher", "run the washing machine",
        "start the dryer", "turn on the vacuum cleaner",
        "start the robot vacuum", "clean the floor",
        "vacuum the living room", "mop the bathroom floor",
        "turn on the air purifier", "turn on the humidifier",
        "turn on the dehumidifier", "start the space heater",
        "cool the room", "warm the room", "heat up the room",
        "lower the temperature", "raise the temperature",
        "set the temperature to 72", "set it to 25 degrees",
        "turn on the fan in the bedroom",
        "turn off the ac in the living room",
        "switch on the hallway light",
        "turn on the garden lights", "turn off the porch light",
        "set the mood lights", "change light color",
        "turn on night mode", "set the lights to warm",
        "switch to cool lighting", "dim the bedroom lights",
        "set the thermostat to 72 degrees",
        "check the thermostat", "what is the temperature",
        "turn on the sprinklers", "water the lawn",
        "start the irrigation system",
        "open the garage door", "close the blinds",
        "raise the blinds", "lower the curtains",
        "turn on the tv", "turn off the television",
        "switch to hdmi 1", "change the input",
        "mute the tv", "unmute the speaker",
        "restart the modem", "reboot the wifi",
        "check the internet", "run a speed test",
        "arm the security system", "disarm the alarm",
        "enable night mode", "set vacation mode",
        "turn on the cameras", "show me the front door",
        "feed the cat", "feed the dog",
        "start the pool pump", "turn on the spa",
        "turn on the fireplace", "turn on the bidet",
        "turn on the exhaust fan", "turn on the geyser",
        "increase the fan speed in the bedroom",
        "turn off all the lights in the house",
        "turn on the bedroom ac",
        "turn on the bathroom light",
        "turn on the radio", "turn off the radio",
        "turn on the speakers", "turn off the speakers",
        "turn on the sound system", "turn off the sound system",
        "turn on the amplifier", "turn off the amplifier",
        "turn on the fridge", "turn on the refrigerator",
        "turn on the microwave", "turn off the microwave",
        "are the lights on", "did i leave the garage open",
        "is the front door locked", "what is the temperature in here",
        "is anyone at the front door", "did someone ring the bell",
        "check if the windows are closed",
        "any motion in the backyard",
        "turn everything off i am leaving",
        "goodnight house",
        "i am home set the welcome scene",
        "going to bed lock everything",
        "lights off in 10 minutes",
        "schedule the porch light at sunset",
        "set a timer for the coffee maker",
        "wake me up at 6 with sunrise lights",
        "it is too dark i cannot read",
        "the room is freezing turn up the heat",
        "why is it so hot in here",
        "i am sweating can you fix it",
        "this room smells stuffy",
        "i need more light to cook",
        "it is blinding me in here",
        "can you see anything in this darkness",
        "make it cozier in here",
        "i want a warm glow not harsh light",
        "set the vibe for a dinner party",
        "give me movie theater mode",
        "i am going to nap make it dark",
        "work mode lights please",
        "focus mode activate",
        "i am leaving for vacation shut everything down",
        "no one is home save power",
        "energy saving mode",
        "lights when i walk in",
        "follow me lighting",
        "turn off everything except the bedroom",
        "why is the ac running with windows open",
        "is the coffee ready",
        "brew me a fresh cup",
        "water the plants before it gets dark",
        "feed the cat her dinner",
        "lock up when i leave",
        "unlock the door i am coming in",
        "let the dog out",
        "start the car it is cold outside",
        "preheat the oven to 375",
        "is the laundry done yet",
        "how much time is left on the dryer",
        "start the dishwasher after dinner",
        "did i turn off the stove",
        "check if the garage door is closed",
        "play the news on the tv",
        "put on netflix",
        "switch to the playstation",
        "mute the commercials",
        "go back 30 seconds i missed that",
        "turn on subtitles i cannot hear",
        "broadcast that everyone come to dinner",
        "tell the kids dinner is ready",
        "set the mood for a party",
        "party mode on",
        "i am working from home do not disturb",
        "quiet hours until morning",
        "nobody is home simulate presence",
        "vacation mode on",
        "arm the alarm when everyone leaves",
        "disarm the alarm i am home",
        "show me who is at the door",
        "is there a package at the door",
        "did the mail arrive yet",
        "record the front gate 24 7",
        "keep an eye on the backyard",
        "save that camera clip from last night",
        "what is the air quality like",
        "is it going to rain should i close the windows",
        "check the humidity in the basement",
        "test the smoke alarm",
        "why is the carbon monoxide detector beeping",
        "is there a water leak anywhere",
        "any doors left open",
        "close the skylight it looks like rain",
        "open the windows for fresh air",
        "ventilate the kitchen after cooking",
        "cool down the bedroom before i sleep",
        "warm up the bathroom for my shower",
        "adjust the blinds so the sun does not hit my screen",
        "tilt the blinds for privacy",
        "bring in the robot vacuum",
        "clean the living room i spilled something",
        "vacuum under the sofa",
        "mop the kitchen floor",
        "turn on the garden lights for the evening",
        "start the sprinklers at 6 am",
        "water the lawn",
        "turn off the pool pump its loud",
        "check the pool temperature",
        "heat the spa i want to soak",
    ],
    "question": [
        "what is gravity", "who is albert einstein",
        "how does wifi work", "why is the sky blue",
        "tell me today's date", "what time is it",
        "who invented the computer", "what is quantum computing",
        "what is artificial intelligence", "explain black holes",
        "what is the capital of france", "what is the meaning of life",
        "what is the speed of light", "how tall is mount everest",
        "tell me a fun fact", "tell me a joke",
        "how do airplanes fly", "what is the weather today",
        "what is the weather like", "is it going to rain today",
        "what is the temperature outside", "what is the forecast",
        "tell me the news", "what is the latest news",
        "what is my schedule today", "what appointments do i have",
        "what is on my calendar", "remind me of my events today",
        "what is the stock market doing", "what is the price of bitcoin",
        "define photosynthesis", "what does apropos mean",
        "how do you spell necessary", "what is the synonym of happy",
        "translate hello to spanish", "how do you say thank you in french",
        "what is 2 plus 2", "what is the square root of 144",
        "calculate 15 percent of 200", "solve this math problem",
        "who is the president", "who is the prime minister of india",
        "what is the population of the world", "where is the eiffel tower",
        "when was the great wall built", "what is the longest river",
        "what is the highest mountain", "what is the deepest ocean",
        "how many bones are in the human body", "why do we dream",
        "how much sleep do i need", "explain climate change",
        "how do vaccines work", "what is the theory of relativity",
        "tell me about the solar system", "what causes earthquakes",
        "how do volcanoes erupt", "what is a black hole",
        "how big is the universe", "what is dark matter",
        "how does the internet work", "what is encryption",
        "how does a computer work", "what is a cpu",
        "what is ram", "what is an ip address",
        "what is blockchain", "what is a cryptocurrency",
        "what is the best programming language",
        "how do i learn to code", "what is python used for",
        "how does gps work", "what is bluetooth",
        "what is 5g technology", "how do self driving cars work",
        "tell me about ancient rome",
        "what happened in 1492", "who built the pyramids",
        "who was cleopatra", "what was the industrial revolution",
        "who invented the telephone", "who invented the light bulb",
        "tell me about world war 2",
        "what is the tallest building in the world",
        "how far is the moon", "how old is the earth",
        "what is the boiling point of water",
        "how does photosynthesis work", "explain how an engine works",
        "how does a rocket work", "what is nuclear fusion",
        "how do batteries work", "what is renewable energy",
        "give me a brain teaser", "tell me a riddle",
        "what is the answer to life the universe and everything",
        "why is the ocean salty", "what causes a rainbow",
        "why do leaves change color",
        "play chess", "play football", "play a game",
        "play with me", "play basketball", "play cricket",
        "play tennis", "play cards", "play video games",
        "play hide and seek", "play a sport",
        "how do you play chess", "how to play piano",
        "how to play guitar", "teach me to play chess",
        "who is elon musk", "who is isaac newton",
        "tell me about nikola tesla", "tell me about marie curie",
        "who is stephen hawking", "who is charles darwin",
        "tell me about issac newton discoveries",
        "tell me about the roman empire",
        "what caused the french revolution",
        "who was napoleon", "tell me about the cold war",
        "who won world war 2",
        "what was the renaissance", "tell me about ancient greece",
        "who was alexander the great", "tell me about the silk road",
        "what is the history of the internet",
        "tell me about the moon landing",
        "what happened to the titanic",
        "tell me about the bermuda triangle",
        "how was the great wall of china built",
        "what is the meaning of dreams",
        "why do we yawn", "why do we hiccup",
        "why do we blush", "why do we have allergies",
        "why do we get goosebumps", "what causes deja vu",
        "why do we forget things", "how does memory work",
        "how does the human brain work",
        "what is consciousness", "what are emotions",
        "why do we cry", "why do we laugh",
        "explain the theory of evolution",
        "what is dna", "how does genetics work",
        "what is a gene", "what is crispr",
        "how do antibiotics work", "what is a virus",
        "how does the immune system work",
        "what is cancer", "how does chemotherapy work",
        "what is a calorie", "how does metabolism work",
        "what is a healthy diet", "how much water should i drink",
        "what are the benefits of exercise",
        "how does the heart work", "what is blood pressure",
        "how do the lungs work", "what is cholesterol",
        "how does the digestive system work",
        "what is the microbiome",
        "explain how the stock market works",
        "what is inflation", "what is gdp",
        "what is supply and demand", "what is a recession",
        "what is capitalism", "what is socialism",
        "what is a monopoly", "what is a stock",
        "what is a bond", "what is an etf",
        "what is a mutual fund", "what is a 401k",
        "how do taxes work", "what is compound interest",
        "what is the federal reserve", "how do banks work",
        "what is a mortgage", "what is a credit score",
        "what is the speed of sound",
        "how does radar work", "how does sonar work",
        "how does lidar work", "what is nanotechnology",
        "what is gene editing", "what is cloning",
        "what is a quantum computer", "what is machine learning",
        "what is deep learning", "what is neural network",
        "what is natural language processing",
        "what is computer vision", "what is robotics",
        "what is automation", "what is the internet of things",
        "what is cloud computing", "what is edge computing",
        "what is virtual reality", "what is augmented reality",
        "what is a smart home", "what is home automation",
        "how does facial recognition work",
        "how does voice recognition work",
        "how does google search work",
        "how does youtube recommend videos",
        "how does netflix recommend shows",
        "what is the algorithm",
        "explain how gps knows where i am",
        "how do airplanes stay in the air",
        "how do helicopters fly",
        "how do submarines work", "how do rockets launch",
        "how do satellites stay in orbit",
        "how does a microwave work",
        "how does a refrigerator work",
        "how does an air conditioner work",
        "how does a car engine work",
        "how does an electric car work",
        "how do solar panels work",
        "how do wind turbines work",
        "how does a nuclear power plant work",
        "what is the water cycle",
        "what is the carbon cycle",
        "what is the nitrogen cycle",
        "what is the food chain",
        "what are the layers of the atmosphere",
        "what are tectonic plates",
        "what causes tsunamis", "how do hurricanes form",
        "how do tornadoes form", "how does lightning work",
        "how is rain formed", "what is the greenhouse effect",
        "what is global warming", "what is ozone layer",
        "what are the northern lights",
        "what is a solar eclipse",
        "what is a lunar eclipse",
        "how far is the sun", "how big is the sun",
        "how many planets are in the solar system",
        "what is plut", "is pluto a planet",
        "how many moons does jupiter have",
        "what is the temperature on mars",
        "can humans live on mars",
        "what is a light year",
        "how many stars are in the galaxy",
        "what is a supernova", "what is a nebula",
        "are there aliens", "how big is the milky way",
        "what is the multiverse theory",
        "what is string theory",
        "what is the bond market doing",
        "what is the news today",
        "give me the headlines",
        "how do i make pancakes",
        "how do i cook pasta", "give me a recipe for pizza",
        "how do i make coffee", "how to brew the perfect cup of tea",
        "what is the recipe for chocolate cake",
        "how do i make scrambled eggs",
        "what is a good dinner idea", "suggest something for lunch",
        "how to make a smoothie", "how to cook rice",
        "how to season a cast iron pan",
        "what is the best way to store vegetables",
        "how to make french toast", "what to cook with chicken",
        "how to make biryani", "how to make pasta from scratch",
        "tell me about wine pairing",
        "how to make a margarita", "what is a good cocktail recipe",
        "recommend a book to read",
        "what is the best movie of all time",
        "what should i watch tonight",
        "recommend a tv series",
        "what is a good anime to watch",
        "tell me about a good movie",
        "what games should i play",
        "recommend a video game",
        "who won the super bowl",
        "who won the world cup",
        "who is the best football player",
        "what are the olympics",
        "how is cricket played", "explain the rules of football",
        "how does basketball scoring work",
        "how to play tennis", "explain the rules of rugby",
        "what is offside in football",
        "what is a grand slam in tennis",
        "how to meditate", "how to be happy",
        "how to be more productive",
        "how to manage stress",
        "how to sleep better",
        "what is the meaning of my name",
        "how to learn a new language",
        "how to save money",
        "how to invest money",
        "how to build a habit",
        "how to stay motivated",
        "how to be confident",
        "how to make friends",
        "how to apologize",
        "how to forgive someone",
        "how to deal with anxiety",
        "how to overcome fear",
        "how to start a business",
        "how to write a resume",
        "how to prepare for an interview",
        "how to negotiate salary",
        "why is the sky dark at night",
        "why do cats purr", "why do dogs bark",
        "why do birds sing", "why do fish swim in schools",
        "why do bees make honey",
        "why do spiders spin webs",
        "why is fire hot", "why is ice slippery",
        "why does water freeze",
        "why does the sun rise in the east",
        "why do we have seasons",
        "why is the sea blue",
        "why do onions make you cry",
        "why does food spoil",
        "why does metal rust",
        "why do we age", "why do people snore",
        "why do we have eyebrows",
        "why do we have fingerprints",
        "why do we dream in color",
        "how to tie a tie", "how to whistle",
        "how to snap your fingers",
        "how to do a backflip", "how to juggle",
        "how to solve a rubix cube",
        "how to fold a fitted sheet",
        "how to change a tire",
        "how to jump start a car",
        "how to swim", "how to ride a bike",
        "how to cook an omelette",
        "how to sew a button",
        "how to read a map",
        "how to read faster",
        "how to write better",
        "how to speak confidently",
        "how to negotiate",
        "how to make decisions",
        "how to set goals",
        "how to be a good leader",
        "how to work in a team",
        "how to handle criticism",
        "tell me something i do not know",
        "give me some life advice",
        "what is a good quote",
        "inspire me", "motivate me",
        "tell me something interesting",
        "give me a random fact",
        "entertain me with trivia",
        "who was the first person on earth",
        "what is the oldest civilization",
        "how were the pyramids built",
        "who wrote the bible",
        "what is the meaning of 42",
        "who wrote romeo and juliet",
        "who wrote hamlet",
        "who wrote the odyssey",
        "where is the great barrier reef",
        "where is the amazon rainforest",
        "where is the taj mahal",
        "play poker", "play guitar", "play piano",
        "play hide and seek", "play minecraft", "play fortnite",
        "play the guitar", "play the piano", "play a prank",
        "play drums", "play trumpet", "play the drums",
        "will you play a game with me",
        "can you play a game with me",
        "who wrote romeo and juliet", "who wrote the odyssey",
        "who wrote harry potter", "who directed inception",
        "who painted the mona lisa", "who composed moonlight sonata",
        "who founded microsoft", "who invented the telephone",
        "where is the taj mahal", "where is the eiffel tower",
        "where is the amazon rainforest", "where are the pyramids",
        "where is stonehenge", "where is the colosseum",
        "what causes earthquakes", "what makes thunder",
        "what is the tallest building", "what is the longest river",
        "how do helicopters fly", "how do submarines work",
        "how does the internet work", "how does a microwave work",
        "when was the telephone invented", "when did world war 2 end",
        "when was rome built", "when was the first computer made",
        "why do we dream", "why is the sky blue",
        "why do cats purr", "why do we yawn",
        "tell me about black holes", "tell me about the solar system",
        "tell me about the roman empire", "explain how engines work",
        "explain how rockets work", "describe the water cycle",
        "what does apropos mean", "how do you spell necessary",
        "define photosynthesis", "what is the synonym of happy",
        "who are you", "how are you", "can you see me",
    ],
}

# ==========================================================
# DEVICE EXAMPLES
# ==========================================================

device_examples = {
    "lights": ["light", "lights", "lamp", "bulb", "ceiling light",
               "desk lamp", "floor lamp", "night light", "led strip",
               "chandelier", "wall sconce", "spotlight", "floodlight",
               "reading lamp", "bedside lamp", "table lamp",
               "bedroom light", "kitchen light", "hall light",
               "porch light", "garden light", "cabinet light",
               "recessed light", "vanity light", "rope light",
               "undercabinet light", "track light", "pendant light",
               "lava lamp", "fairy lights", "christmas lights",
               "mood light", "accent light", "dimmable light",
               "smart bulb", "rgb light", "lantern", "candle",
               "led lamp", "halogen light"],
    "fan": ["fan", "ceiling fan", "table fan", "wall fan",
            "exhaust fan", "pedestal fan", "tower fan",
            "standing fan", "desk fan", "bathroom fan",
            "kitchen exhaust fan", "range hood", "attic fan",
            "window fan", "box fan", "oscillating fan",
            "whole house fan", "industrial fan", "high velocity fan",
            "blower", "air circulator", "misting fan", "solar fan",
            "inline fan", "duct fan"],
    "ac": ["ac", "air conditioner", "air conditioning", "cooler",
           "hvac", "thermostat", "window ac", "portable ac",
           "split ac", "central ac", "mini split", "heat pump",
           "inverter ac", "aircon", "ducted ac", "cassette ac",
           "floor mounted ac", "multi split ac", "vr system",
           "chiller", "cooling tower", "evaporative cooler",
           "swamp cooler"],
    "curtains": ["curtain", "curtains", "blinds", "shades",
                 "drapes", "drapery", "roman shades", "roller blinds",
                 "venetian blinds", "vertical blinds",
                 "blackout curtains", "sheer curtains",
                 "window coverings", "window blinds",
                 "motorized curtains", "smart blinds",
                 "honeycomb shades", "cellular shades",
                 "plantation shutters", "shutters",
                 "curtain track", "curtain rod", "valance",
                 "cornice", "window film", "sun screen"],
    "tv": ["tv", "television", "smart tv", "display", "screen",
           "flat screen", "led tv", "oled tv", "television set",
           "qled tv", "8k tv", "4k tv", "hd tv", "curved tv",
           "qlcd tv", "mini led tv", "projector tv", "laser tv"],
    "speaker": ["speaker", "speakers", "sound system", "soundbar",
                "home theater", "surround sound", "bluetooth speaker",
                "wireless speaker", "smart speaker", "subwoofer",
                "bookshelf speaker", "tower speaker",
                "center channel", "party speaker",
                "ceiling speaker", "wall speaker", "outdoor speaker",
                "portable speaker", "waterproof speaker",
                "woofer", "tweeter", "amplifier", "receiver",
                "google home", "alexa", "echo", "homepod",
                "sonos", "jbl speaker", "boombox"],
    "gate": ["gate", "main gate", "driveway gate", "sliding gate",
             "swing gate", "garden gate", "front gate", "back gate",
             "pedestrian gate", "automatic gate", "electric gate",
             "wrought iron gate", "wooden gate", "bifold gate",
             "telescopic gate", "boom barrier", "turnstile",
             "security gate"],
    "plants": ["plants", "plant", "garden", "lawn", "flowers",
               "indoor plants", "potted plants", "succulents",
               "garden bed", "vegetable garden", "herbs",
               "bonsai", "fern", "cactus", "rose bush",
               "hedge", "shrub", "tree", "sapling",
               "hydroponic system", "aerogarden", "planter",
               "flower bed", "raised bed", "compost bin"],
    "coffee_machine": ["coffee machine", "coffee maker", "espresso machine",
                       "coffee", "brewing machine", "drip coffee maker",
                       "keurig", "nespresso", "cappuccino machine",
                       "latte machine", "coffee grinder",
                       "french press", "pour over", "aeropress",
                       "moka pot", "percolator", "cold brew maker",
                       "bean grinder", "coffee roaster",
                       "automatic espresso machine"],
    "heater": ["heater", "space heater", "room heater", "oil heater",
               "panel heater", "fan heater", "wall heater",
               "water heater", "geyser", "towel warmer",
               "baseboard heater", "radiator", "convection heater",
               "infrared heater", "quartz heater", "halogen heater",
               "ceramic heater", "micathermic heater",
               "gas heater", "propane heater", "kerosene heater",
               "boiler", "furnace", "heat lamp", "underfloor heating",
               "heated towel rail", "immersion heater"],
    "humidifier": ["humidifier", "vaporizer", "cool mist humidifier",
                   "warm mist humidifier", "ultrasonic humidifier",
                   "evaporative humidifier", "steam humidifier",
                   "central humidifier", "whole house humidifier",
                   "essential oil diffuser", "aroma diffuser",
                   "room humidifier"],
    "dehumidifier": ["dehumidifier", "dehumidify", "moisture absorber",
                     "air drier", "desiccant dehumidifier",
                     "compressor dehumidifier", "basement dehumidifier",
                     "whole house dehumidifier"],
    "vacuum": ["vacuum", "vacuum cleaner", "robot vacuum", "roomba",
               "stick vacuum", "handheld vacuum", "carpet cleaner",
               "floor scrubber", "steam cleaner", "canister vacuum",
               "upright vacuum", "wet dry vacuum", "shop vac",
               "central vacuum", "cordless vacuum",
               "mop vacuum combo", "sweeper", "dust buster",
               "carpet shampooer", "extractor"],
    "washer": ["washing machine", "washer", "clothes washer",
               "laundry machine", "front loader", "top loader",
               "combo washer dryer", "portable washer",
               "commercial washer", "washing machine"],
    "dryer": ["dryer", "clothes dryer", "tumble dryer", "laundry dryer",
              "ventless dryer", "heat pump dryer",
              "condenser dryer", "commercial dryer",
              "drying rack", "clothesline"],
    "camera": ["camera", "security camera", "cctv", "ip camera",
               "doorbell camera", "baby monitor", "webcam",
               "outdoor camera", "indoor camera", "motion camera",
               "ptz camera", "bullet camera", "dome camera",
               "wireless camera", "night vision camera",
               "floodlight camera", "smart camera", "dash cam",
               "action camera", "dslr", "mirrorless camera",
               "trail camera", "doorbell cam"],
    "door_lock": ["door lock", "smart lock", "electronic lock",
                  "keyless lock", "digital lock", "deadbolt",
                  "fingerprint lock", "keypad lock",
                  "front door lock", "main door lock",
                  "bluetooth lock", "wi-fi lock", "zigbee lock",
                  "z wave lock", "mortise lock", "rim lock",
                  "padlock", "combination lock", "biometric lock",
                  "face recognition lock", "iris lock"],
    "garage_door": ["garage door", "garage", "garage door opener",
                    "garage door motor", "sectional door",
                    "roll up door", "tilt door", "garage remote"],
    "sprinkler": ["sprinkler", "sprinkler system", "irrigation",
                  "lawn sprinkler", "watering system",
                  "drip irrigation", "soaker hose",
                  "oscillating sprinkler", "rotary sprinkler",
                  "impact sprinkler", "pop up sprinkler",
                  "sprinkler valve", "sprinkler controller",
                  "smart irrigation"],
    "alarm_system": ["alarm", "alarm system", "security alarm",
                     "burglar alarm", "security system", "home alarm",
                     "intrusion detection", "panic alarm",
                     "fire alarm", "smoke alarm", "siren",
                     "glass break detector", "motion detector",
                     "alarm panel", "keypad", "control panel",
                     "safety system"],
    "pet_feeder": ["pet feeder", "cat feeder", "dog feeder",
                   "automatic pet feeder", "fish feeder",
                   "bird feeder", "pet fountain", "water dispenser",
                   "treat dispenser", "pet door", "dog door",
                   "cat door", "pet camera"],
    "projector": ["projector", "video projector", "home theater projector",
                  "projection screen", "beamer",
                  "short throw projector", "ultra short throw projector",
                  "laser projector", "dlp projector", "lcd projector",
                  "portable projector", "mini projector",
                  "cinema projector", "projector screen"],
    "computer": ["computer", "desktop", "pc", "laptop", "notebook",
                 "workstation", "mac", "macbook",
                 "chromebook", "ultrabook", "gaming pc",
                 "all in one", "thin client", "server",
                 "raspberry pi", "nuc", "mini pc",
                 "tablet", "ipad", "surface"],
    "printer": ["printer", "multifunction printer", "laser printer",
                "inkjet printer", "scanner", "3d printer",
                "photo printer", "label printer", "receipt printer",
                "thermal printer", "dot matrix printer",
                "plotter", "all in one printer", "fax machine",
                "copier", "photocopier"],
    "monitor": ["monitor", "computer monitor", "display", "screen",
                "curved monitor", "ultrawide monitor",
                "gaming monitor", "touchscreen monitor",
                "portable monitor", "secondary monitor",
                "4k monitor", "hdmi monitor", "displayport monitor"],
    "kettle": ["kettle", "electric kettle", "hot water dispenser",
               "water boiler", "temperature controlled kettle",
               "gooseneck kettle", "travel kettle",
               "glass kettle", "stainless steel kettle"],
    "blender": ["blender", "juicer", "mixer", "food processor",
                "smoothie maker", "hand blender", "immersion blender",
                "stand mixer", "hand mixer", "dough mixer",
                "citrus juicer", "slow juicer", "masticating juicer",
                "centrifugal juicer", "food chopper",
                "meat grinder", "spiralizer"],
    "oven": ["oven", "microwave", "microwave oven", "toaster oven",
             "convection oven", "smart oven", "wall oven",
             "double oven", "convection microwave", "speed oven",
             "air fryer oven", "toaster", "toaster oven combo",
             "countertop oven", "bread maker"],
    "ev_charger": ["ev charger", "electric vehicle charger", "car charger",
                   "ev charging station", "tesla charger",
                   "level 2 charger", "evse", "charging cable",
                   "wall charger", "portable ev charger",
                   "fast charger", "dc fast charger",
                   "car charging port", "charging dock"],
    "pool": ["pool", "swimming pool", "pool pump", "pool heater",
             "pool filter", "hot tub", "spa",
             "pool light", "pool cover", "pool cleaner",
             "robotic pool cleaner", "pool skimmer",
             "salt water system", "chlorinator", "pool timer",
             "jacuzzi", "whirlpool", "plunge pool",
             "infinity pool", "lap pool"],
    "bidet": ["bidet", "bidet seat", "washlet", "smart bidet",
              "smart toilet", "bidet spray", "handheld bidet",
              "bidet attachment", "toilet seat bidet",
              "electronic bidet", "portable bidet",
              "toilet with bidet"],
    "sensor": ["sensor", "motion sensor", "door sensor", "window sensor",
               "temperature sensor", "humidity sensor",
               "light sensor", "water leak sensor", "flood sensor",
               "smoke detector", "co detector", "gas detector",
               "carbon monoxide detector", "smoke alarm",
               "glass break sensor", "vibration sensor",
               "pressure sensor", "ultrasonic sensor",
               "infrared sensor", "pir sensor", "contact sensor",
               "multisensor", "weather sensor",
               "soil moisture sensor", "rain sensor",
               "wind sensor", "air quality sensor"],
    "smart_plug": ["smart plug", "smart outlet", "smart switch",
                   "wifi plug", "zigbee plug", "smart socket",
                   "dimmer switch", "light switch", "smart dimmer",
                   "plug in switch", "wall switch",
                   "smart button", "smart relay"],
    "doorbell": ["doorbell", "smart doorbell", "video doorbell",
                 "wireless doorbell", "wired doorbell",
                 "doorbell chime", "doorbell camera",
                 "ring doorbell", "doorbell press"],
    "dishwasher": ["dishwasher", "dish washing machine",
                   "dish washer", "dishwashing machine",
                   "countertop dishwasher", "portable dishwasher",
                   "built in dishwasher", "drawer dishwasher"],
    "fridge": ["fridge", "refrigerator", "freezer", "cooler",
               "smart fridge", "french door fridge",
               "side by side fridge", "bottom freezer fridge",
               "top freezer fridge", "mini fridge", "wine cooler",
               "wine fridge", "beer fridge", "chest freezer",
               "upright freezer", "ice maker", "ice machine",
               "kegerator", "beverage cooler"],
    "stove": ["stove", "cooktop", "gas stove", "electric stove",
              "induction cooktop", "induction stove",
              "hob", "burner", "hot plate",
              "gas range", "electric range", "range",
              "cooker", "pressure cooker", "instant pot",
              "slow cooker", "crock pot", "rice cooker",
              "wok", "deep fryer"],
    "air_purifier": ["air purifier", "purifier", "air cleaner",
                     "air filter", "hepa purifier", "ionizer",
                     "air sterilizer", "uv air purifier",
                     "air sanitizer", "room purifier",
                     "whole house purifier", "air scrubber"],
    "smoke_detector": ["smoke detector", "smoke alarm", "fire alarm",
                       "fire detector", "heat detector",
                       "smoke sensor", "fire sensor"],
    "thermostat": ["thermostat", "smart thermostat", "digital thermostat",
                   "programmable thermostat", "nest",
                   "ecobee", "honeywell thermostat"],
    "shades": ["shade", "shades", "awning", "sun shade",
               "sunshade", "canopy", "pergola", "gazebo",
               "umbrella", "patio umbrella", "sun sail",
               "retractable awning", "roller shade",
               "solar shade", "blackout shade", "transparent shade"],
    "window": ["window", "windows", "skylight", "roof window",
               "sunroof", "jalousie", "casement window",
               "sliding window", "bay window", "bow window",
               "double hung window", "awning window",
               "hopper window", "tilt and turn window"],
    "fireplace": ["fireplace", "fire pit", "chimney",
                  "electric fireplace", "gas fireplace",
                  "ethanol fireplace", "bio ethanol fireplace",
                  "hearth", "fire screen"],
    "fountain": ["fountain", "water feature", "waterfall",
                 "fish pond", "koi pond", "pond pump",
                 "ornamental fountain", "wall fountain",
                 "tabletop fountain", "garden fountain"],
    "grill": ["grill", "barbecue", "bbq", "smoker",
              "gas grill", "charcoal grill", "electric grill",
              "pellet grill", "grill station",
              "pizza oven", "outdoor kitchen",
              "griddle", "flat top grill", "camp stove"],
    "sauna": ["sauna", "steam room", "steam bath",
              "infrared sauna", "dry sauna", "wet sauna",
              "finnish sauna", "barrel sauna"],
    "garage": ["garage", "garage area", "workshop",
               "tool shed", "storage shed", "car port"],
    "intercom": ["intercom", "intercom system", "door phone",
                 "video intercom", "audio intercom",
                 "gate intercom", "apartment intercom"],
    "evap_cooler": ["evaporative cooler", "swamp cooler", "desert cooler",
                    "air cooler", "portable air cooler",
                    "window evaporative cooler"],
    "water_pump": ["water pump", "sump pump", "well pump",
                   "water pressure pump", "booster pump",
                   "drain pump", "sewage pump"],
    "water_heater": ["water heater", "geyser", "tankless water heater",
                     "storage water heater", "solar water heater",
                     "heat pump water heater", "gas water heater",
                     "electric water heater", "instant water heater"],
    "water_filter": ["water filter", "water purifier", "ro system",
                     "reverse osmosis", "water softener",
                     "under sink filter", "countertop filter",
                     "whole house filter", "uv purifier",
                     "water dispenser", "water cooler"],
    "entertainment": ["streaming device", "chromecast", "roku",
                      "fire stick", "apple tv", "android tv",
                      "nvidia shield", "media player",
                      "blu ray player", "dvd player",
                      "game console", "xbox", "playstation",
                      "nintendo switch", "vr headset",
                      "steam deck", "gaming console"],
    "lock": ["lock", "deadbolt", "padlock", "combination lock",
             "key lock", "chain lock", "slide lock",
             "cam lock", "cabinet lock", "drawer lock",
             "sliding door lock", "window lock", "gate lock"],
    "alarm": ["alarm", "siren", "panic button", "emergency button",
              "medical alert", "fall detector"],
    "light_sensor": ["light sensor", "photocell", "dusk sensor",
                     "dawn sensor", "twilight sensor",
                     "ambient light sensor", "lux sensor"],
    "motion_sensor": ["motion sensor", "occupancy sensor",
                      "presence sensor", "pir sensor",
                      "microwave sensor", "dual tech sensor",
                      "area sensor", "movement detector",
                      "motion detector"],
    "leak_sensor": ["leak sensor", "water leak", "flood sensor",
                    "water detector", "moisture sensor",
                    "drip detector", "pipe leak sensor",
                    "flood detector"],
    "co_detector": ["carbon monoxide detector", "co detector",
                    "co alarm", "carbon monoxide alarm",
                    "co sensor"],
    "gas_detector": ["gas detector", "gas alarm", "natural gas detector",
                     "propane detector", "methane detector",
                     "lp gas alarm", "gas sensor",
                     "explosive gas detector"],
    "weather_station": ["weather station", "weather sensor",
                        "rain gauge", "anemometer",
                        "barometer", "hygrometer",
                        "thermometer", "weather clock"],
    "energy_meter": ["energy meter", "power meter", "electricity meter",
                     "smart meter", "energy monitor",
                     "power consumption monitor",
                     "solar meter", "watt meter"],
}

# ==========================================================
# ACTION KEYWORDS — keyword-first matching
# ==========================================================

ACTION_KEYWORDS = {
    "on": [
        "turn on", "switch on", "power on", "activate", "enable",
        "start", "start up", "boot", "wake", "ignite",
        "fire up", "turn the lights on", "lights on",
        "turn it on", "switch it on", "power it on",
        "wake up", "get going", "kickstart",
        "turn on the lights", "lights on please",
        "engage", "launch", "ignite", "on",
    ],
    "off": [
        "turn off", "switch off", "power off", "shut down", "shutdown",
        "deactivate", "disable", "stop", "kill", "terminate",
        "turn the lights off", "lights off", "power down",
        "shut it down", "shut off",
        "turn it off", "switch it off", "power it off",
        "turn off the lights", "lights out",
        "dismiss", "put to sleep", "hibernate",
        "cut power", "cut off", "disconnect", "off",
    ],
    "increase_brightness": [
        "increase brightness", "brighten", "make brighter",
        "raise brightness", "boost light", "lighten",
        "up the brightness", "brighten up", "more light",
        "turn up the brightness", "maximize brightness",
        "brighter", "increase the light level",
        "make it brighter", "increase lighting",
        "lights brighter", "crank up the brightness",
        "full brightness", "max brightness",
        "brightness up", "light up", "illuminate",
    ],
    "decrease_brightness": [
        "dim", "make darker", "reduce brightness", "dim the lights",
        "make it dark", "lower brightness", "reduce light",
        "darken", "turn dimmer", "fade lights",
        "turn down the brightness", "less light",
        "softer light", "lower the brightness",
        "dimmer", "dim the lights", "dimness",
        "reduce lighting", "lights dimmer",
        "lower the lights", "calm the lights",
        "soften the light", "tone down the brightness",
    ],
    "set_brightness": [
        "set brightness", "set light level", "set the brightness",
        "adjust brightness", "brightness to", "set lights to",
        "change brightness to", "brightness level",
        "set light intensity", "change light level",
        "brightness percentage", "light percentage",
        "set the brightness to", "adjust lighting to",
    ],
    "increase_volume": [
        "increase volume", "volume up", "turn volume up", "louder",
        "raise volume", "boost volume", "sound up", "make it louder",
        "crank it up", "crank up the volume", "turn it up",
        "max volume", "maximum volume", "pump up the volume",
        "vol up", "increase sound", "raise the volume",
        "volume increase", "go louder", "speak up",
        "amplify", "turn up", "up the volume",
        "make some noise", "blast it",
    ],
    "decrease_volume": [
        "decrease volume", "volume down", "turn volume down", "quieter",
        "lower volume", "reduce volume", "sound down", "mute a bit",
        "turn it down", "lower the volume", "turn down the volume",
        "make it quieter", "reduce the volume", "softer",
        "vol down", "decrease sound", "lower the sound",
        "volume decrease", "make it soft", "shush",
        "quiet down", "hush", "tone it down",
    ],
    "mute": [
        "mute", "silent", "silence", "turn off sound",
        "mute system", "silent mode", "mute all",
        "mute the tv", "mute the speaker", "mute audio",
        "no sound", "mute notifications",
        "go silent", "quiet mode", "do not disturb",
        "mute everything", "silence everything",
        "zero volume", "sound off", "audio off",
        "cut the sound", "kill the sound",
    ],
    "unmute": [
        "unmute", "unmute system", "turn on sound", "restore sound",
        "unmute all", "unmute audio", "enable audio",
        "unmute the tv", "unmute the speaker", "unmute the system",
        "unmute the music", "unmute everything",
        "turn sound back on", "restore audio",
        "sound on", "audio on", "enable sound",
        "turn audio back on", "stop being silent",
    ],
    "increase_speed": [
        "increase speed", "speed up", "increase the speed",
        "make faster", "boost speed", "accelerate",
        "crank up the fan", "max speed", "maximum speed",
        "go faster", "more speed", "higher speed",
        "speed it up", "faster", "full speed",
        "turbo", "fast mode", "high speed",
    ],
    "decrease_speed": [
        "reduce speed", "decrease speed", "slow down", "slow it down",
        "make slower", "decelerate", "lower speed", "less speed",
        "go slower", "min speed", "minimum speed",
        "slow", "lower the speed", "speed it down",
        "slow mode", "gentle speed", "calm down",
    ],
    "set_speed": [
        "set speed", "set fan speed", "set the speed", "adjust speed",
        "fan speed to", "change speed to",
        "speed level", "speed setting",
        "set the fan speed", "change fan speed",
        "adjust the speed", "speed number",
    ],
    "set_temperature": [
        "set temperature", "set the temperature", "set temp",
        "make cooler", "make warmer", "cool down", "heat up",
        "increase temperature", "decrease temperature",
        "adjust the temperature", "make it warmer", "make it cooler",
        "make it colder", "warm up", "raise temperature",
        "lower temperature", "set thermostat",
        "change temperature", "temperature to",
        "set to degrees", "make it hotter",
        "turn up the heat", "turn down the ac",
        "crank the ac", "max ac", "max heat",
        "set temperature to", "adjust temp",
        "make the room warmer", "cool the room down",
    ],
    "open": [
        "open", "open up", "unlock", "open the door",
        "open gate", "open windows", "open curtains",
        "open the curtains", "open the garage",
        "open the window", "open the blinds",
        "raise the blinds", "draw the curtains",
        "open it", "open wide", "pull open",
        "slide open", "roll up", "draw open",
        "pull up", "put up", "raise",
        "open the garage door", "open the skylight",
    ],
    "close": [
        "close", "shut", "shut down", "close up",
        "close the door", "close gate", "close windows",
        "close the curtains", "close the garage",
        "close the window", "close the blinds",
        "lower the blinds", "draw the curtains closed",
        "close it", "shut tight", "push closed",
        "slide shut", "roll down", "draw closed",
        "pull down", "put down", "lower",
        "close the garage door", "close the skylight",
        "seal", "cover",
    ],
    "lock": [
        "lock", "secure", "lock up", "lock the door",
        "lock gate", "lock all", "lock everything",
        "lock the front door", "lock the house",
        "lock it", "lock down", "deadbolt",
        "lock the doors", "lock the windows",
        "lock the garage", "lock up the house",
        "secure the house", "bolt the door",
    ],
    "unlock": [
        "unlock", "open lock", "unlock door", "unlock gate",
        "unlock the door", "unlock the gate",
        "unlock all", "unlock everything",
        "unlock it", "release lock", "open the lock",
        "unlock the doors", "unlock the windows",
        "unlock the house", "unlock the safe",
        "disengage lock", "release",
    ],
    "play": [
        "play", "play music", "start music", "play song",
        "listen to", "put on", "resume music",
        "play a song", "play my playlist",
        "start playing", "queue up", "fire up",
        "play it", "play that", "hit play",
        "start playback", "begin playing",
        "cue up", "load up", "spin up",
        "drop a beat", "lay down some tracks",
    ],
    "pause": [
        "pause", "pause music", "hold", "stop temporarily",
        "pause the music", "pause the song", "hold on",
        "pause it", "pause playback", "freeze",
        "hold up", "wait", "stop for a bit",
        "take a break", "pause for a moment",
    ],
    "stop": [
        "stop", "stop music", "end playback", "stop playing",
        "stop the music", "end the music",
        "stop it", "stop playback", "halt",
        "kill the music", "cut the music",
        "enough music", "stop that",
        "end it", "terminate playback",
    ],
    "next": [
        "next song", "skip", "skip song", "next track",
        "next", "skip this", "go to next",
        "play the next song", "skip track",
        "next one", "move on", "forward",
        "jump to next", "skip ahead", "next please",
        "play the next", "next track please",
        "next channel", "channel up", "change the channel",
        "change channel", "go up a channel", "switch channel up",
        "channel up please",
    ],
    "previous": [
        "previous song", "go back", "previous track",
        "previous", "go back a song", "last song",
        "play the previous song",
        "go back one", "rewind",
        "previous one", "go to previous",
        "play that again", "play the last one",
        "back it up", "again",
        "previous channel", "channel down", "go down a channel",
        "switch channel down", "last channel",
        "channel down please",
    ],
    "toggle": [
        "toggle", "flip", "switch", "toggle switch",
        "switch it", "flip it", "swap",
        "reverse", "invert", "change state",
        "alternate", "turn over",
    ],
    "restart": [
        "restart", "reboot", "reset", "power cycle",
        "restart the router", "reboot the system",
        "restart it", "reboot it", "reset it",
        "begin again", "start fresh", "bounce",
        "restart the device", "boot again",
        "reinitialize", "cold restart",
    ],
    "water": [
        "water", "water the", "irrigate", "water the plants",
        "water the garden", "sprinkle",
        "water the lawn", "water the flowers",
        "give water", "hydrate", "moisten",
        "douse", "soak", "spray",
    ],
    "check_status": [
        "check", "status", "what is the status",
        "is it on", "is it off", "check if",
        "tell me the status", "device status",
        "check status", "current status",
        "what is the state", "is it working",
        "is everything okay", "how is it",
        "report status", "device state",
        "check on", "how are things",
    ],
    "shuffle": [
        "shuffle", "shuffle music", "shuffle playlist",
        "randomize", "play random", "mix it up",
        "shuffle all", "random play",
        "mix", "random", "random order",
        "play in random order", "mix playlist",
        "shuffle songs", "randomize playlist",
        "scramble", "surprise me",
    ],
    "repeat": [
        "repeat", "loop", "repeat song", "loop song",
        "repeat playlist", "loop playlist",
        "play on repeat", "repeat this",
        "repeat one", "repeat all", "loop this",
        "keep playing", "play again",
        "one more time", "encore",
        "repeat the current song", "loop it",
    ],
    "resume": [
        "resume", "continue", "unpause",
        "resume music", "continue playing",
        "resume playback", "pick up where i left off",
        "resume playing", "carry on",
        "keep going", "start again",
        "continue where we left off",
        "unpause music", "resume the music",
    ],
    "set_color": [
        "set color", "change color", "change light color",
        "set light color", "set colour", "change colour",
        "color to", "colour to", "change to",
        "set lights to", "switch color",
        "pick a color", "select color",
    ],
    "set_scene": [
        "set scene", "set mood", "set ambience",
        "set the mood", "activate scene", "scene mode",
        "party mode", "romantic mode", "movie mode",
        "reading mode", "focus mode", "relax mode",
        "night mode", "day mode", "sunset mode",
        "holiday mode", "vacation mode",
        "set the atmosphere", "create ambience",
    ],
    "arm": [
        "arm", "arm alarm", "arm security", "enable alarm",
        "turn on security", "activate alarm",
        "set alarm", "engage security",
        "secure the house", "enable security mode",
    ],
    "disarm": [
        "disarm", "disarm alarm", "turn off alarm",
        "disable alarm", "deactivate alarm",
        "silence alarm", "stop alarm",
        "cancel alarm", "disengage security",
    ],
    "feed": [
        "feed", "feed the", "give food", "feed the cat",
        "feed the dog", "feed the fish", "feed the bird",
        "feed pets", "feed my pet", "give treats",
    ],
    "schedule": [
        "schedule", "set schedule", "set timer",
        "set a timer", "schedule for",
        "set a schedule", "plan",
        "delay", "delay start",
    ],
    "clean": [
        "clean", "start cleaning", "begin cleaning",
        "clean the floor", "clean the room",
        "vacuum", "mop", "sweep", "dust",
        "start vacuuming", "run the vacuum",
        "clean up", "tidy up",
    ],
    "heat": [
        "heat", "heat up", "warm up", "make warmer",
        "increase heat", "raise temperature",
        "turn on heater", "start heating",
    ],
    "cool": [
        "cool", "cool down", "make cooler",
        "decrease temperature", "lower temperature",
        "turn on ac", "start cooling", "chill",
    ],
    "record": [
        "record", "start recording", "begin recording",
        "record video", "record audio", "capture",
        "take a video", "start record",
        "record from camera",
    ],
    "capture": [
        "capture", "take a photo", "take picture",
        "take a picture", "click photo", "snap",
        "click a picture", "shoot", "photograph",
    ],
    "change_input": [
        "change input", "switch input", "change source",
        "switch source", "switch to hdmi", "switch to hdmi 1",
        "switch to hdmi 2", "switch to hdmi 3", "switch to hdmi 4",
        "switch input to", "change input to", "change source to",
        "switch source to", "change the input", "change the source",
        "switch the input", "switch the source", "set the input to",
        "input to hdmi", "source to hdmi", "input to",
        "change channel to", "switch channel to",
        "set the input", "set the source",
    ],
    "set_volume": [
        "set volume", "set the volume", "set volume to",
        "set the volume to", "volume to", "volume at",
        "volume to percent", "set volume level",
        "adjust volume to", "set the volume level",
        "turn volume to",
    ],
    "open_app": [
        "open app", "open application", "launch",
        "start app", "open", "run",
        "launch app", "start application",
    ],
}

# ==========================================================
# ACTION EXAMPLES — semantic fallback
# ==========================================================

action_examples = {
    "on": [
        "turn on", "switch on", "power on", "activate", "enable",
        "start device", "start it", "turn device on",
        "turn on the lights", "switch on the fan",
        "power on the system", "wake up",
    ],
    "off": [
        "turn off", "switch off", "power off", "shut down", "deactivate",
        "disable", "stop device", "turn device off",
        "turn off the lights", "power down", "kill",
    ],
    "increase_brightness": [
        "increase brightness", "make brighter", "brighten",
        "lighten room", "more light", "brighter lights",
        "brighten up", "raise brightness",
    ],
    "decrease_brightness": [
        "decrease brightness", "dim", "make darker",
        "reduce light", "less light", "darken room",
        "dim the lights", "lower brightness",
    ],
    "set_brightness": [
        "set brightness", "adjust brightness", "brightness level",
        "set light intensity", "set brightness to",
    ],
    "increase_volume": [
        "increase volume", "volume up", "louder", "make louder",
        "raise sound", "boost volume", "turn up sound",
        "crank it up", "pump up the volume",
    ],
    "decrease_volume": [
        "decrease volume", "volume down", "quieter", "make quieter",
        "lower sound", "reduce volume", "turn down sound",
        "turn it down", "lower the volume",
    ],
    "mute": ["mute", "silent", "silence", "turn off sound", "mute system", "silent mode"],
    "unmute": ["unmute", "restore sound", "turn on sound", "unmute system", "enable audio"],
    "increase_speed": [
        "increase speed", "speed up", "make faster",
        "fan faster", "boost speed", "crank up",
    ],
    "decrease_speed": [
        "decrease speed", "slow down", "make slower",
        "reduce speed", "fan slower", "slow it down",
    ],
    "set_speed": ["set speed", "adjust speed", "fan speed", "set fan speed", "speed to"],
    "set_temperature": [
        "set temperature", "make cooler", "make warmer",
        "increase temperature", "decrease temperature",
        "adjust temperature", "set thermostat",
        "cool down", "heat up", "warm up",
    ],
    "open": [
        "open", "open door", "open gate", "open windows",
        "open curtains", "open the door", "open up",
    ],
    "close": [
        "close", "shut", "close door", "close gate",
        "close windows", "close curtains", "shut the door",
    ],
    "lock": ["lock", "lock door", "secure door", "lock up", "lock all", "lock everything"],
    "unlock": ["unlock", "open lock", "unlock door", "unlock all", "unlock everything"],
    "play": [
        "play", "play music", "start music", "play song",
        "listen to music", "put on music", "start playing",
    ],
    "pause": ["pause", "pause music", "hold music", "pause playback", "pause the music"],
    "stop": ["stop", "stop music", "end music", "stop playing", "stop playback"],
    "next": ["next", "next song", "skip", "skip song", "next track", "skip this"],
    "previous": ["previous", "previous song", "go back", "go to previous", "back"],
    "restart": ["restart device", "reboot", "restart", "power cycle", "reset"],
    "water": ["water plants", "water garden", "irrigate", "water the plants", "sprinkle"],
    "shuffle": ["shuffle", "shuffle playlist", "randomize", "shuffle songs", "play random"],
    "repeat": ["repeat", "loop", "repeat song", "loop playlist", "play on repeat"],
    "resume": ["resume", "continue", "unpause", "resume playback", "continue playing"],
    "check_status": ["check status", "is it on", "status check", "is the light on", "check device status"],
}

# ==========================================================
# ROOM EXAMPLES
# ==========================================================

room_examples = {
    "bedroom": ["bedroom", "master bedroom", "in the bedroom",
                "bedroom light", "my bedroom", "bed room",
                "sleeping room", "main bedroom",
                "master suite", "bedrooms", "the bedroom",
                "primary bedroom", "master bed"],
    "living_room": ["living room", "hall", "lounge", "family room",
                    "in the living room", "in the hall",
                    "sitting room", "drawing room", "great room",
                    "front room", "common room",
                    "living area", "main hall", "reception room"],
    "kitchen": ["kitchen", "in the kitchen", "kitchen area",
                "cooking area", "pantry", "dining area",
                "eating area", "galley kitchen",
                "open kitchen", "kitchen island",
                "kitchen counter", "cooking space"],
    "bathroom": ["bathroom", "restroom", "washroom", "shower room",
                 "in the bathroom", "powder room", "half bath",
                 "master bath", "guest bath", "toilet",
                 "bath", "ensuite", "bath rooms",
                 "shower", "jacuzzi room"],
    "study": ["study room", "office", "workspace", "study",
              "home office", "in the study", "den",
              "reading room", "library", "computer room",
              "work from home", "home office space",
              "workroom", "writing room"],
    "dining_room": ["dining room", "dining area", "dining hall",
                    "eating room", "breakfast nook",
                    "dining space", "formal dining",
                    "breakfast area", "kitchen table"],
    "guest_room": ["guest room", "guest bedroom", "spare bedroom",
                   "spare room", "guest suite",
                   "guest house", "visitor room",
                   "extra bedroom", "second bedroom"],
    "kids_room": ["kids room", "children room", "nursery",
                  "baby room", "playroom", "kid's room",
                  "children's room", "toy room",
                  "child's bedroom", "teen room",
                  "game room for kids", "daycare room"],
    "laundry_room": ["laundry room", "laundry area", "utility room",
                     "mud room", "laundry", "washing area",
                     "laundry closet", "service room",
                     "ironing room", "linen room"],
    "garage": ["garage", "garage area", "parking area",
               "car garage", "workshop",
               "garage bay", "double garage",
               "underground parking", "carport",
               "parking space", "garage parking"],
    "hallway": ["hallway", "corridor", "hall", "passage",
                "stairway", "stairs", "landing",
                "entryway", "foyer", "entrance",
                "passageway", "aisle", "lobby",
                "entrance hall", "front entrance",
                "main entrance", "reception"],
    "balcony": ["balcony", "terrace", "patio", "deck",
                "veranda", "porch", "rooftop",
                "open terrace", "sun deck",
                "front porch", "back porch",
                "screened porch", "wrap around porch"],
    "garden": ["garden", "backyard", "yard", "lawn",
               "courtyard", "front yard", "back yard",
               "outside", "outdoor",
               "landscaped area", "patio garden",
               "vegetable garden", "flower garden",
               "herb garden", "rock garden",
               "water garden", "zen garden",
               "community garden"],
    "pool": ["pool", "swimming pool", "pool area", "pool deck",
             "pool side", "hot tub", "spa area",
             "swimming area", "pool house",
             "pool terrace", "jacuzzi area",
             "swim spa", "plunge pool area"],
    "gym": ["gym", "home gym", "workout room", "exercise room",
            "fitness room", "training room",
            "workout area", "weight room",
            "yoga studio", "pilates room",
            "cardio room", "gym area"],
    "basement": ["basement", "cellar", "lower level",
                 "underground", "basement area",
                 "subfloor", "crawl space",
                 "basement level", "cellar room",
                 "wine cellar", "root cellar",
                 "storm cellar", "basement floor"],
    "attic": ["attic", "loft", "attic room", "loft room",
              "top floor", "roof space",
              "attic space", "loft area",
              "upper loft", "storage loft",
              "converted attic", "attic bedroom"],
    "home_theater": ["home theater", "media room", "movie room",
                     "cinema room", "entertainment room",
                     "tv room", "screening room",
                     "media lounge", "cinema",
                     "theatre room", "home cinema",
                     "movie theater room"],
    "sunroom": ["sunroom", "solarium", "conservatory",
                "sun porch", "garden room",
                "sun lounge", "winter garden",
                "sun parlor", "glass room",
                "sun room", "sunroom area"],
    "driveway": ["driveway", "parking", "parking area",
                 "car park", "driveway area",
                 "drive way", "drive path",
                 "parking lot", "parking space"],
    "roof": ["roof", "rooftop", "roof area", "roof deck",
             "roof terrace", "flat roof",
             "roof garden", "green roof",
             "rooftop deck", "rooftop garden",
             "top roof", "building roof"],
    "office": ["office", "workspace", "cubicle", "desk area",
               "workstation", "coworking space",
               "conference room", "meeting room",
               "board room", "break room",
               "lunch room", "office area",
               "reception area", "waiting room",
               "server room", "network closet"],
    "storage": ["storage", "storage room", "store room",
                "closet", "wardrobe", "cupboard",
                "cabinet", "pantry", "bench",
                "storage area", "locker",
                "coat closet", "linen closet",
                "broom closet", "supply closet",
                "storage unit", "shed"],
    "stairs": ["stairs", "staircase", "stairway", "stairwell",
               "stairs area", "stair landing",
               "spiral stairs", "escalator"],
    "elevator": ["elevator", "lift", "elevator car",
                 "elevator shaft", "service lift"],
    "courtyard": ["courtyard", "atrium", "inner court",
                  "interior courtyard", "garden court",
                  "central courtyard"],
    "master_bath": ["master bath", "master bathroom",
                    "ensuite", "en suite bathroom",
                    "master bathroom", "primary bath",
                    "his and hers bathroom"],
    "walk_in_closet": ["walk in closet", "dressing room",
                       "wardrobe room", "closet room",
                       "dresser area", "changing room",
                       "fitting room"],
    "music_room": ["music room", "recording studio", "jam room",
                   "practice room", "band room",
                   "instrument room", "sound room",
                   "studio", "recording space"],
    "art_studio": ["art studio", "painting room", "craft room",
                   "sewing room", "pottery room",
                   "creative space", "workshop",
                   "maker space", "woodworking shop"],
    "greenhouse": ["greenhouse", "glass house", "plant house",
                   "nursery", "growing room",
                   "hothouse", "hydroponic room",
                   "propagation room"],
    "prayer_room": ["prayer room", "meditation room", "worship room",
                    "temple room", "pooja room",
                    "mandir", "chapel", "shrine room",
                    "reflection room", "quiet room"],
    "game_room": ["game room", "gaming room", "arcade room",
                  "billiard room", "pool room",
                  "foosball room", "ping pong room",
                  "card room", "poker room",
                  "board game room", "vr room"],
    "wine_cellar": ["wine cellar", "wine room", "cave",
                    "wine storage", "cellar",
                    "spirit room", "barrel room",
                    "tasting room", "wine vault"],
    "bar": ["bar", "home bar", "wet bar", "bar area",
            "cocktail bar", "drink station",
            "wine bar", "mini bar", "liquor cabinet",
            "bar counter", "pub area"],
    "mudroom": ["mudroom", "mud room", "boot room",
                "entry mudroom", "drop zone",
                "landing strip", "entryway storage",
                "coat room"],
    "safe_room": ["safe room", "panic room", "secure room",
                  "safe house", "bunker",
                  "shelter", "fallout shelter",
                  "storm shelter", "survival room"],
    "balcony_terrace": ["balcony", "terrace", "patio", "deck",
                        "rooftop terrace", "open air",
                        "sun deck", "observation deck",
                        "lookout", "viewing platform"],
    "porch": ["porch", "front porch", "back porch",
              "screen porch", "wraparound porch",
              "covered porch", "sleeping porch",
              "side porch", "porch area"],
    "cabin": ["cabin", "cottage", "bungalow", "guest house",
              "pool house", "garden shed",
              "tiny house", "she shed",
              "man cave", "hobby room"],
    "nook": ["nook", "corner", "alcove", "reading nook",
             "breakfast nook", "coffee nook",
             "study nook", "window seat",
             "cozy corner", "sunny spot"],
    "outdoor_area": ["outdoor", "outside", "backyard",
                     "front yard", "side yard",
                     "lawn", "garden area",
                     "yard area", "property",
                     "grounds", "compound"],
}

# ==========================================================
# BUILD EMBEDDINGS
# ==========================================================

def build_embeddings(example_dict):
    sentences = []
    labels = []
    for label, examples in example_dict.items():
        for example in examples:
            sentences.append(example)
            labels.append(label)
    # Use cached embeddings
    embeddings = np.array([get_embedding(s) for s in sentences])
    return sentences, labels, embeddings


# ==========================================================
# CLASSIFIER EMBEDDING DISK CACHE
# Recomputing MiniLM embeddings for every example at import takes
# ~90s on slow ARM boards. The examples are static source data, so
# cache them to disk keyed by a hash of the example dicts.
# ==========================================================

_EXAMPLE_DICTS = {
    "intent": intent_examples,
    "device": device_examples,
    "action": action_examples,
    "room": room_examples,
}

_EMBEDDING_CACHE_FILE = os.path.join(
    os.path.expanduser("~/.unoq"), "cache", "intent_classifier_embeddings.npz"
)


def _embeddings_signature() -> str:
    import hashlib
    blob = json.dumps(_EXAMPLE_DICTS, sort_keys=True, default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def _compute_all_embeddings():
    sentences, labels, embeddings = {}, {}, {}
    for name, example_dict in _EXAMPLE_DICTS.items():
        sent, lab = [], []
        for label, examples in example_dict.items():
            for example in examples:
                sent.append(example)
                lab.append(label)
        sentences[name] = sent
        labels[name] = lab
        embeddings[name] = np.array([get_embedding(s) for s in sent])
    return sentences, labels, embeddings


def _load_or_compute_embeddings():
    sig = _embeddings_signature()
    try:
        data = np.load(_EMBEDDING_CACHE_FILE, allow_pickle=False)
        if str(data["signature"]) == sig:
            return (
                data["intent_sentences"].tolist(),
                [str(x) for x in data["intent_labels"].tolist()],
                data["intent_embeddings"],
                data["device_sentences"].tolist(),
                [str(x) for x in data["device_labels"].tolist()],
                data["device_embeddings"],
                data["action_sentences"].tolist(),
                [str(x) for x in data["action_labels"].tolist()],
                data["action_embeddings"],
                data["room_sentences"].tolist(),
                [str(x) for x in data["room_labels"].tolist()],
                data["room_embeddings"],
            )
    except Exception:
        pass

    sentences, labels, embeddings = _compute_all_embeddings()
    try:
        os.makedirs(os.path.dirname(_EMBEDDING_CACHE_FILE), exist_ok=True)
        np.savez(
            _EMBEDDING_CACHE_FILE,
            signature=sig,
            intent_sentences=np.array(sentences["intent"]),
            intent_labels=np.array(labels["intent"]),
            intent_embeddings=embeddings["intent"],
            device_sentences=np.array(sentences["device"]),
            device_labels=np.array(labels["device"]),
            device_embeddings=embeddings["device"],
            action_sentences=np.array(sentences["action"]),
            action_labels=np.array(labels["action"]),
            action_embeddings=embeddings["action"],
            room_sentences=np.array(sentences["room"]),
            room_labels=np.array(labels["room"]),
            room_embeddings=embeddings["room"],
        )
        print("  [intent] classifier embeddings cached to disk")
    except Exception:
        pass
    return (
        sentences["intent"], labels["intent"], embeddings["intent"],
        sentences["device"], labels["device"], embeddings["device"],
        sentences["action"], labels["action"], embeddings["action"],
        sentences["room"], labels["room"], embeddings["room"],
    )


# NOTE: _load_or_compute_embeddings() + classifier creation are deferred
# to a background thread (see _init_engine_background at end of file).

# ==========================================================
# VAGUE / STOP WORDS
# ==========================================================

VAGUE_WORDS = {
    "some", "anything", "something", "nothing", "everything",
    "music", "song", "songs", "playlist", "play it", "do it",
    "do something", "play something", "play anything",
    "it", "that", "this", "there", "here",
    "one", "them", "those", "these",
}

GENRE_WORDS = {
    "rap", "rock", "pop", "jazz", "blues", "classical", "country",
    "metal", "folk", "rnb", "hip hop", "hip-hop", "reggae",
    "electronic", "dance", "indie", "alternative", "edm",
    "random", "chill", "relaxing", "calm", "peaceful", "energetic",
    "lofi", "ambient", "instrumental", "acoustic", "live",
    "house", "techno", "trance", "dubstep", "drum and bass",
}

# ==========================================================
# SOFTMAX
# ==========================================================

def softmax(x, temperature=1.0):
    x = np.array(x, dtype=np.float64)
    x = x / temperature
    e_x = np.exp(x - np.max(x))
    return e_x / e_x.sum()


def is_vague(text):
    t = text.strip().lower()
    if not t or len(t) < 2:
        return True
    if t in VAGUE_WORDS:
        return True
    if t in GENRE_WORDS:
        return True
    return False


# ==========================================================
# SMART ENSEMBLE CLASSIFIER
#   Uses 3 complementary embedding signals + margin + entropy
#   for human-like confidence calibration.
# ==========================================================

class SmartClassifier:
    def __init__(self, sentences, labels, embeddings):
        self.sentences = sentences
        self.labels = labels
        self.embeddings = embeddings
        self.unique_labels = sorted(set(labels))

        centroids = {}
        for lbl in self.unique_labels:
            mask = [i for i, l in enumerate(labels) if l == lbl]
            pts = embeddings[mask]
            centroids[lbl] = np.mean(pts, axis=0)
        self.centroids = np.array([centroids[l] for l in self.unique_labels])

    def predict(self, sentence):
        emb = get_embedding(sentence).reshape(1, -1)

        # 1 — Centroid similarity (overall position in semantic space)
        centroid_sims = cosine_similarity(emb, self.centroids)[0]

        # 2 — Max-pool (single best-matching example per label)
        all_sims = cosine_similarity(emb, self.embeddings)[0]
        maxpool_scores = {}
        for lbl in self.unique_labels:
            sims_here = all_sims[[i for i, l in enumerate(self.labels) if l == lbl]]
            maxpool_scores[lbl] = float(np.max(sims_here))

        # 3 — Top-5 mean (collective evidence from best examples)
        topk_scores = {}
        for lbl in self.unique_labels:
            sims_here = all_sims[[i for i, l in enumerate(self.labels) if l == lbl]]
            k = min(5, len(sims_here))
            topk = sorted(sims_here, reverse=True)[:k]
            topk_scores[lbl] = float(np.mean(topk))

        # 4 — Weighted ensemble
        raw = {}
        for lbl in self.unique_labels:
            raw[lbl] = (
                0.35 * float(centroid_sims[self.unique_labels.index(lbl)]) +
                0.40 * maxpool_scores[lbl] +
                0.25 * topk_scores[lbl]
            )

        best_label = max(raw, key=raw.get)
        best_score = raw[best_label]

        # 5 — Margin: gap between top-1 and top-2 (wide = confident)
        sorted_scores = sorted(raw.values(), reverse=True)
        margin = sorted_scores[0] - sorted_scores[1] if len(sorted_scores) > 1 else 1.0

        # 6 — Entropy: score dispersion (low = peaked = confident)
        scores_arr = np.array(list(raw.values()))
        probs = softmax(scores_arr, temperature=0.3)
        entropy = -np.sum(probs * np.log(probs + 1e-10))

        # 7 — Final calibrated confidence
        margin_factor = np.clip(margin / 0.15, 0.5, 1.5)
        entropy_penalty = np.clip(entropy / np.log(len(self.unique_labels)) * 0.25, 0.0, 0.25)
        base_conf = float(probs[list(raw.keys()).index(best_label)])
        calibrated_conf = np.clip(base_conf * margin_factor - entropy_penalty, 0.0, 1.0)

        return best_label, calibrated_conf, best_score, margin, entropy

    def classify(self, sentence, threshold):
        label, conf, best_score, margin, entropy = self.predict(sentence)
        if best_score < threshold or conf < 0.01:
            return None, 0.0
        return label, conf


intent_clf = None
device_clf = None
action_clf = None
room_clf = None


def _init_engine_background():
    """Load model, compute embeddings, and build classifiers in a background thread."""
    global _model, intent_clf, device_clf, action_clf, room_clf
    global intent_sentences, intent_labels, intent_embeddings
    global device_sentences, device_labels, device_embeddings
    global action_sentences, action_labels, action_embeddings
    global room_sentences, room_labels, room_embeddings
    try:
        print("\n[intent] Loading Semantic Engine v3...\n")
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
        from sentence_transformers import SentenceTransformer
        _model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu", local_files_only=True)
        _model.max_seq_length = 128
        _model.eval()
        print("[intent] Model loaded, computing embeddings...")

        (intent_sentences, intent_labels, intent_embeddings,
         device_sentences, device_labels, device_embeddings,
         action_sentences, action_labels, action_embeddings,
         room_sentences, room_labels, room_embeddings) = _load_or_compute_embeddings()

        intent_clf = SmartClassifier(intent_sentences, intent_labels, intent_embeddings)
        device_clf = SmartClassifier(device_sentences, device_labels, device_embeddings)
        action_clf = SmartClassifier(action_sentences, action_labels, action_embeddings)
        room_clf = SmartClassifier(room_sentences, room_labels, room_embeddings)

        _engine_ready.set()
        print("[intent] Semantic Engine v3 ready")
        try:
            _build_song_verifier()
            print("[intent] Song verifier pre-warmed")
        except Exception as e:
            print(f"[intent] Song verifier pre-warm failed: {e}")
    except Exception as e:
        print(f"[intent] FATAL: Engine init failed: {e}")
        _engine_ready.set()  # Unblock waiters so they can see the error


threading.Thread(target=_init_engine_background, daemon=True).start()

# ==========================================================
# THRESHOLDS
# ==========================================================

INTENT_THRESHOLD = 0.30
DEVICE_THRESHOLD = 0.30
ACTION_THRESHOLD = 0.25
ROOM_THRESHOLD = 0.48

# ==========================================================
# NON-MUSIC ACTIVITIES — "play X" where X is NOT a song
# ==========================================================

NON_MUSIC_ACTIVITIES = {
    "sport", "sports", "game", "games", "gaming",
    "chess", "checkers", "ludo", "carrom", "monopoly",
    "poker", "blackjack", "roulette", "bridge",
    "football", "soccer", "basketball", "cricket", "tennis",
    "baseball", "hockey", "rugby", "golf", "volleyball",
    "badminton", "table tennis", "ping pong", "squash",
    "swimming", "running", "jogging", "cycling",
    "video game", "video games", "xbox", "playstation",
    "nintendo", "pc game", "board game", "board games",
    "card game", "card games", "dice", "darts",
    "hide and seek", "tag", "mario", "zelda", "fortnite",
    "minecraft", "gta", "cod", "fifa", "nfs",
    "piano", "guitar", "drums", "flute", "violin",
    "harmonium", "tabla", "sarod", "sitar", "trumpet",
    "saxophone", "clarinet", "cello", "harp", "organ",
    "instrument", "instruments",
    "prank", "joke", "trick",
    "with me", "with us", "together",
    "a trick", "a prank", "a game",
    "archery", "fencing", "wrestling", "boxing", "mma",
    "karate", "taekwondo", "judo", "kung fu", "aikido",
    "yoga", "pilates", "zumba", "aerobics", "crossfit",
    "weightlifting", "bodybuilding", "powerlifting",
    "skating", "skateboarding", "snowboarding", "skiing",
    "surfing", "windsurfing", "kitesurfing", "paddleboarding",
    "kayaking", "canoeing", "rafting", "rowing",
    "fishing", "hunting", "camping", "hiking", "trekking",
    "climbing", "rock climbing", "bouldering", "mountaineering",
    "bowling", "pool", "snooker", "billiards", "mini golf",
    "dodgeball", "kickball", "softball", "handball",
    "water polo", "synchronized swimming", "diving",
    "equestrian", "horse riding", "show jumping",
    "motorsport", "racing", "go karting", "kart racing",
    "tabletop", "rp", "dungeons and dragons", "dnd",
    "warhammer", "magic the gathering", "mtg",
    "pokemon cards", "yu gi oh",
    "larp", "cosplay", "roleplaying",
    "frisbee", "ultimate frisbee", "disc golf",
    "pickleball", "racquetball", "lacrosse",
    "croquet", "horseshoes", "bocce ball", "shuffleboard",
    "trampoline", "jump rope", "hula hoop", "pogo stick",
    "marathon", "triathlon", "biathlon", "pentathlon",
    "saxophone", "trumpet", "trombone", "clarinet", "oboe",
    "bassoon", "harmonica", "accordion", "banjo", "mandolin",
    "ukulele", "harp", "cello", "double bass", "viola",
    "xylophone", "glockenspiel", "marimba", "vibraphone",
    "synthesizer", "keyboard", "organ", "theremin",
    "bugle", "bagpipes", "didgeridoo", "sitar",
    "tabla", "dhol", "djembe", "bongo", "conga",
    "triangle", "tambourine", "castanets", "maracas",
    "strategy game", "party game", "co op game",
    "puzzle", "crossword", "sudoku", "word search",
    "solitaire", "minesweeper", "snake",
    "tetris", "pacman", "space invaders",
    "animal crossing", "stardew valley", "sims",
    "valorant", "league of legends", "dota",
    "overwatch", "apex legends", "pubg",
    "cyberpunk", "witcher", "red dead redemption",
    "god of war", "spider man", "batman",
    "call of duty", "battlefield", "halo", "gears of war",
    "resident evil", "silent hill", "dark souls",
    "final fantasy", "zelda breath of the wild",
    "super mario", "sonic", "crash bandicoot",
    "among us", "fall guys", "rocket league",
    "wordle", "hearthstone", "clash of clans",
    "candy crush", "subway surfer", "temple run",
    "pubg mobile", "free fire", "mobile legends",
    "chess puzzle", "chess game", "chess match",
    "practice piano", "practice guitar",
    "learn guitar", "learn piano",
}

# Song verifier: known real songs for embedding comparison
ANCHOR_SONGS = [
    "believer", "shape of you", "blinding lights", "bohemian rhapsody",
    "hotel california", "stairway to heaven", "billie jean",
    "yesterday", "imagine", "let it be", "smells like teen spirit",
    "lose yourself", "rolling in the deep", "someone like you",
    "hey jude", "wish you were here", "purple rain",
    "thriller", "beat it", "smooth criminal",
    "billie jean", "dance monkey", "bad guy",
    "faded", "alone", "the nights", "waiting for love",
    "lovely", "ocean eyes", "idontwannabeyouanymore",
    "something just like this", "closer", "don't let me down",
    "lean on", "where are u now", "cold water",
    "starboy", "i feel it coming", "save your tears",
    "after hours", "blinding lights", "the hills",
    "passionfruit", "hotline bling", "one dance",
    "god's plan", "in my feelings", "nice for what",
    "sicko mode", "goosebumps", "highest in the room",
    "sunflower", "circles", "stay", "rockstar",
    "all of me", "thinking out loud", "photograph",
    "perfect", "castle on the hill", "shape of you",
    "talking to the moon", "love yourself", "sorry", "what do you mean",
    "despacito", "gangnam style", "harry potter theme",
    "uptown funk", "happy", "counting stars",
    "radioactive", "thunder", "demons", "natural",
    "bones", "enemy", "follow you",
    "heat waves", "glass animals",
    "watermelon sugar", "adore you", "sign of the times",
    "treat you better", "mercy", "there's nothing holding me back",
    "senorita", "i don't care", "beautiful people",
    "memories", "maroon 5",
    "old town road", "lil nas x",
    "truth hurts", "juice", "good as hell",
    "drivers license", "deja vu", "good 4 u",
    "happier than ever", "billie eilish",
    "levantate", "calma", "bailando",
    "la camisa negra", "livin la vida loca",
    "waka waka", "hips don't lie", "she wolf",
    "teri meri", "tum hi ho", "gerua",
    "badtameez dil", "mohabbatein",
    "chaiyya chaiyya", "dil se re",
    "kabhi kabhi aditi", "pari hoon main",
    "ae dil hai mushkil", "tumhein dillagi",
    "kal ho na ho", "ve kamleya",
    "kesariya", "ghungroo", "dholna",
    "lutt putt gaya", "pasoori",
    "butter", "dynamite", "permission to dance",
    "boy with luv", "mic drop", "fake love",
    "money", "pink venom", "shut down",
    "how you like that", "kill this love", "boombayah",
    "love dive", "eleven", "after like",
    "blessed", "follow god", "kanye west",
    "bound 2", "gold digger", "stronger",
    "heartless", "runaway",
    "toxic", "till the world ends", "hold it against me",
    "baby one more time", "oops i did it again",
    "umbrella", "disturbia", "only girl",
    "we found love", "diamonds", "s&m",
    "single ladies", "crazy in love", "irreplaceable",
    "halo", "if i were a boy", "love on top",
    "formation", "lemonade", "break my soul",
    "cuff it", "album renaissance",
    "levitating", "physical", "future nostalgia",
    "cold heart", "don't start now",
    "rain on me", "shallow", "always remember us this way",
    "humble", "loyal", "dna",
    "alright", "king kunta", "swimming pools",
    "maad city", "bitch don't kill my vibe",
    "the box", "no guidance", "tell me u luv me",
    "life is good", "tap in", "wap",
    "party next door", "come and see me",
    "jumpman", "big rings", "francesca",
    "take care", "hold on we're going home",
    "the motto", "headlines", "started from the bottom",
    "i'm the one", "no lie", "wild thoughts",
    "mia", "bella ciao",
    "volare", "nel blu dipinto di blu",
    "felicità", "sarà perché ti amo",
    "desire", "substitution", "escape",
    "starlight", "headlights", "never gonna give you up",
    "rick astley", "africa", "toto",
    "don't stop believing", "journey",
    "poker face", "just dance", "bad romance",
    "born this way", "alejandro", "telephone",
    "shallow", "a star is born",
    "someone like you", "set fire to the rain",
    "skyfall", "hello", "easy on me",
    "chandelier", "cheap thrills", "elastic heart",
    "the greatest", "alive",
    "firework", "roar", "dark horse", "california gurls",
    "teenage dream", "last friday night",
    "blank space", "shake it off", "love story",
    "you belong with me", "i knew you were trouble",
    "bad blood", "look what you made me do",
    "cardigan", "willow", "all too well",
    "anti hero", "lavender haze", "karma",
    "cruel summer", "lover",
    "viva la vida", "yellow", "fix you",
    "the scientist", "clocks", "paradise",
    "something just like this",
    "hymn for the weekend", "sky full of stars",
    "a sky full of stars",
    "counting stars", "apologize", "secrets",
    "good time", "owl city",
    "fireflies", "vanilla twilight",
    "seve", "tez cadey",
    "astronomia", "vicetone",
    "levels", "wake me up", "avicii",
    "hey brother", "addicted to you",
    "the nights", "waiting for love",
    "without me", "halsey",
    "closer", "chainsmokers",
    "something just like this",
    "let me love you", "dj snake",
    "cold water", "lean on",
    "i like it", "cardi b",
    "i like it like that",
    "con calma", "daddy yankee",
    "gasolina", "duro",
    "quito", "dj snake",
    "mia", "rompe", "abusa",
    "el perdón", "nicky jam",
    "duele el corazon", "enchante",
    "lo que paso paso",
    "lambada", "chorando se foi",
    "ai se eu te pego",
    "dança kuduro",
    "bailando", "reik",
    "un beso", "creo en ti",
    "november rain", "sweet child o mine",
    "welcome to the jungle",
    "paradise city", "knocking on heavens door",
    "back in black", "highway to hell",
    "thunderstruck", "you shook me all night long",
    "enter sandman", "nothing else matters",
    "master of puppets", "for whom the bell tolls",
    "one", "metallica",
    "iron man", "war pigs", "paranoid",
    "crazy train", "bark at the moon",
    "eye of the tiger", "survivor",
    "we will rock you", "we are the champions",
    "another one bites the dust",
    "under pressure", "bohemian rhapsody",
    "somebody to love", "don't stop me now",
    "i want to break free",
    "take on me", "a-ha",
    "careless whisper", "george michael",
    "billie jean", "beat it", "thriller",
    "bad", "smooth criminal",
    "man in the mirror", "the way you make me feel",
    "black or white", "remember the time",
    "like a prayer", "material girl",
    "vogue", "hung up",
    "papa don't preach", "frozen",
    "like a virgin", "into the groove",
    "imagine", "john lennon",
    "let it be", "hey jude",
    "yesterday", "come together",
    "strawberry fields forever",
    "comfortably numb", "wish you were here",
    "another brick in the wall",
    "money", "time", "us and them",
    "stairway to heaven", "whole lotta love",
    "kashmir", "black dog",
    "rock and roll", "led zeppelin",
    "hotel california", "eagles",
    "take it easy", "desperado",
    "life in the fast lane",
    "lyin eyes", "one of these nights",
    "piano man", "billy joel",
    "uptown girl", "we didn't start the fire",
    "new york state of mind",
    "just the way you are",
    "your song", "elton john",
    "rocket man", "tiny dancer",
    "crocodile rock", "bennie and the jets",
    "i guess that's why they call it the blues",
    "can you feel the love tonight",
    "circle of life", "hakuna matata",
    "let it go", "frozen",
    "a whole new world", "aladdin",
    "beauty and the beast",
    "part of your world", "little mermaid",
    "do you want to build a snowman",
    "how far i'll go", "moana",
    "we don't talk about bruno",
    "surface pressure", "encanto",
    "despacito", "luis fonsi",
    "mi gente", "j balvin",
    "taki taki", "dj snake",
    "i like it", "cardi b",
    "dinero", "jennifer lopez",
    "eloise", "kali uchis",
    "telepatia", "kali uchis",
    "qué más pues", "j balvin",
    "relación", "sech",
    "hawái", "maluma",
    "borro cassette", "maluma",
    "felices los 4", "maluma",
    "sin pijama", "becky g",
    "mayores", "becky g",
    "quien dijo", "cazzu",
    "nena maldición", "paulo londra",
    "adán y eva", "paulo londra",
    "chica paranormal", "paulo londra",
    "tal vez", "paulo londra",
    "dónde está el amor", "piso 21",
    "besandote", "piso 21",
    "te amo", "piso 21",
    "me llamas", "piso 21",
    "ya no hay", "piso 21",
    "unstoppable", "sidewalks", "scorpion", "dakiti",
    "superheroes", "zeze", "mockinbird", "white iverson",
    "hurricane", "deja vu", "whats poppin", "the nites",
    "clean bandit", "khalid", "ozuna",
    "calm", "country", "lofi", "ambient",
    "dark times", "party monster", "sad but true", "fire meet gasoline",
    "when the party is over", "show must go on", "lost in the fire",
    "i love fortnite", "lithium", "twenty one pilots", "migos",
    "classical", "electronic", "indie", "random",
]

ANCHOR_ACTIVITIES = list(NON_MUSIC_ACTIVITIES)

_song_verifier_built = False
_song_verifier_embeddings = None
_song_verifier_labels = None
_song_verifier_lock = threading.Lock()

_SONG_VERIFIER_CACHE_FILE = os.path.join(
    os.path.expanduser("~/.unoq"), "cache", "song_verifier_embeddings.npz"
)


def _song_verifier_signature() -> str:
    import hashlib
    blob = json.dumps(
        {"songs": sorted(set(ANCHOR_SONGS)), "acts": sorted(set(ANCHOR_ACTIVITIES))},
        sort_keys=True,
    )
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def _build_song_verifier():
    global _song_verifier_built, _song_verifier_embeddings, _song_verifier_labels
    if _song_verifier_built:
        return
    with _song_verifier_lock:
        if _song_verifier_built:
            return
        all_texts = ANCHOR_SONGS + ANCHOR_ACTIVITIES
        labels = ["song"] * len(ANCHOR_SONGS) + ["activity"] * len(ANCHOR_ACTIVITIES)
        sig = _song_verifier_signature()
        try:
            data = np.load(_SONG_VERIFIER_CACHE_FILE, allow_pickle=False)
            if (str(data["signature"]) == sig
                    and data["embeddings"].shape[0] == len(all_texts)):
                _song_verifier_labels = [str(x) for x in data["labels"].tolist()]
                _song_verifier_embeddings = data["embeddings"]
                _song_verifier_built = True
                return
        except Exception:
            pass
        _song_verifier_labels = labels
        _song_verifier_embeddings = np.array([get_embedding(t) for t in all_texts])
        _song_verifier_built = True
        try:
            os.makedirs(os.path.dirname(_SONG_VERIFIER_CACHE_FILE), exist_ok=True)
            np.savez(
                _SONG_VERIFIER_CACHE_FILE,
                signature=sig,
                labels=np.array(labels),
                embeddings=_song_verifier_embeddings,
            )
        except Exception as e:
            print(f"[intent] song verifier cache save failed: {e}")


def is_actually_song(candidate):
    """Returns True if candidate is semantically more song-like than activity-like."""
    if not candidate or not candidate.strip():
        return False

    lower = candidate.strip().lower()

    if lower in NON_MUSIC_ACTIVITIES:
        return False

    _build_song_verifier()
    emb = get_embedding(lower).reshape(1, -1)
    sims = cosine_similarity(emb, _song_verifier_embeddings)[0]

    song_sims = [sims[i] for i, l in enumerate(_song_verifier_labels) if l == "song"]
    act_sims = [sims[i] for i, l in enumerate(_song_verifier_labels) if l == "activity"]

    best_song = float(np.max(song_sims)) if song_sims else 0.0
    best_act = float(np.max(act_sims)) if act_sims else 0.0

    margin = best_song - best_act
    return margin > 0.05


# ==========================================================
# TEXT NORMALIZATION
# ==========================================================

def normalize(sentence):
    text = sentence.lower().strip()
    text = re.sub(r'\s+', ' ', text)
    for wrong, correct in COMMON_TYPOS.items():
        text = re.sub(r'\b' + re.escape(wrong) + r'\b', correct, text)
    for contraction, expansion in SPOKEN_CONTRACTIONS.items():
        text = re.sub(r'\b' + re.escape(contraction) + r'\b', expansion, text)
    text = re.sub(r'\bum+\b', '', text)
    text = re.sub(r'\buh+\b', '', text)
    text = re.sub(r'\ber+\b', '', text)
    text = re.sub(r'\bhmm+\b', '', text)
    text = re.sub(r'\bmmkay\b', '', text)
    text = re.sub(r'\balright\b', 'okay', text)
    text = re.sub(r'\bokay\b', 'okay', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text


def detect_negation(sentence):
    normalized = sentence.lower().strip()
    normalized = re.sub(r'\s+', ' ', normalized)
    negation_patterns = [
        (r"^(don't|do not|dont|quit)\s+", "invert"),
        (r"^(can't|cannot|cant)\s+", "invert"),
        (r"^(won't|will not|wont)(?!\s+you\b)\s+", "invert"),
        (r"^(wouldn't|would not|wouldnt)\s+", "invert"),
        (r"^(shouldn't|should not|shouldnt)\s+", "invert"),
        (r"^(couldn't|could not|couldnt)\s+", "invert"),
        (r"^(didn't|did not|didnt)\s+", "invert"),
        (r"^(doesn't|does not|doesnt)\s+", "invert"),
        (r"^(isn't|is not|isnt)\s+", "invert"),
        (r"\bno\s+(more|longer)\b", "invert"),
    ]
    for pattern, action in negation_patterns:
        if re.search(pattern, normalized):
            clean = re.sub(pattern, '', normalized).strip()
            clean = re.sub(r'\s+', ' ', clean).strip()
            return True, clean
    return False, sentence


def strip_query_prefix(sentence):
    lower = sentence.lower()
    prefixes = [
        "i want to", "i wanna", "i'd like to", "i would like to",
        "can you", "can we", "could you", "could we", "will you", "would you", "please",
        "hey", "hey can you", "can you please", "could you please",
        "would you please", "i need you to", "i want you to",
        "actually no", "actually no,", "actually no.",
        "nevermind", "never mind",
        "scratch that",
        "cancel that", "cancel this",
        "can i", "could i", "may i",
    ]
    for p in sorted(prefixes, key=len, reverse=True):
        if lower.startswith(p):
            rest = sentence[len(p):].strip()
            if rest:
                return rest
    return sentence


# ==========================================================
# IMPLICIT INTENT DETECTION
# ==========================================================

def detect_implicit_intent(sentence):
    lower = sentence.lower().strip()
    for intent, patterns in IMPLICIT_INTENTS.items():
        for pattern in patterns:
            if lower == pattern or lower.startswith(pattern + " "):
                return intent, 0.85
            # Only use endswith for longer patterns to avoid matching
            # song titles like "this is why i'm hot" matching "i'm hot"
            if len(pattern.split()) >= 4 and lower.endswith(" " + pattern):
                return intent, 0.85
    return None, 0.0


# ==========================================================
# INTENT DETECTION
# ==========================================================

# Keyword fast-path: check common phrases before embedding inference
INTENT_KEYWORDS = {
    "music": [
        "play", "listen to", "put on", "start playing", "queue up",
        "spin", "drop", "crank up", "fire up", "blast", "pump up",
        "skip", "next song", "previous song", "pause", "stop music",
        "resume", "repeat", "shuffle",
    ],
    "home_control": [
        "turn on", "turn off", "switch on", "switch off",
        "lock", "unlock", "open", "close", "dim", "brighten",
        "set temperature", "set thermostat", "increase", "decrease",
        "set the", "adjust",
    ],
    "question": [
        "what is", "what's", "how do", "how does", "how to",
        "why do", "why does", "who is", "who's", "where is",
        "when is", "when did",
        "tell me", "explain", "define",
    ],
}


def detect_intent(sentence, threshold=None):
    _wait_ready()
    if threshold is None:
        threshold = INTENT_THRESHOLD

    implicit_intent, implicit_conf = detect_implicit_intent(sentence)
    if implicit_intent is not None:
        return implicit_intent, implicit_conf

    # Keyword fast-path: skip embedding inference for obvious patterns
    lower = sentence.lower().strip()
    for intent_label, phrases in INTENT_KEYWORDS.items():
        for phrase in phrases:
            if lower == phrase or lower.startswith(phrase + " "):
                return intent_label, 0.90

    label, conf = intent_clf.classify(sentence, threshold)
    if label is None:
        return "unknown", 0.0
    return label, conf


# ==========================================================
# SLOT EXTRACTION
# ==========================================================

def extract_song(sentence):
    lower = sentence.lower()
    prefixes = [
        "play the song", "play song", "play the album",
        "play", "listen to", "put on", "start playing",
        "start music", "hear", "queue up", "queue",
        "spin", "drop", "crank up", "fire up", "blast",
        "pump up", "launch", "resume",
        "play the", "play me", "play my",
    ]
    stripped = strip_query_prefix(sentence)
    lower_stripped = stripped.lower()

    for text_to_check, label in [(lower_stripped, stripped), (lower, sentence)]:
        for prefix in sorted(prefixes, key=len, reverse=True):
            if text_to_check == prefix or text_to_check.startswith(prefix + " "):
                remainder = label[len(prefix):].strip()
                remainder = re.sub(r'\bfrom\s+(my\s+)?playlist\b', '', remainder).strip()
                remainder = re.sub(r'\bto\s+(?:my\s+|the\s+)?\w*\s*playlist\b', '', remainder).strip()
                remainder = re.sub(r'\bplaylist\b', '', remainder).strip()
                remainder = re.sub(r'^(music|some music|random music|some)\s+', '', remainder).strip()
                remainder = re.sub(r'\s+', ' ', remainder).strip()
                if remainder and not is_vague(remainder):
                    normalized = normalize(remainder)
                    words = set(normalized.lower().split())
                    if words.issubset(GENRE_WORDS | VAGUE_WORDS):
                        return None
                    if not is_actually_song(normalized):
                        return None
                    return remainder
                return None
    return None


# ==========================================================
# PLAYLIST NAME EXTRACTION
# ==========================================================

_PLAYLIST_PATTERNS = [
    # "create a playlist called workout" / "make playlist named chill"
    (r'(?:create|make|new|add)\s+(?:a\s+)?playlist\s+(?:called|named|as|titled)\s+(.+)', 1),
    # "create playlist workout"
    (r'(?:create|make|new)\s+playlist\s+(.+)', 1),
    # "delete playlist workout" / "remove playlist workout"
    (r'(?:delete|remove|destroy)\s+(?:the\s+)?playlist\s+(.+)', 1),
    # "rename playlist old to new" / "rename playlist old as new"
    (r'(?:rename|change)\s+(?:the\s+)?playlist\s+(.+?)\s+(?:to|as)\s+(.+)', 1),
    # "add to playlist workout" / "add song to playlist chill"
    (r'(?:add|save|put)\s+(?:this\s+|the\s+(?:song|track)\s+)?(?:to|into)\s+(?:my\s+|the\s+)?playlist\s+(.+)', 1),
    # "add to my workout playlist" / "save to the chill playlist"
    (r'(?:add|save|put)\s+(?:this\s+|the\s+(?:song|track)\s+)?(?:to|into)\s+(?:my\s+|the\s+)?(.+?)\s+playlist', 1),
    # "add to a playlist" / "add this to playlist" (no name given)
    (r'(?:add|save|put)\s+(?:this\s+|the\s+(?:song|track)\s+)?(?:to|into)\s+(?:a\s+|the\s+)?playlist\b', None),
    # "add Blinding Lights to workout" — add [song] to [playlist_name] (no "playlist" word)
    (r'(?:add|save)\s+.+?\s+(?:to|into)\s+(.+?)$', 1),
    # "play playlist workout" / "play my workout playlist"
    # Also handles "start playing my playlist" / "start playing English playlist"
    (r'(?:play|shuffle|start|resume|begin)\s+(?:playing|shuffling)\s+(?:my\s+|the\s+)?playlist\b', None),
    (r'(?:play|shuffle|start|resume|begin)\s+(?:playing|shuffling)\s+(?:my\s+|the\s+)?(.+?)\s+playlist', 1),
    (r'(?:play|shuffle|start|resume|begin)\s+(?:playing|shuffling)\s+(?:my\s+|the\s+)?(.+)$', 1),
    (r'(?:play|shuffle|start|resume)\s+(?:my\s+|the\s+)?playlist\s+(.+)', 1),
    (r'(?:play|shuffle|start|resume)\s+(?:my\s+|the\s+)?(.+?)\s+playlist', 1),
    # "what playlists do i have" / "list my playlists"
    (r'(?:list|show|what)\s+(?:are\s+)?(?:my\s+)?playlists', None),
    # "delete my workout playlist"
    (r'(?:delete|remove|destroy)\s+(?:my\s+|the\s+)?(.+?)\s+playlist', 1),
    # "rename my workout playlist to gym"
    (r'(?:rename|change)\s+(?:my\s+|the\s+)?(.+?)\s+playlist\s+(?:to|as)\s+(.+)', 1),
    # "exit playlist" / "leave playlist" / "stop playlist"
    (r'(?:exit|leave|quit|stop)\s+(?:the\s+|my\s+)?playlist\b', None),
    # "continue my playlist" / "resume my playlist"
    (r'(?:continue|resume)\s+(?:my\s+|the\s+)?playlist\b', None),
]

# Playlist action keywords (canonical action -> trigger phrases)
PLAYLIST_ACTION_KEYWORDS = {
    "create_playlist": [
        "create playlist", "make a playlist", "make playlist", "new playlist",
        "create a playlist", "add playlist", "start a playlist",
    ],
    "delete_playlist": [
        "delete playlist", "remove playlist", "destroy playlist",
        "delete my playlist", "remove my playlist", "erase playlist",
    ],
    "add_to_playlist": [
        "add to playlist", "add song to playlist", "save to playlist",
        "add this to playlist", "put in playlist", "add to my playlist",
    ],
    "remove_from_playlist": [
        "remove from playlist", "remove song from playlist",
        "delete from playlist", "take out of playlist",
    ],
    "play_playlist": [
        "play playlist", "play my playlist", "shuffle playlist",
        "start playlist", "resume playlist",
    ],
    "list_playlists": [
        "list playlists", "show playlists", "what playlists",
        "my playlists", "what are my playlists", "show my playlists",
    ],
    "rename_playlist": [
        "rename playlist", "change playlist name", "rename my playlist",
    ],
    "exit_playlist": [
        "exit playlist", "leave playlist", "quit playlist", "stop playlist",
        "exit the playlist", "leave the playlist",
    ],
    "continue_playlist": [
        "continue playlist", "resume playlist", "continue my playlist",
        "resume my playlist", "keep playing playlist",
    ],
}


def extract_song_from_playlist_command(sentence):
    """Extract song name from 'add X to (my) playlist' patterns. Returns song name or None."""
    lower = sentence.lower().strip()
    lower = re.sub(r'[.!?]+$', '', lower).strip()
    # "add Blinding Lights to my workout playlist" → song="Blinding Lights"
    # "add levitating to workout" → song="levitating"
    # "save starboy to my chill playlist" → song="starboy"
    patterns = [
        r'(?:add|save|put)\s+(.+?)\s+(?:to|into)\s+(?:my\s+|the\s+)?(?:\w+\s+)?playlist\b',
        r'(?:add|save|put)\s+(.+?)\s+(?:to|into)\s+(?:my\s+|the\s+)?playlist\b',
        r'(?:add|save|put)\s+(.+?)\s+(?:to|into)\s+(?:my\s+|the\s+)?\w+$',
    ]
    for pattern in patterns:
        match = re.search(pattern, lower)
        if match:
            song = match.group(1).strip()
            # Remove "this", "that", "the song", "the track"
            song = re.sub(r'^(this|that|the\s+song|the\s+track|the)\s+', '', song).strip()
            if song and not is_vague(song):
                # Capitalize first letter of each word for display
                return song.title() if song.islower() else song
    return None


GENRE_WORDS_EXTENDED = GENRE_WORDS | {
    "beats", "tunes", "vibes", "bangers", "bops", "songs", "music",
    "tracks", "jams", "melodies", "anthems", "hits",
}


def extract_genre_query(sentence):
    """Extract genre-related query from text like 'maybe indie music', 'some rock please'.
    Returns the genre query string or None."""
    t = sentence.lower().strip()
    # Strip filler / politeness prefixes
    t = re.sub(r'^(?:maybe|perhaps|just|just want|can you|could you|please|'
               r'i (?:want|need|like|feel like)\s+(?:to\s+)?|'
               r'let(?:s|\'s)\s+(?:listen to\s+|play\s+)?|'
               r'how about|what about|'
               r'start playing|how\'?s about)\s*', '', t)
    # Strip common play/put/listen prefixes
    t = re.sub(r'^(?:play|put on|put|spin|drop|crank up|fire up|blast|pump up|launch|listen to|hear)\s+(?:some\s+|me\s+|the\s+)?', '', t)
    # Also strip leading "some"/"a" if present
    t = re.sub(r'^(?:some|a|an|the)\s+', '', t)
    t = re.sub(r'[.!?]+$', '', t).strip()
    # Strip trailing filler
    t = re.sub(r'\s*(?:please|thanks|thank you|man|bro|buddy)\s*$', '', t).strip()
    t = re.sub(r'\s*(?:on|now|for me|right now)\s*$', '', t).strip()
    if not t:
        return None
    # Check if what remains contains genre words
    words = set(t.split())
    meaningful = words - {"a", "an", "the", "some", "any", "good", "nice", "great", "my", "me"}
    if meaningful and meaningful.issubset(GENRE_WORDS | VAGUE_WORDS | GENRE_WORDS_EXTENDED):
        return t
    # Also check if text starts with or contains a genre word prominently
    for gw in sorted(GENRE_WORDS, key=len, reverse=True):
        if gw in t:
            return t
    return None


def extract_playlist_name(sentence):
    """Extract playlist name from text. Returns (name, new_name) or (None, None)."""
    lower = sentence.lower().strip()
    lower = re.sub(r'[.!?]+$', '', lower).strip()
    new_name = None

    for pattern, group_idx in _PLAYLIST_PATTERNS:
        match = re.search(pattern, lower)
        if match:
            groups = match.groups()
            if group_idx is None:
                # list_playlists pattern — no name needed
                return None, None
            name = groups[group_idx - 1].strip() if group_idx <= len(groups) else None
            # For rename patterns, second group is the new name
            if len(groups) >= 2 and group_idx == 1:
                new_name = groups[1].strip()
            if name:
                # Clean common filler words
                name = re.sub(r'\b(the|a|an|my|called|named|titled)\b', '', name).strip()
                name = re.sub(r'\bplaylist\b', '', name).strip()
                name = re.sub(r'\s+', ' ', name).strip()
                if name:
                    return name, new_name

    return None, None


def detect_playlist_action(sentence):
    """Detect playlist-specific action from text. Returns (action, confidence) or (None, 0)."""
    lower = sentence.lower()
    # First try exact phrase matching
    for label, phrases in PLAYLIST_ACTION_KEYWORDS.items():
        for phrase in phrases:
            if phrase in lower:
                return label, 1.0
    # Fallback: check if text contains both an action verb and "playlist"
    if "playlist" in lower:
        verb_map = [
            (r'\b(?:add|save|put)\b', "add_to_playlist"),
            (r'\b(?:delete|remove|destroy|erase)\b', "delete_playlist"),
            (r'\b(?:rename|change)\b', "rename_playlist"),
            (r'\b(?:play|shuffle|start|resume)\b', "play_playlist"),
            (r'\b(?:list|show|what)\b', "list_playlists"),
            (r'\b(?:create|make|new)\b', "create_playlist"),
            (r'\b(?:exit|leave|quit)\b', "exit_playlist"),
            (r'\b(?:continue|resume)\b', "continue_playlist"),
        ]
        for pattern, action in verb_map:
            if re.search(pattern, lower):
                return action, 0.8
    return None, 0.0


def extract_temperature(sentence):
    patterns = [
        r'(\d+)\s*(degree|degrees|celsius|fahrenheit|c|f)',
        r'(degree|degrees|celsius|fahrenheit)\s*(\d+)',
        r'temperature\s*(?:to|at|of)?\s*(\d+)',
        r'set\s*(?:to|at|it)?\s*(\d+)\s*(?:degree|degrees)',
        r'(\d+)\s*°',
        r'\b(?:temperature|temp|thermostat)\b.{0,10}?(\d{1,3})\b',
        r'\bac\b\s*(?:to|at|set|on)?\s*(\d{1,3})\b',
    ]
    for pattern in patterns:
        match = re.search(pattern, sentence.lower())
        if match:
            groups = match.groups()
            for g in groups:
                if g and g.isdigit():
                    return int(g)
    return None


def extract_percentage(sentence):
    patterns = [
        r'(\d+)\s*%',
        r'(\d+)\s*(percent|per cent|percentage)',
        r'(percent|per cent|percentage)\s*(\d+)',
    ]
    for pattern in patterns:
        match = re.search(pattern, sentence.lower())
        if match:
            groups = match.groups()
            for g in groups:
                if g and g.isdigit():
                    return int(g)
    return None


def extract_speed(sentence):
    patterns = [
        r'speed\s*(?:to|at)?\s*(\d+)',
        r'(\d+)\s*speed',
        r'level\s*(\d+)',
    ]
    for pattern in patterns:
        match = re.search(pattern, sentence.lower())
        if match:
            return int(match.group(1))
    return None


def extract_time_value(sentence):
    patterns = [
        r'(\d+)\s*(?:minutes|minute|mins|min)\b',
        r'(\d+)\s*(?:hours|hour|hrs|hr)\b',
        r'(\d+)\s*(?:seconds|second|secs|sec)\b',
    ]
    for pattern in patterns:
        match = re.search(pattern, sentence.lower())
        if match:
            return int(match.group(1))
    return None


_SOURCE_PATTERNS = [
    r'(?:hdmi|av|component|composite)\s*\d',
    r'netflix', r'youtube', r'prime\s*video', r'disney\s*plus',
    r'hotstar', r'appletv', r'apple\s*tv', r'chromecast',
    r'roku', r'fire\s*stick', r'antenna', r'cable',
    r'blu\s*ray', r'dvd', r'usb', r'airplay', r'hdtv',
    r'satellite', r'pc', r'laptop',
]


def extract_source(sentence):
    lower = sentence.lower()
    for pattern in _SOURCE_PATTERNS:
        match = re.search(r'\b' + pattern + r'\b', lower)
        if match:
            return match.group(0)
    match = re.search(r'(?:to|on|input|source)\s+(hdmi\s*\d|netflix|youtube)', lower)
    if match:
        return match.group(1)
    return None


def extract_volume(sentence):
    if not re.search(r'\b(?:volume|vol\.?|loudness)\b', sentence.lower()):
        return None
    patterns = [
        r'(?:volume|vol\.?)\s*(?:up|down)?\s*(?:to|at|of|is|=)?\s*(\d{1,3})',
        r'(\d{1,3})\s*(?:%|percent)?\s*(?:volume|vol\.?)',
        r'set\s*(?:it|the tv|tv)?\s*to\s*(\d{1,3})',
    ]
    for pattern in patterns:
        match = re.search(pattern, sentence.lower())
        if match:
            return int(match.group(1))
    return None


def extract_value(sentence):
    v = extract_temperature(sentence)
    if v is not None: return v
    v = extract_percentage(sentence)
    if v is not None: return v
    v = extract_speed(sentence)
    if v is not None: return v
    v = extract_time_value(sentence)
    if v is not None: return v
    v = extract_volume(sentence)
    if v is not None: return v
    v = extract_source(sentence)
    if v is not None: return v
    return None


# ==========================================================
# SLOT DETECTORS — keyword-first + semantic fallback
# ==========================================================

def detect_device(sentence):
    _wait_ready()
    lower = sentence.lower()
    device_keywords = {}
    for label, examples in device_examples.items():
        device_keywords[label] = examples

    matched = []
    for label, keywords in device_keywords.items():
        for kw in keywords:
            if re.search(r'\b' + re.escape(kw) + r'\b', lower):
                matched.append((label, len(kw)))
    if matched:
        matched.sort(key=lambda x: -x[1])
        return matched[0][0], 1.0

    label, conf = device_clf.classify(sentence, DEVICE_THRESHOLD)
    if label is None:
        return None, 0.0
    if re.search(r'\bsystem\b', lower) and conf < 0.5:
        return None, 0.0
    return label, conf


def detect_action(sentence, inverted=False):
    _wait_ready()
    lower = sentence.lower()

    # Input/source switching — catches "switch the tv to hdmi 1",
    # "change input to netflix", "go to hdmi 2". Requires a source token
    # after "to" so "change the fan speed to 5" does not misfire.
    source_tok = (r'(?:hdmi|av|component|composite)\s*\d|netflix|youtube|'
                  r'prime\s*video|disney\s*plus|hotstar|appletv|chromecast|'
                  r'roku|fire\s*stick|antenna|cable|blu\s*ray|dvd|usb|airplay|'
                  r'hdtv|satellite')
    if re.search(
        rf'\b(?:change|switch|set|go|put)\b[^.,!?]{{0,20}}?\b(?:input|source)\b'
        rf'|\b(?:input|source)\b[^.,!?]{{0,15}}?\b(?:to|on)\s+(?:{source_tok})\b'
        rf'|\b(?:switch|change)\b[^.,!?]{{0,20}}?\bto\s+(?:{source_tok})\b'
        rf'|\b(?:go|put|turn)\b[^.,!?]{{0,15}}?\b(?:to|on)\s+(?:{source_tok})\b',
        lower,
    ):
        return "change_input", 1.0

    matched = []
    for label, phrases in ACTION_KEYWORDS.items():
        for phrase in phrases:
            if phrase in lower:
                matched.append((label, len(phrase)))
    if matched:
        matched.sort(key=lambda x: -x[1])
        label = matched[0][0]
        if inverted:
            label = ACTION_INVERSION_MAP.get(label, label)
        return label, 1.0

    if re.search(r'\bset\b', lower):
        val_temp = re.search(r'(\d+)\s*(degree|degrees|celsius|fahrenheit)', lower)
        val_pct = re.search(r'(\d+)\s*(%|percent)', lower)
        val_spd = re.search(r'speed.*?(\d+)|(\d+).*?speed', lower)
        if re.search(r'\bvolume\b', lower) and re.search(r'\d+', lower):
            return "set_volume", 1.0
        if val_temp or re.search(r'(degree|celsius|fahrenheit|temperature|temp)', lower):
            if re.search(r'\b(ac|thermostat|temp|cooler|heater|warm|cool)\b', lower):
                return "set_temperature", 1.0
        if val_pct or re.search(r'\bbrightness\b', lower) or re.search(r'\blight', lower):
            return "set_brightness", 1.0
        if val_spd or (re.search(r'\bfan\b', lower) and re.search(r'\bspeed\b', lower)):
            return "set_speed", 1.0

    cleaned = lower
    noise_words = [
        "the", "a", "an", "my", "in", "to", "at", "of", "and",
        "lights", "light", "fan", "ac", "curtains", "curtain",
        "tv", "television", "speaker", "speakers", "room",
        "please", "just", "back", "actually", "no",
    ]
    for word in noise_words:
        cleaned = re.sub(r'\b' + re.escape(word) + r'\b', '', cleaned)
    cleaned = re.sub(r'\s+', ' ', cleaned).strip()

    if not cleaned:
        return None, 0.0

    label, conf = action_clf.classify(cleaned, ACTION_THRESHOLD)
    if label is None:
        return None, 0.0
    if inverted:
        label = ACTION_INVERSION_MAP.get(label, label)
    return label, conf


def detect_room(sentence):
    _wait_ready()
    lower = sentence.lower()
    room_keywords = {}
    for label, examples in room_examples.items():
        room_keywords[label] = examples

    matched = []
    for label, keywords in room_keywords.items():
        for kw in keywords:
            if re.search(r'\b' + re.escape(kw) + r'\b', lower):
                matched.append((label, len(kw)))
    if matched:
        matched.sort(key=lambda x: -x[1])
        return matched[0][0], 1.0

    label, conf = room_clf.classify(sentence, ROOM_THRESHOLD)
    if label is None:
        return None, 0.0
    return label, conf


# ==========================================================
# SLOT CONFIDENCE
# ==========================================================

def compute_slot_confidence(slots, confidences, intent):
    relevant = {
        "music": ["song_name", "action"],
        "home_control": ["appliance", "action", "room", "value"],
        "question": ["question"],
    }.get(intent, [])

    if not relevant:
        return 0.0

    scores = []
    for field in relevant:
        if slots.get(field) is not None:
            scores.append(confidences.get(field, 0.0))
        else:
            scores.append(0.0)

    return float(np.mean(scores)) if scores else 0.0


# ==========================================================
# MAIN DETECTOR
# ==========================================================

PLAYBACK_CONTROLS = {"pause", "stop", "next", "previous", "resume", "continue", "shuffle", "repeat", "repeat_off", "skip"}

_DEVICE_CONTROL_ACTIONS = {
    "on", "off", "toggle", "restart",
    "increase_volume", "decrease_volume", "set_volume", "mute", "unmute",
    "change_input", "next", "previous",
    "increase_brightness", "decrease_brightness", "set_brightness",
    "increase_speed", "decrease_speed", "set_speed",
    "set_temperature", "open", "close", "lock", "unlock",
    "water", "check_status", "feed", "clean", "arm", "disarm",
}

_TV_DEFAULT_ACTIONS = {
    "change_input", "set_volume", "increase_volume", "decrease_volume",
    "mute", "unmute", "next", "previous",
}

def detect_command(user_input, playing_music=False):
    _wait_ready()
    text = normalize(user_input)
    original = user_input

    # Check implicit intent before negation so "cannot see" → home_control
    # isn't destroyed by negation stripping "cannot".
    implicit_intent, implicit_conf = detect_implicit_intent(text)
    if implicit_intent is not None:
        output = {
            "intent": implicit_intent,
            "slots": {
                "song_name": None, "appliance": None,
                "action": None, "room": None,
                "value": None, "question": original if implicit_intent == "question" else None,
                "playlist_name": None,
            },
            "confidence": {"intent": implicit_conf, "slots": 1.0},
        }
        return output

    is_negated, negated_text = detect_negation(text)
    if is_negated:
        text = normalize(negated_text)

    output = {
        "intent": None,
        "slots": {
            "song_name": None, "appliance": None,
            "action": None, "room": None,
            "value": None, "question": None,
            "playlist_name": None,
        },
        "confidence": {"intent": 0.0, "slots": 0.0},
    }

    # If user says a playback control, force music intent
    # But skip if "playlist" is mentioned — those are playlist actions, not playback controls
    first_word = text.split()[0] if text else ""
    if first_word in PLAYBACK_CONTROLS and "playlist" not in text.lower():
        output["intent"] = "music"
        output["confidence"]["intent"] = 0.85
        action, act_conf = detect_action(text)
        # "stop repeating" / "stop repeat" → repeat_off
        if first_word == "stop" and re.search(r'\brepeat(?:ing)?\b', text):
            action = "repeat_off"
        output["slots"]["action"] = action if action in PLAYBACK_CONTROLS else first_word
        output["confidence"]["slots"] = compute_slot_confidence(
            output["slots"], {"action": 1.0}, "music"
        )
        return output

    # Natural media-control phrases that don't start with a PLAYBACK_CONTROLS word.
    # e.g. "turn on repeat", "put on repeat", "enable shuffle", "loop this song"
    stripped_text = strip_query_prefix(original).lower().strip()
    # "play English on repeat" — if "English" is a playlist name, play it with repeat
    stripped_for_pl_repeat = strip_query_prefix(original).lower().strip()
    stripped_for_pl_repeat = re.sub(r'[.!?]+$', '', stripped_for_pl_repeat).strip()
    pl_repeat_match = re.match(
        r'^(?:play|put|set|turn)\s+(.+?)\s+on\s+(repeat|shuffle)\s*$', stripped_for_pl_repeat
    )
    if pl_repeat_match:
        candidate = pl_repeat_match.group(1).strip()
        mode = pl_repeat_match.group(2)
        from playlist_manager import get_playlist_manager
        existing = get_playlist_manager().get_playlist_names()
        for pl_name in existing:
            if pl_name.lower() == candidate:
                output["intent"] = "music"
                output["confidence"]["intent"] = 0.9
                output["slots"]["action"] = "play_playlist"
                output["slots"]["playlist_name"] = pl_name
                output["slots"]["song_name"] = None
                output["slots"]["repeat_mode"] = "track" if mode == "repeat" else "shuffle"
                output["confidence"]["slots"] = compute_slot_confidence(
                    output["slots"], {"action": 1.0, "playlist_name": 1.0, "repeat_mode": 1.0}, "music"
                )
                return output

    # "play english" — if "english" matches a playlist name, set playlist_name for confirmation
    if stripped_for_pl_repeat.startswith("play "):
        candidate = stripped_for_pl_repeat[5:].strip()
        if candidate:
            from playlist_manager import get_playlist_manager
            existing = get_playlist_manager().get_playlist_names()
            for pl_name in existing:
                if pl_name.lower() == candidate:
                    output["intent"] = "music"
                    output["confidence"]["intent"] = 0.9
                    output["slots"]["action"] = "play"
                    output["slots"]["playlist_name"] = pl_name
                    output["slots"]["song_name"] = None
                    output["confidence"]["slots"] = 1.0
                    return output

    media_phrase_patterns = [
        (r'\b(?:turn|put|set|play)\s+(?:it\s+|this\s+|the\s+(?:song|track|music)\s+)?on\s+repeat\b', "repeat"),
        (r'\benable\s+repeat(?:ing)?\b', "repeat"),
        (r'\bstart\s+repeat(?:ing)?\b', "repeat"),
        (r'\bloop\s+(?:it|this|the\s+(?:song|track))\b', "repeat"),
        (r'\b(?:turn|put|set|play)\s+(?:it\s+|this\s+|the\s+(?:song|track|music)\s+)?on\s+shuffle\b', "shuffle"),
        (r'\benable\s+shuffle\b', "shuffle"),
        (r'\b(?:turn|put|set)\s+(?:it\s+|the\s+(?:song|track|music)\s+)?off\s+repeat\b', "repeat_off"),
        (r'\bdisable\s+repeat(?:ing)?\b', "repeat_off"),
        (r'\bstop\s+repeat(?:ing)?\b', "repeat_off"),
    ]
    for pattern, action in media_phrase_patterns:
        if re.search(pattern, stripped_text):
            output["intent"] = "music"
            output["confidence"]["intent"] = 0.85
            output["slots"]["action"] = action
            output["confidence"]["slots"] = compute_slot_confidence(
                output["slots"], {"action": 1.0}, "music"
            )
            return output

    # Early playlist detection: "add X to Y" patterns that bypass the main classifier
    # Handles "add Blinding Lights to workout" which the embedder misclassifies
    early_playlist_patterns = [
        (r'\b(?:add|save)\b.+\b(?:to|into)\b\s+\w+(?:\s+\w+)?$', "add_to_playlist"),
    ]
    for pattern, pl_action in early_playlist_patterns:
        if re.search(pattern, stripped_text):
            playlist_name, new_name = extract_playlist_name(original)
            song_name = extract_song_from_playlist_command(original)
            if playlist_name:
                output["intent"] = "music"
                output["confidence"]["intent"] = 0.8
                output["slots"]["action"] = pl_action
                output["slots"]["song_name"] = song_name
                output["slots"]["playlist_name"] = playlist_name
                slot_confs = {"action": 1.0, "playlist_name": 1.0, "song_name": 1.0 if song_name else 0.0}
                output["confidence"]["slots"] = compute_slot_confidence(output["slots"], slot_confs, "music")
                return output

    intent, intent_conf = detect_intent(text)
    output["intent"] = intent
    output["confidence"]["intent"] = intent_conf

    # Force home_control for explicit device/action commands the embedder may
    # miss (e.g. "channel up", "switch to hdmi 2" with no device word).
    if intent in ("unknown", "question"):
        _fdev, _ = detect_device(text)
        _fact, _ = detect_action(text)
        if _fdev or (_fact and _fact in _DEVICE_CONTROL_ACTIONS):
            intent = "home_control"
            intent_conf = max(intent_conf, 0.6)
            output["intent"] = intent
            output["confidence"]["intent"] = intent_conf

    # Playlist action recovery: if text has a playlist action, ensure action is set
    # Handles "add Blinding Lights to my playlist" (detect_intent may return music with low conf)
    playlist_action, playlist_conf = detect_playlist_action(original)
    if playlist_action:
        playlist_name, new_name = extract_playlist_name(original)
        # Extract song name for add_to_playlist / remove_from_playlist
        song_name = extract_song_from_playlist_command(original)
        output["intent"] = "music"
        output["confidence"]["intent"] = max(playlist_conf, intent_conf)
        output["slots"]["action"] = playlist_action
        output["slots"]["song_name"] = song_name
        output["slots"]["playlist_name"] = playlist_name
        output["slots"]["new_playlist_name"] = new_name
        slot_confs = {
            "action": playlist_conf,
            "song_name": 1.0 if song_name else 0.0,
            "playlist_name": 1.0 if playlist_name else 0.0,
        }
        output["confidence"]["slots"] = compute_slot_confidence(output["slots"], slot_confs, "music")
        return output

    if intent == "unknown":
        song = extract_song(original)
        if song:
            output["intent"] = "music"
            output["slots"]["song_name"] = song
            slot_confs = {"song_name": 1.0, "action": 0.0}
            output["confidence"]["slots"] = compute_slot_confidence(output["slots"], slot_confs, "music")
            return output
        # Strip polite prefixes and re-detect (handles "can you play X", etc.)
        stripped = strip_query_prefix(original)
        if stripped and stripped != original:
            new_intent, new_conf = detect_intent(stripped)
            song2 = extract_song(stripped) if new_intent != "unknown" else None
            if new_intent == "music" or song2:
                output["intent"] = "music"
                output["confidence"]["intent"] = new_conf if not song2 else 0.85
                output["slots"]["song_name"] = song2
                slot_confs = {"song_name": 1.0 if song2 else 0.0, "action": 0.0}
                output["confidence"]["slots"] = compute_slot_confidence(output["slots"], slot_confs, "music")
                return output
            if new_intent == "home_control":
                output["intent"] = "home_control"
                output["confidence"]["intent"] = new_conf
                return output
        # "play [entity]" that isn't a song → question (game/sport/instrument/activity)
        # Check original text and any prefix-stripped variants
        lower_text = text.lower().strip()
        play_texts = [lower_text]
        stripped_play = strip_query_prefix(original)
        if stripped_play and stripped_play.lower().strip() != lower_text:
            play_texts.append(stripped_play.lower().strip())
        for text_candidate in play_texts:
            if text_candidate.startswith("play "):
                entity = text_candidate[5:].strip()
                if entity and entity not in GENRE_WORDS and not is_vague(entity):
                    if entity in NON_MUSIC_ACTIVITIES:
                        output["intent"] = "question"
                        output["slots"]["question"] = original
                        output["confidence"]["slots"] = 1.0
                        return output
        # Final fallback: any plausible "play/hear X" where X is not vague/genre/non-music
        song_prefixes = ("play ", "play me ", "play the song ", "hear ", "listen to ")
        texts_to_check = [lower_text]
        stripped = strip_query_prefix(original)
        if stripped and stripped.lower().strip() != lower_text:
            texts_to_check.append(stripped.lower().strip())
        for text_candidate in texts_to_check:
            for prefix in song_prefixes:
                if text_candidate.startswith(prefix):
                    entity = text_candidate[len(prefix):].strip()
                    if entity and not is_vague(entity) and entity not in GENRE_WORDS and entity not in NON_MUSIC_ACTIVITIES:
                        output["intent"] = "music"
                        output["slots"]["song_name"] = entity
                        slot_confs = {"song_name": 1.0, "action": 0.0}
                        output["confidence"]["slots"] = compute_slot_confidence(output["slots"], slot_confs, "music")
                        return output
        return output

    if intent == "music":
        # Negated "play music" → home_control (user wants to stop/manage playback)
        if is_negated:
            output["intent"] = "home_control"
            output["confidence"]["intent"] = intent_conf
            output["slots"]["action"] = "off"
            output["confidence"]["slots"] = 1.0
            return output

        # Playlist actions: "create playlist", "add to playlist", "play playlist", etc.
        playlist_action, playlist_conf = detect_playlist_action(original)
        if playlist_action:
            playlist_name, new_name = extract_playlist_name(original)
            output["slots"]["action"] = playlist_action
            output["slots"]["playlist_name"] = playlist_name
            output["slots"]["new_playlist_name"] = new_name
            # For play_playlist, also try to extract song name if present
            if playlist_action == "play_playlist" and playlist_name:
                output["slots"]["song_name"] = None
            slot_confs = {
                "action": playlist_conf,
                "playlist_name": 1.0 if playlist_name else 0.0,
            }
            output["confidence"]["slots"] = compute_slot_confidence(output["slots"], slot_confs, "music")
            return output

        # Detect "play the next song", "play next track", etc. as action=next
        playback_command_patterns = [
            (r'\bplay\s+(?:the\s+)?next\s+(?:song|track|one)\b', "next"),
            (r'\bplay\s+(?:the\s+)?previous\s+(?:song|track|one)\b', "previous"),
            (r'\bplay\s+(?:the\s+)?last\s+(?:song|track|one)\b', "previous"),
            (r'\bskip\s+(?:to\s+)?(?:the\s+)?next\s+(?:song|track|one)\b', "next"),
            (r'\bgo\s+to\s+(?:the\s+)?next\s+(?:song|track|one)\b', "next"),
            (r'\bgo\s+to\s+(?:the\s+)?previous\s+(?:song|track|one)\b', "previous"),
        ]
        stripped_text = strip_query_prefix(original).lower().strip()
        stripped_text = re.sub(r'[.!?]+$', '', stripped_text).strip()
        for pattern, playback_action in playback_command_patterns:
            if re.search(pattern, stripped_text):
                output["slots"]["action"] = playback_action
                output["slots"]["song_name"] = None
                output["confidence"]["slots"] = 1.0
                return output

        song = extract_song(original)
        if not song:
            # Try genre extraction ("maybe indie music", "some rock", "put some beats on")
            genre_q = extract_genre_query(original)
            if genre_q:
                song = genre_q
        output["slots"]["song_name"] = song
        media_actions = {"play", "pause", "stop", "next", "previous",
                         "resume", "shuffle", "repeat"}
        if not song:
            action, act_conf = detect_action(text, inverted=is_negated)
            # "play violin", "play tag" etc. — classifier sees music but
            # the entity is a non-music activity. Route to question (LLM).
            stripped = strip_query_prefix(original)
            if stripped and stripped.lower().startswith("play "):
                stripped = stripped[5:].strip()
            if stripped and stripped.lower() in NON_MUSIC_ACTIVITIES:
                output["intent"] = "question"
                output["slots"]["question"] = original
                output["confidence"]["slots"] = 1.0
                return output
            if action in media_actions:
                output["slots"]["action"] = action
        slot_confs = {"song_name": 1.0 if song else 0.0,
                      "action": 1.0 if output["slots"]["action"] else 0.0}
        output["confidence"]["slots"] = compute_slot_confidence(output["slots"], slot_confs, "music")
        return output

    if intent == "question":
        # "play poker face" classified as question due to "poker" being
        # in NON_MUSIC_ACTIVITIES — try to extract a real song.
        song = extract_song(original)
        if song:
            output["intent"] = "music"
            output["slots"]["song_name"] = song
            slot_confs = {"song_name": 1.0, "action": 0.0}
            output["confidence"]["slots"] = compute_slot_confidence(output["slots"], slot_confs, "music")
            return output
        output["slots"]["question"] = original
        output["confidence"]["slots"] = 1.0
        return output

    if intent == "home_control":
        appliance, appl_conf = detect_device(text)
        action, act_conf = detect_action(text, inverted=is_negated)
        room, room_conf = detect_room(text)
        val = extract_value(text)

        # "is the light on" style status questions — check state, don't toggle.
        # Applies before detect_action, since such questions contain on/off words.
        if re.match(r'^(is|are|do|does|has|have)\b', text.strip().lower()):
            action = "check_status"
            act_conf = 1.0
        elif (re.match(r'^(what|how)\b', text.strip().lower())
              and re.search(r'\b(?:is|are)\b', text)
              and action in ("on", "off")):
            # "what channel is the tv on" / "how's the tv on" → status, not toggle.
            action = "check_status"
            act_conf = 1.0

        # If no action detected and text is a question (what/how/is/are + appliance),
        # this is a status question, not a control command
        question_words = ("what", "how", "what's", "what is", "how's", "how is",
                          "is the", "is my", "are the", "are my")
        if not action and any(text.startswith(qw) for qw in question_words):
            output["intent"] = "question"
            output["slots"]["question"] = original
            output["confidence"]["intent"] = 0.6
            output["confidence"]["slots"] = 1.0
            return output

        output["slots"]["appliance"] = appliance
        output["slots"]["action"] = action
        output["slots"]["room"] = room
        output["slots"]["value"] = val

        ctx = get_context()
        if not output["slots"]["appliance"]:
            resolved = ctx.resolve_slot("appliance", None)
            if resolved:
                output["slots"]["appliance"] = resolved
        if not output["slots"]["room"]:
            resolved = ctx.resolve_slot("room", None, output["slots"]["appliance"])
            if resolved:
                output["slots"]["room"] = resolved

        # Media-only actions with no device mentioned default to the TV.
        if not output["slots"]["appliance"] and action in _TV_DEFAULT_ACTIONS:
            output["slots"]["appliance"] = "tv"
            appl_conf = max(appl_conf, 0.7)

        # "switch" is also a router device keyword; input switching almost always
        # means the TV unless the user named another media device explicitly.
        if action == "change_input":
            if re.search(r'\btv\b|television|\bscreen\b', text):
                output["slots"]["appliance"] = "tv"
                appl_conf = max(appl_conf, 0.8)
            elif output["slots"]["appliance"] in (None, "router"):
                output["slots"]["appliance"] = "tv"
                appl_conf = max(appl_conf, 0.7)

        slot_confs = {
            "appliance": appl_conf, "action": act_conf,
            "room": room_conf, "value": 1.0 if val is not None else 0.0,
        }
        output["confidence"]["slots"] = compute_slot_confidence(output["slots"], slot_confs, "home_control")
        return output

    return output


# ==========================================================
# SPLITTER INTERFACE
# ==========================================================

class ContextMemory:
    def __init__(self, max_turns: int = 10):
        self.max_turns = max_turns
        self.turns = []
        self.music_context = {
            "last_query": None,
            "played_songs": [],
        }

    def update(self, result: dict, raw_text: str = ""):
        self.turns.append({
            "text": raw_text,
            "intent": result.get("intent"),
            "slots": result.get("slots", {}),
            "timestamp": time.time(),
        })
        if len(self.turns) > self.max_turns:
            self.turns.pop(0)
        if result.get("intent") == "music" and result.get("slots", {}).get("song_name"):
            self.music_context["last_query"] = result["slots"]["song_name"]

    def mark_song_played(self, title: str):
        self.music_context["played_songs"].append(title)
        if len(self.music_context["played_songs"]) > 10:
            self.music_context["played_songs"].pop(0)

    def get_music_context(self) -> dict:
        return dict(self.music_context)

    def resolve_slot(self, slot_name: str, current_value, appliance_hint=None):
        if current_value:
            return current_value
        for turn in reversed(self.turns):
            slots = turn.get("slots", {})
            if turn.get("intent") == "home_control":
                if slot_name == "room" and slots.get("room"):
                    if not appliance_hint or slots.get("appliance") == appliance_hint:
                        return slots["room"]
                if slot_name == "appliance" and slots.get("appliance"):
                    return slots["appliance"]
        return None

    def get_recent_turns(self, n: int = 3) -> list:
        return list(self.turns[-n:])

    def reset(self):
        self.turns.clear()
        self.music_context = {"last_query": None, "played_songs": []}


class SemanticIntentEngine:
    def predict(self, text: str, context: ContextMemory = None) -> dict:
        return detect_command(text)


_context_memory = ContextMemory()


def get_context() -> ContextMemory:
    return _context_memory


# ==========================================================
# MAIN LOOP
# ==========================================================

if __name__ == "__main__":
    print("\nUNOQ Semantic Assistant v3")
    print("Type 'exit' to quit.\n")

    while True:
        user_input = input("You: ").strip()
        if user_input.lower() in ["exit", "quit"]:
            print("\nGoodbye!")
            break
        if user_input == "":
            continue

        start = time.perf_counter()
        result = detect_command(user_input)
        end = time.perf_counter()

        import json
        print("\nDetected Command\n")
        print(json.dumps(result, indent=2))
        print(f"\nResponse Time: {(end-start):.3f} sec")

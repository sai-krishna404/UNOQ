"""
Semantic Splitter - Human-level command segmentation using embeddings and intent coherence.
Replaces all rule-based splitting with semantic understanding.
"""

from collections import OrderedDict
from intent import get_embedding, SemanticIntentEngine, get_context
from sentence_transformers.util import cos_sim
import numpy as np
import re
import json
import threading

SEGMENTATION_THRESHOLD = 0.85
INTENT_SHIFT_THRESHOLD = 0.72
CONTEXT_CONTINUITY_THRESHOLD = 0.76

_MAX_CACHE = 500
_splitter_embedding_cache: OrderedDict = OrderedDict()
_cache_lock = threading.Lock()

def get_splitter_embedding(text: str) -> np.ndarray:
    """Get cached embedding for text using shared model."""
    with _cache_lock:
        if text in _splitter_embedding_cache:
            _splitter_embedding_cache.move_to_end(text)
            return _splitter_embedding_cache[text]
        emb = get_embedding(text)
        _splitter_embedding_cache[text] = emb
        if len(_splitter_embedding_cache) > _MAX_CACHE:
            _splitter_embedding_cache.popitem(last=False)
        return emb

class SemanticSplitter:
    def __init__(self):
        self.intent_engine = SemanticIntentEngine()
        self.context = get_context()
        self._lock = threading.Lock()

    def normalize(self, text: str) -> str:
        text = text.lower().strip()
        text = re.sub(r'\s+', ' ', text)
        return text

    def semantic_chunks(self, text: str):
        text = self.normalize(text)
        
        sentences = re.split(r'(?<=[.!?])\s+', text)
        if len(sentences) == 1:
            sentences = re.split(r',\s+', text)
            # Apply connector-level split to each sentence (handles no-comma cases like "play music then stop")
            connector_pat = r'\s+(?:and\s+then\s+finally|then\s+finally|and\s+then|also|after that|and\s+finally|and\s+also)\s+'
            expanded = []
            for s in sentences:
                sub = re.split(connector_pat, s)
                expanded.extend([x.strip() for x in sub if x.strip()])
            sentences = expanded
        
        raw_chunks = []
        for s in sentences:
            s = s.strip()
            if not s:
                continue
            sub = re.split(r'\s+and\s+', s)
            raw_chunks.extend([x.strip() for x in sub if x.strip()])
        
        merged = []
        i = 0
        while i < len(raw_chunks):
            chunk = raw_chunks[i]
            if re.match(r'^(if|when)\b', chunk, re.IGNORECASE) and not re.search(r'\b(then|otherwise)\b', chunk, re.IGNORECASE):
                if i + 1 < len(raw_chunks):
                    merged.append(chunk + ' and ' + raw_chunks[i+1])
                    i += 2
                else:
                    merged.append(chunk)
                    i += 1
            else:
                merged.append(chunk)
                i += 1

        # Merge music fragments: "play X and Y" when Y isn't a standalone command
        music_prefixes = ('play', 'queue', 'shuffle', 'search', 'find', 'listen to')
        command_starters = ('play', 'queue', 'set', 'turn', 'switch', 'open', 'close',
            'lock', 'unlock', 'dim', 'mute', 'pause', 'resume', 'stop', 'start',
            'what', 'who', 'when', 'where', 'why', 'how', 'tell', 'explain',
            'list', 'show', 'create', 'add', 'delete', 'remove', 'skip',
            'brighten', 'dim', 'increase', 'decrease', 'reduce', 'lower', 'raise',
            'rename', 'save')
        final = []
        i = 0
        while i < len(merged):
            if i + 1 < len(merged):
                left = merged[i].lower().strip()
                right = merged[i+1].lower().strip()
                if any(left.startswith(p) for p in music_prefixes):
                    if not any(right.startswith(v) for v in command_starters):
                        final.append(merged[i] + ' and ' + merged[i+1])
                        i += 2
                        continue
            final.append(merged[i])
            i += 1
        return final
    
    def get_embeddings(self, texts):
        return np.array([get_splitter_embedding(t) for t in texts])
    
    def compute_similarity(self, emb1, emb2):
        return float(cos_sim(emb1, emb2)[0][0])
    
    def _strip_connectors(self, text: str) -> str:
        text = text.strip()
        for prefix in ['then finally ', 'and then finally ', 'and then ', 'then ', 'after that ', 'and finally ', 'finally ', 'and also ', 'also ', 'and ']:
            if text.startswith(prefix):
                return text[len(prefix):].strip()
        if text.endswith(' again'):
            text = text[:-6].strip()
        return text
    
    def _strip_adverbs(self, text: str) -> str:
        text = text.strip()
        for prefix in ['immediately ', 'gradually ', 'rapidly ', 'slowly ', 'quickly ']:
            if text.startswith(prefix):
                return text[len(prefix):].strip()
        return text

    def predict_intent_quick(self, text: str):
        clean = self._strip_connectors(text)
        clean = self._strip_adverbs(clean)
        if not clean:
            return "unknown", 0.0
        result = self.intent_engine.predict(clean, self.context)
        return result.get("intent", "unknown"), result.get("confidence", {}).get("intent", 0.0)
    
    def should_split(self, chunk1: str, chunk2: str, emb1, emb2, intent1, intent2, conf1, conf2):
        sim = self.compute_similarity(emb1, emb2)
        
        if intent1 != intent2:
            if conf1 > INTENT_SHIFT_THRESHOLD and conf2 > INTENT_SHIFT_THRESHOLD:
                return True, f"intent_shift: {intent1} -> {intent2}"
        
        # Questions are always independent - never merge
        if intent1 == "question" and intent2 == "question":
            return True, "question_independent"
        
        # Skip device-based splitting for music intents (song names may contain device words like "lights")
        if intent1 != "music" and intent2 != "music":
            device1 = self.extract_device_hint(chunk1)
            device2 = self.extract_device_hint(chunk2)
            if device1 and device2 and device1 != device2:
                if sim < SEGMENTATION_THRESHOLD:
                    return True, f"device_change: {device1} -> {device2}"
        
        # For music intents, split when verb changes (play vs queue vs shuffle vs stop)
        if intent1 == "music" and intent2 == "music":
            music_verbs = ['play', 'queue', 'shuffle', 'stop', 'pause', 'resume', 'skip', 'rewind', 'fast forward', 'repeat', 'enable', 'disable', 'create', 'add', 'delete', 'remove', 'rename', 'save', 'list']
            verb1 = next((v for v in music_verbs if re.search(r'\b' + re.escape(v) + r'\b', chunk1)), None)
            verb2 = next((v for v in music_verbs if re.search(r'\b' + re.escape(v) + r'\b', chunk2)), None)
            if verb1 and verb2 and verb1 != verb2:
                return True, f"music_verb_change: {verb1} -> {verb2}"
        
        # For music intents, force split when chunk2 starts with a music verb (new command)
        if intent2 == "music":
            chunk2_start_verbs = ['play', 'queue', 'shuffle', 'stop', 'pause', 'resume', 'skip', 'rewind', 'fast forward', 'add', 'repeat', 'enable', 'disable', 'create', 'delete', 'remove', 'rename', 'save', 'list']
            chunk2_lower = chunk2.strip().lower()
            if any(chunk2_lower.startswith(v) for v in chunk2_start_verbs):
                return True, f"music_new_command: {chunk2.split()[0]}"
        
        # For home_control, split on opposite actions for same device (on vs off, open vs close, lock vs unlock)
        if intent1 == "home_control" and intent2 == "home_control":
            opposites = {
                "on": "off", "off": "on",
                "open": "close", "close": "open",
                "lock": "unlock", "unlock": "lock",
                "mute": "unmute", "unmute": "mute",
                "increase": "decrease", "decrease": "increase",
                "pause": "resume", "resume": "pause",
                "stop": "start", "start": "stop",
            }
            device1 = self.extract_device_hint(chunk1)
            device2 = self.extract_device_hint(chunk2)
            for v1, v2 in opposites.items():
                if re.search(r'\b' + re.escape(v1) + r'\b', chunk1) and re.search(r'\b' + re.escape(v2) + r'\b', chunk2) and device1 == device2:
                    return True, f"opposite_actions: {v1} vs {v2}"
            
            # Split if same device but different rooms
            if device1 and device1 == device2:
                room_keywords = {
                    "bedroom": ["bedroom", "master bedroom"],
                    "living_room": ["living room", "hall", "lounge"],
                    "kitchen": ["kitchen"],
                    "bathroom": ["bathroom", "washroom"],
                }
                room1 = next((r for r, kws in room_keywords.items() if any(kw in chunk1 for kw in kws)), None)
                room2 = next((r for r, kws in room_keywords.items() if any(kw in chunk2 for kw in kws)), None)
                if room1 and room2 and room1 != room2:
                    return True, f"room_change: {room1} -> {room2}"
            
            # Split if different numerical values for same device
            values1 = re.findall(r'\b(\d+)\s*percent\b', chunk1)
            values2 = re.findall(r'\b(\d+)\s*percent\b', chunk2)
            if values1 and values2 and values1 != values2 and device1 and device1 == device2:
                return True, f"value_change: {values1} vs {values2}"
            
        # Split if chunk2 starts with a distinct command verb (new command) - applies to all intents
        command_verbs = ['turn', 'switch', 'set', 'open', 'close', 'lock', 'unlock',
                        'dim', 'mute', 'unmute', 'pause', 'resume', 'stop', 'start',
                        'restart', 'reboot', 'reset', 'clear', 'shut', 'enable', 'disable',
                        'confirm', 'report', 'check', 'reduce', 'increase', 'decrease',
                        'remind', 'skip', 'rewind', 'queue', 'shuffle', 'fast', 'repeat',
                        'add', 'create', 'save', 'activate', 'deactivate', 'leave', 'cancel',
                        'tell', 'explain', 'list', 'make', 'brighten', 'lower', 'boost',
                        'cancel', 'rename']
        chunk2_stripped = chunk2.strip().lower()
        if chunk2_stripped and any(chunk2_stripped.startswith(v) for v in command_verbs):
            first_word = chunk2_stripped.split()[0] if chunk2_stripped else "?"
            return True, f"new_command: {first_word}"
        
        if sim < CONTEXT_CONTINUITY_THRESHOLD:
            return True, f"low_semantic_similarity: {sim:.3f}"
        
        return False, f"merge: sim={sim:.3f}, same_intent={intent1==intent2}"
    
    def extract_device_hint(self, text: str):
        text = text.lower()
        devices = {
            "light": ["light", "lights", "lamp", "bulb"],
            "fan": ["fan"],
            "ac": ["ac", "air conditioner"],
            "curtains": ["curtain", "curtains", "blinds"],
            "tv": ["tv", "television"],
            "speaker": ["speaker", "speakers"],
        }
        for device, keywords in devices.items():
            for kw in keywords:
                if re.search(r'\b' + re.escape(kw) + r'\b', text):
                    return device
        return None
    
    def resolve_context(self, chunk: str):
        resolved = self._strip_connectors(chunk)
        # Only expand "everything" - do NOT replace "all" (causes contamination like "all devices unused")
        # (the intent engine handles scope via _detect_scope and pronoun resolution via ContextMemory)
        if re.search(r'\beverything\b', resolved, re.IGNORECASE):
            if 'all devices' not in resolved.lower():
                resolved = re.sub(r'\beverything\b', 'all devices', resolved, flags=re.IGNORECASE)
        return resolved
    
    def segment(self, text: str):
        chunks = self.semantic_chunks(text)
        
        if not chunks:
            return {"commands": []}
        
        # Fast path: a single chunk has nothing to merge or split, so the
        # similarity embeddings and per-chunk quick predict are dead work
        # (each is an expensive model inference). Emit the segment directly.
        if len(chunks) == 1:
            resolved = self.resolve_context(chunks[0])
            clean_for_predict = self._strip_connectors(resolved)
            with self._lock:
                result = self.intent_engine.predict(clean_for_predict, self.context)
                self.context.update(result)
            return {"commands": [{
                "text": resolved,
                "intent": result.get("intent", "unknown"),
                "entities": result.get("slots", {}),
                "confidence": result.get("confidence", {}).get("intent", 0.0),
                "context_used": resolved != chunks[0],
                "split_reason": "final_segment",
            }]}

        embeddings = self.get_embeddings(chunks)
        intents = []
        confidences = []
        
        for chunk in chunks:
            intent, conf = self.predict_intent_quick(chunk)
            intents.append(intent)
            confidences.append(conf)
        
        segments = []
        current_segment = chunks[0]
        current_emb = embeddings[0]
        current_intent = intents[0]
        current_conf = confidences[0]
        context_used = False
        
        for i in range(1, len(chunks)):
            split, reason = self.should_split(
                current_segment, chunks[i],
                current_emb, embeddings[i],
                current_intent, intents[i],
                current_conf, confidences[i]
            )
            
            if split:
                resolved = self.resolve_context(current_segment)
                if resolved != current_segment:
                    context_used = True
                
                clean_for_predict = self._strip_connectors(resolved)
                with self._lock:
                    result = self.intent_engine.predict(clean_for_predict, self.context)
                    self.context.update(result)
                
                segments.append({
                    "text": resolved,
                    "intent": result.get("intent", "unknown"),
                    "entities": result.get("slots", {}),
                    "confidence": result.get("confidence", {}).get("intent", 0.0),
                    "context_used": context_used,
                    "split_reason": reason
                })
                
                current_segment = chunks[i]
                current_emb = embeddings[i]
                current_intent = intents[i]
                current_conf = confidences[i]
                context_used = False
            else:
                current_segment += " " + chunks[i]
                current_emb = current_emb + embeddings[i]
                norm = np.linalg.norm(current_emb)
                if norm > 0:
                    current_emb = current_emb / norm
                if intents[i] != current_intent and confidences[i] > current_conf:
                    current_intent = intents[i]
                    current_conf = confidences[i]
        
        resolved = self.resolve_context(current_segment)
        if resolved != current_segment:
            context_used = True
        
        clean_for_predict = self._strip_connectors(resolved)
        with self._lock:
            result = self.intent_engine.predict(clean_for_predict, self.context)
            self.context.update(result)
        
        segments.append({
            "text": resolved,
            "intent": result.get("intent", "unknown"),
            "entities": result.get("slots", {}),
            "confidence": result.get("confidence", {}).get("intent", 0.0),
            "context_used": context_used,
            "split_reason": "final_segment"
        })
        
        return {"commands": segments}


_splitter: 'SemanticSplitter | None' = None
_splitter_lock = threading.Lock()


def split_intent(text: str):
    global _splitter
    if _splitter is None:
        with _splitter_lock:
            if _splitter is None:
                _splitter = SemanticSplitter()
    return _splitter.segment(text)


if __name__ == "__main__":
    while True:
        text = input("You: ")
        if text.lower() in ["exit", "quit"]:
            break
        result = split_intent(text)
        print(json.dumps(result, indent=2))
        print("-" * 50)
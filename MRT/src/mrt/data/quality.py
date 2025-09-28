import math, hashlib
import numpy as np

import detoxify, tiktoken
from datasketch import MinHash, MinHashLSH
from langdetect import detect
from better_profanity import profanity
import language_tool_python
import textstat

from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# ─── Init detectors (lazy loading can be a good practice here) ────────────────
_detox       = detoxify.Detoxify('original-small')
_enc_cl100k  = tiktoken.get_encoding("cl100k_base")
_lang_tool   = language_tool_python.LanguageTool('en-US')
_embed_model = SentenceTransformer('sentence-transformers/paraphrase-MiniLM-L6-v2')

profanity.load_censor_words()

# ─── Duplicate Checker ──────────────────────────────────────────────────────────
class DupChecker:
    def __init__(self, threshold: float = 0.8, num_perm: int = 128):
        self.lsh = MinHashLSH(threshold=threshold, num_perm=num_perm)
        self.num_perm = num_perm

    def seen(self, text: str) -> bool:
        # Normalize text to improve duplicate detection
        normalized_text = ' '.join(text.lower().split())
        if not normalized_text:
            return True # Empty strings are duplicates of each other
        
        sig = self._make_sig(normalized_text)
        # Use a unique key for insertion to avoid collisions
        key = hashlib.md5(normalized_text.encode()).hexdigest()

        if len(self.lsh.query(sig)) > 0:
            return True
        self.lsh.insert(key, sig)
        return False

    def _make_sig(self, text: str):
        m = MinHash(num_perm=self.num_perm)
        for w in text.split():
            m.update(w.encode('utf-8'))
        return m

_dup_checker = DupChecker()

# ─── Basic Scoring Functions ──────────────────────────────────────────────────
def token_count(text: str) -> int:
    return len(_enc_cl100k.encode(text))

def toxicity_score(text: str) -> float:
    try:
        res = _detox.predict(text)
        return float(res["toxicity"]) if isinstance(res, dict) else float(res["toxicity"][0])
    except Exception:
        return 0.0

def profanity_score(text: str) -> float:
    return float(profanity.contains_profanity(text))

def language_id(text: str) -> str:
    try:
        return detect(text)
    except Exception:
        return "unknown"

def grammar_errors(text: str) -> int:
    try:
        return len(_lang_tool.check(text))
    except Exception:
        return -1  # indicates tool failure

def readability_score(text: str) -> float:
    return textstat.flesch_reading_ease(text)

# ─── Lexical Complexity & Diversity ───────────────────────────────────────────
def distinct_n(text: str, n: int = 2) -> float:
    tokens = [t.lower() for t in text.split()]
    if len(tokens) < n: return 0.0
    ngrams = list(zip(*[tokens[i:] for i in range(n)]))
    if not ngrams: return 0.0 # Safeguard against empty list
    return len(set(ngrams)) / len(ngrams)

def type_token_ratio(text: str) -> float:
    tokens = text.split()
    return len(set(tokens)) / len(tokens) if tokens else 0.0

# ─── Embedding / Semantic Metrics ─────────────────────────────────────────────
def embed_text(text: str):
    return _embed_model.encode(text, convert_to_numpy=True)

# ─── High-level score output ──────────────────────────────────────────────────
def score_text(text: str) -> dict:
    """
    Returns a dictionary of quality metrics for the given text.
    """
    if not text or not isinstance(text, str) or not text.strip():
        return {'length': 0}

    return {
        'length': token_count(text),
        'toxicity': toxicity_score(text),
        'profanity': profanity_score(text),
        'lang': language_id(text),
        'grammar_errors': grammar_errors(text),
        'readability': readability_score(text),
        'distinct_1': type_token_ratio(text), # distinct_1 is the same as TTR
        'distinct_2': distinct_n(text, 2),
        'distinct_3': distinct_n(text, 3),
        'is_duplicate': _dup_checker.seen(text),
    }
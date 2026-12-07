"""Controlled linguistic perturbations of meme text (severity 1-3), deterministic per (meme, type, severity).

  transliteration    Bangla-script words -> Romanized Bangla (Banglish), fraction 0.33 / 0.66 / 1.0 of words
  romanized_noise    transliterate the same fractions, then apply Banglish spelling noise to Latin-script words
  bangla_spelling    common Bangla orthographic variations (ি/ী, ু/ূ, ন/ণ, শ/স/ষ, জ/য, র/ড়, chandrabindu drop)
  code_mixing        swap words between Bangla and English via a bilingual lexicon of frequent meme words
  emoji              existing emojis removed (OCR text rarely contains any) and emojis inserted (1 / 3 / dense)

The transliterator is a rule-based phonetic scheme with randomly chosen spelling variants per word
(e.g. শ -> sh|s, ী -> i|ee, ফ -> f|ph), mimicking how Romanized Bangla is actually written online.
It is an approximation (inherent-vowel handling is heuristic). Memes with empty text stay empty.
"""
from __future__ import annotations

import hashlib
import re
import unicodedata

import numpy as np

TEXT_PERTURBATIONS = ("transliteration", "romanized_noise", "bangla_spelling", "code_mixing", "emoji")
SEVERITY_FRAC = {1: 0.33, 2: 0.66, 3: 1.0}

HASANT, NUKTA, CHANDRABINDU = "্", "়", "ঁ"
VOWELS = {"অ": ["o", "a"], "আ": ["a"], "ই": ["i"], "ঈ": ["i", "ee"], "উ": ["u"], "ঊ": ["u", "oo"], "ঋ": ["ri"],
          "এ": ["e"], "ঐ": ["oi"], "ও": ["o"], "ঔ": ["ou"]}
KARS = {"া": ["a"], "ি": ["i"], "ী": ["i", "ee"], "ু": ["u"], "ূ": ["u", "oo"], "ৃ": ["ri"], "ে": ["e"],
        "ৈ": ["oi"], "ো": ["o"], "ৌ": ["ou"]}
CONS = {"ক": ["k"], "খ": ["kh"], "গ": ["g"], "ঘ": ["gh"], "ঙ": ["ng"], "চ": ["ch", "c"], "ছ": ["ch", "chh"],
        "জ": ["j"], "ঝ": ["jh"], "ঞ": ["n"], "ট": ["t"], "ঠ": ["th"], "ড": ["d"], "ঢ": ["dh"], "ণ": ["n"],
        "ত": ["t"], "থ": ["th"], "দ": ["d"], "ধ": ["dh"], "ন": ["n"], "প": ["p"], "ফ": ["f", "ph"], "ব": ["b"],
        "ভ": ["bh", "v"], "ম": ["m"], "য": ["j", "z"], "র": ["r"], "ল": ["l"], "শ": ["sh", "s"], "ষ": ["sh", "s"],
        "স": ["s"], "হ": ["h"]}
NUKTA_CONS = {"ড": ["r"], "ঢ": ["rh"], "য": ["y"]}  # ড়, ঢ়, য় (stored decomposed after NFC)
OTHER = {"ৎ": ["t"], "ং": ["ng"], "ঃ": ["h"], CHANDRABINDU: ["n", ""], "।": ["."]}
DIGITS = {chr(0x09E6 + i): str(i) for i in range(10)}
PRECOMPOSED = {"ড়": "ড" + NUKTA, "ঢ়": "ঢ" + NUKTA, "য়": "য" + NUKTA}

BANGLA_ENGLISH = {
    "আমি": "I", "তুমি": "you", "তুই": "you", "আপনি": "you", "আমার": "my", "তোমার": "your", "তোর": "your",
    "আমরা": "we", "ভাই": "bro", "বন্ধু": "friend", "বন্ধুরা": "friends", "না": "no", "হ্যাঁ": "yes", "কি": "what",
    "কী": "what", "কেন": "why", "কোথায়": "where", "কখন": "when", "এখন": "now", "আজ": "today", "কাল": "tomorrow",
    "টাকা": "money", "মা": "mom", "আম্মু": "mom", "বাবা": "dad", "আব্বু": "dad", "স্যার": "sir", "মেয়ে": "girl",
    "ছেলে": "boy", "পরীক্ষা": "exam", "ক্লাস": "class", "বাসা": "home", "বাড়ি": "home", "খাবার": "food",
    "ভালো": "good", "খারাপ": "bad", "সুন্দর": "beautiful", "অনেক": "very", "প্রেম": "love", "ভালোবাসা": "love",
    "জীবন": "life", "সময়": "time", "দিন": "day", "রাত": "night", "কাজ": "work", "স্কুল": "school",
    "শিক্ষক": "teacher", "ফোন": "phone", "খেলা": "game", "চলো": "let's go", "ঠিক": "right", "সত্যি": "really",
    "মজা": "fun", "বিয়ে": "marriage", "বউ": "wife", "পানি": "water", "রাস্তা": "road", "পুলিশ": "police",
    "ডাক্তার": "doctor", "দেখো": "look", "সবাই": "everyone", "কেউ": "someone", "শুধু": "only", "আবার": "again",
}
ENGLISH_BANGLA = {}
for _bn, _en in BANGLA_ENGLISH.items():
    ENGLISH_BANGLA.setdefault(_en.lower(), _bn)

BANGLA_SPELLING = [("ি", "ী"), ("ী", "ি"), ("ু", "ূ"), ("ূ", "ু"), ("ন", "ণ"), ("ণ", "ন"), ("শ", "স"), ("স", "শ"),
                   ("ষ", "শ"), ("জ", "য"), ("য", "জ"), ("ড" + NUKTA, "র"), ("র", "ড" + NUKTA), (CHANDRABINDU, "")]
ROMAN_SUBS = [("ph", "f"), ("f", "ph"), ("oo", "u"), ("u", "oo"), ("ee", "i"), ("i", "ee"), ("sh", "s"), ("s", "sh"),
              ("o", "a"), ("a", "o"), ("w", "o"), ("ch", "c"), ("v", "bh"), ("z", "j"), ("j", "z")]
EMOJI_POOL = ["😂", "🤣", "😅", "🙂", "😐", "😢", "😡", "🙄", "❤️", "🔥", "👍", "😭"]
EMOJI_RE = re.compile("[\U0001F300-\U0001FAFF\U00002600-\U000027BF\U0001F1E6-\U0001F1FF‍️]+")
PUNCT = ".,!?;:\"'()[]{}…-—|।"


def rng_for(*parts) -> np.random.Generator:
    h = hashlib.sha1("|".join(map(str, parts)).encode("utf-8")).digest()
    return np.random.default_rng(int.from_bytes(h[:8], "little"))


def has_bangla(s: str) -> bool:
    return any("ঀ" <= c <= "৿" for c in s)


def _decompose(s: str) -> str:
    """NFC, with ড় ঢ় য় always as consonant + nukta (they are Unicode composition exclusions)."""
    return "".join(PRECOMPOSED.get(c, c) for c in unicodedata.normalize("NFC", s))


def transliterate_word(word: str, rng: np.random.Generator) -> str:
    """Rule-based Bangla -> Latin for one word; non-Bangla characters pass through."""
    w = _decompose(word)
    out, i, n = [], 0, len(w)
    pick = lambda opts: opts[int(rng.integers(len(opts)))]  # noqa: E731
    first_letter = True
    while i < n:
        c = w[i]
        nxt = w[i + 1] if i + 1 < n else ""
        if c in CONS:
            if nxt == NUKTA and c in NUKTA_CONS:
                out.append(pick(NUKTA_CONS[c]))
                i += 2
                nxt = w[i] if i < n else ""
            else:
                out.append(pick(CONS[c]))
                i += 1
            # ya-phala (্য) is a glide: স্যার -> sar / syar, not "sjar"
            if nxt == HASANT and i + 1 < n and w[i + 1] == "য" and (i + 2 >= n or w[i + 2] != NUKTA):
                out.append(pick(["", "y"]))
                i += 2
                first_letter = False
                continue
            # inherent vowel: only for a word-initial consonant directly followed by another consonant
            if first_letter and nxt in CONS:
                out.append(pick(VOWELS["অ"]))
            if nxt == HASANT:
                i += 1
            first_letter = False
            continue
        if c in KARS:
            out.append(pick(KARS[c]))
        elif c in VOWELS:
            out.append(pick(VOWELS[c]))
        elif c in OTHER:
            out.append(pick(OTHER[c]))
        elif c in DIGITS:
            out.append(DIGITS[c])
        elif c in (HASANT, NUKTA):
            pass
        else:
            out.append(c)
        first_letter = False
        i += 1
    return "".join(out)


def _split_punct(tok: str) -> tuple[str, str, str]:
    a = len(tok) - len(tok.lstrip(PUNCT))
    b = len(tok.rstrip(PUNCT))
    return tok[:a], tok[a:b], tok[b:]


def _choose(n: int, frac: float, rng) -> set[int]:
    if n == 0:
        return set()
    k = max(1, int(round(frac * n)))
    return set(rng.choice(n, size=min(k, n), replace=False).tolist())


def transliterate(text: str, frac: float, rng) -> str:
    toks = text.split()
    idx = [i for i, t in enumerate(toks) if has_bangla(t)]
    for j in _choose(len(idx), frac, rng):
        toks[idx[j]] = transliterate_word(toks[idx[j]], rng)
    return " ".join(toks)


def roman_noise_word(w: str, rng) -> str:
    pre, core, post = _split_punct(w)
    if len(core) < 3 or not core.isascii() or not any(ch.isalpha() for ch in core):
        return w
    op = int(rng.integers(4))
    if op == 0:  # drop internal vowels (txt-speak)
        core = core[0] + "".join(ch for ch in core[1:-1] if ch.lower() not in "aeiou") + core[-1]
    elif op == 1:  # common Banglish substitution
        subs = [(a, b) for a, b in ROMAN_SUBS if a in core.lower()]
        if subs:
            a, b = subs[int(rng.integers(len(subs)))]
            k = core.lower().find(a)
            core = core[:k] + b + core[k + len(a):]
    elif op == 2:  # letter doubling
        k = int(rng.integers(len(core)))
        core = core[:k + 1] + core[k] + core[k + 1:]
    else:  # adjacent swap
        k = int(rng.integers(len(core) - 1))
        core = core[:k] + core[k + 1] + core[k] + core[k + 2:]
    return pre + core + post


def romanized_noise(text: str, frac: float, rng) -> str:
    toks = transliterate(text, frac, rng).split()
    idx = [i for i, t in enumerate(toks) if not has_bangla(t)]
    for j in _choose(len(idx), frac, rng):
        toks[idx[j]] = roman_noise_word(toks[idx[j]], rng)
    return " ".join(toks)


def bangla_spelling(text: str, frac: float, rng) -> str:
    toks = [_decompose(t) for t in text.split()]
    idx = [i for i, t in enumerate(toks) if any(a in t for a, _ in BANGLA_SPELLING)]
    for j in _choose(len(idx), frac, rng):
        t = toks[idx[j]]
        opts = [(a, b) for a, b in BANGLA_SPELLING if a in t]
        a, b = opts[int(rng.integers(len(opts)))]
        positions = [m.start() for m in re.finditer(re.escape(a), t)]
        k = positions[int(rng.integers(len(positions)))]
        toks[idx[j]] = t[:k] + b + t[k + len(a):]
    return unicodedata.normalize("NFC", " ".join(toks))


def code_mixing(text: str, frac: float, rng) -> str:
    toks = text.split()
    cand = []
    for i, t in enumerate(toks):
        _, core, _ = _split_punct(t)
        if core in BANGLA_ENGLISH or core.lower() in ENGLISH_BANGLA:
            cand.append(i)
    for j in _choose(len(cand), frac, rng):
        pre, core, post = _split_punct(toks[cand[j]])
        new = BANGLA_ENGLISH.get(core) or ENGLISH_BANGLA[core.lower()]
        toks[cand[j]] = pre + new + post
    return " ".join(toks)


def emoji_perturb(text: str, severity: int, rng) -> str:
    toks = EMOJI_RE.sub("", text).split()
    if not toks:
        return ""
    pick = lambda: EMOJI_POOL[int(rng.integers(len(EMOJI_POOL)))]  # noqa: E731
    if severity >= 2:
        k = int(rng.integers(len(toks) + 1))
        toks.insert(k, pick())
    if severity == 3:
        toks = [t for i, t in enumerate(toks) for t in ([t, pick()] if i % 3 == 2 else [t])]
    return " ".join(toks + [pick() for _ in range({1: 1, 2: 2, 3: 2}[severity])])


def perturb_text(text: str, ptype: str, severity: int, key) -> str:
    """Apply one perturbation type at severity 1-3. `key` (e.g. image_id) makes it deterministic."""
    if not text:
        return text
    rng = rng_for(key, ptype, severity)
    frac = SEVERITY_FRAC[severity]
    if ptype == "transliteration":
        return transliterate(text, frac, rng)
    if ptype == "romanized_noise":
        return romanized_noise(text, frac, rng)
    if ptype == "bangla_spelling":
        return bangla_spelling(text, frac, rng)
    if ptype == "code_mixing":
        return code_mixing(text, frac, rng)
    if ptype == "emoji":
        return emoji_perturb(text, severity, rng)
    raise ValueError(ptype)

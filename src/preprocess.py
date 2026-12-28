import re

# Contractions and common social media slang (preserving negation & meaning)
CONTRACTIONS_AND_SLANG = {
    "ain't": "is not",
    "aint": "is not",
    "aren't": "are not",
    "arent": "are not",
    "can't": "cannot",
    "cant": "cannot",
    "couldn't": "could not",
    "couldnt": "could not",
    "didn't": "did not",
    "didnt": "did not",
    "doesn't": "does not",
    "doesnt": "does not",
    "don't": "do not",
    "dont": "do not",
    "hadn't": "had not",
    "hasn't": "has not",
    "haven't": "have not",
    "he's": "he is",
    "hes": "he is",
    "i'd": "i would",
    "i'll": "i will",
    "i'm": "i am",
    "im": "i am",
    "i've": "i have",
    "isn't": "is not",
    "isnt": "is not",
    "it's": "it is",
    "let's": "let us",
    "mightn't": "might not",
    "mustn't": "must not",
    "shan't": "shall not",
    "she's": "she is",
    "shes": "she is",
    "shouldn't": "should not",
    "shouldnt": "should not",
    "that's": "that is",
    "there's": "there is",
    "they're": "they are",
    "theyre": "they are",
    "wasn't": "was not",
    "wasnt": "was not",
    "we're": "we are",
    "weren't": "were not",
    "werent": "were not",
    "what's": "what is",
    "won't": "will not",
    "wont": "will not",
    "wouldn't": "would not",
    "wouldnt": "would not",
    "you'd": "you would",
    "you'll": "you will",
    "you're": "you are",
    "youre": "you are",
    "you've": "you have",
    "u": "you",
    "ur": "your",
    "r": "are",
    "pls": "please",
    "plz": "please",
    "thx": "thanks",
    "ty": "thank you",
    "idk": "i do not know",
    "imo": "in my opinion",
    "imho": "in my humble opinion",
    "tbh": "to be honest",
    "smh": "shaking my head",
    "ngl": "not going to lie",
    "irl": "in real life",
    "btw": "by the way",
    "omg": "oh my god",
    "wtf": "what the hell",
    "af": "as hell",
    "bc": "because",
    "bcz": "because",
    "cuz": "because",
    "dm": "direct message",
    "rn": "right now",
    "msg": "message",
    "ppl": "people",
    "bro": "brother",
    "sis": "sister",
    "gonna": "going to",
    "wanna": "want to",
    "gotta": "got to",
    "kinda": "kind of",
    "sorta": "sort of",
    "stfu": "shut up",
    "gtfo": "get out",
    "pos": "piece of garbage",
    "idiotz": "idiot",
    "stupd": "stupid",
    "dum": "dumb",
}

EMOJI_MAP = {
    "😡": " emoji_angry ",
    "🤬": " emoji_angry ",
    "😠": " emoji_angry ",
    "💩": " emoji_insult ",
    "🤡": " emoji_clown ",
    "🤮": " emoji_disgust ",
    "🤢": " emoji_disgust ",
    "👎": " emoji_thumbsdown ",
    "💔": " emoji_heartbreak ",
    "😢": " emoji_sad ",
    "😭": " emoji_sad ",
    "😂": " emoji_laugh ",
    "🤣": " emoji_laugh ",
    "😊": " emoji_smile ",
    "😁": " emoji_smile ",
    "❤️": " emoji_heart ",
    "❤": " emoji_heart ",
    "👍": " emoji_thumbsup ",
    "🙏": " emoji_thanks ",
    "🔥": " emoji_fire ",
}

_URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
_HTML_RE = re.compile(r"<[^>]+>")
_MENTION_RE = re.compile(r"@\w+")
_HASHTAG_RE = re.compile(r"#(\w+)")
_REPEAT_CHAR_RE = re.compile(r"(.)\1{2,}")
_NON_WORD_RE = re.compile(r"[^a-z0-9_\s]")
_WHITESPACE_RE = re.compile(r"\s+")


def full_preprocess(text: str) -> str:
    """
    Context-preserving NLP preprocessing for cyberbullying detection.
    Preserves negation, pronouns, phrases, slang, repeated chars, and key emojis.
    Identical function used in both training and inference.
    """
    if not isinstance(text, str):
        return ""

    cleaned = text.strip()
    if not cleaned:
        return ""

    for emo, token in EMOJI_MAP.items():
        if emo in cleaned:
            cleaned = cleaned.replace(emo, token)

    cleaned = cleaned.lower()
    cleaned = _URL_RE.sub(" ", cleaned)
    cleaned = _HTML_RE.sub(" ", cleaned)
    cleaned = _MENTION_RE.sub(" ", cleaned)
    cleaned = _HASHTAG_RE.sub(r" \1 ", cleaned)

    raw_tokens = cleaned.split()
    expanded_tokens = []
    for tok in raw_tokens:
        stripped = tok.strip(".,!?;:\"'()[]{}")
        if stripped in CONTRACTIONS_AND_SLANG:
            expanded_tokens.extend(CONTRACTIONS_AND_SLANG[stripped].split())
        else:
            expanded_tokens.append(tok)

    cleaned = " ".join(expanded_tokens)
    cleaned = _REPEAT_CHAR_RE.sub(r"\1\1", cleaned)
    cleaned = _NON_WORD_RE.sub(" ", cleaned)
    cleaned = _WHITESPACE_RE.sub(" ", cleaned).strip()

    if not cleaned:
        return ""

    final_tokens = []
    for tok in cleaned.split():
        mapped = CONTRACTIONS_AND_SLANG.get(tok, tok)
        final_tokens.extend(mapped.split())

    return " ".join(final_tokens)

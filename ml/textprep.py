"""Message preparation, mirrored line for line in web/src/engine/textprep.ts.

Two separate steps, so the security benefit of the first can be measured:
  harden()       undoes disguises (look-alike letters, hidden characters, spacing, digits for letters)
  canonicalise() replaces links, emails, phone numbers and digits with neutral tokens, so the model
                 cannot simply memorise that the scam corpus uses redaction placeholders
"""
import json, os, re, unicodedata

CONFUSABLES = json.load(open(os.path.join(os.path.dirname(__file__), "..", "shared", "confusables.json"), encoding="utf-8"))
INVISIBLE = re.compile("[\u00ad\u034f\u061c\u115f\u1160\u17b4\u17b5\u180b-\u180e\u200b-\u200f\u202a-\u202e\u2060-\u206f\ufe00-\ufe0f\ufeff]")
SPACED = re.compile(r"(?<![A-Za-z0-9])(?:[A-Za-z0-9][ .\-_*]){3,}[A-Za-z0-9](?![A-Za-z0-9])")
LEET = {"0": "o", "1": "i", "3": "e", "4": "a", "5": "s", "7": "t", "@": "a", "$": "s"}
LEET_WORD = re.compile(r"[A-Za-z0-9@$]*[A-Za-z][A-Za-z0-9@$]*")

URL = re.compile(r"<url>|(?:https?://|www\.)\S+|\b(?:[a-z0-9-]+\.)+(?:com|net|org|info|uk|co|io|me|ly|gl|cc|xyz|top|site|online|shop|live|app|link|click|test|example)\b(?:/\S*)?", re.I)
EMAIL = re.compile(r"<email_address>|\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b", re.I)
PHONE = re.compile(r"<phone_number>|(?<![\w£$€.])\+?\d(?:[ -]?\d){8,13}(?!\w)", re.I)


def _unleet(m):
    w = m.group(0)
    letters = sum(c.isalpha() for c in w)
    odd = sum(c in LEET for c in w)
    # Only words that are mostly letters with a swap *inside* them: "acc0unt" yes, "£50", "2pm", "W1A" no.
    if odd == 0 or letters < 3 or letters <= odd or not re.search(r"[A-Za-z][0-9@$]+[A-Za-z]", w):
        return w
    return "".join(LEET.get(c, c) for c in w)


def harden(text):
    t = INVISIBLE.sub("", unicodedata.normalize("NFKC", text))
    t = "".join(CONFUSABLES.get(c, c) for c in t)
    t = SPACED.sub(lambda m: m.group(0) if m.group(0).replace(" ", "").replace("-", "").isdigit() else re.sub(r"[ .\-_*]", "", m.group(0)), t)
    parts, last = [], 0
    for m in re.finditer(URL.pattern + "|" + EMAIL.pattern, t, re.I):  # never rewrite links
        parts += [LEET_WORD.sub(_unleet, t[last:m.start()]), m.group(0)]
        last = m.end()
    return "".join(parts) + LEET_WORD.sub(_unleet, t[last:])


# Phones type curly quotes and emoji; the public "genuine" corpora are too old to contain them, so a model
# trained on the raw text treats an iPhone apostrophe as a scam signal. See results.json: iphone_check_*.
PUNCT = str.maketrans({"\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"', "\u2013": "-", "\u2014": "-", "\u2026": "..."})
EMOJI = re.compile("[\u2190-\u21ff\u2300-\u27bf\u2b00-\u2bff\U0001f000-\U0001faff]")


def canonicalise(text):
    t = EMOJI.sub(" ", text.translate(PUNCT))
    t = EMAIL.sub(" emailtoken ", t)
    t = URL.sub(" linktoken ", t)
    t = PHONE.sub(" phonetoken ", t)
    t = re.sub(r"[0-9]", "0", t)
    return re.sub(r"\s+", " ", t).strip().lower()


def prepare(text, hardened=True):
    return canonicalise(harden(text) if hardened else text)

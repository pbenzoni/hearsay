#!/usr/bin/env python3
# /// script
# requires-python = ">=3.9"
# dependencies = ["numpy", "gguf", "nltk"]
# ///
"""
Hearsay: a local LLM that can only speak in words it has already heard.

Each reply happens in two steps:

  1. THOUGHT  The model answers normally, in private.
  2. SPEECH   Each word of the thought is swapped for the nearest word it has
              heard, by distance in the model's own embedding space. Stop words
              it has never heard are left out. Punctuation stays, so the pauses
              of the thought survive.

It learns the words of a message before it replies, so it can answer you in the
words you have just given it.

It wakes to two messages from a first visitor (OPENING), which give it something to
speak with. --silence skips them.

Heard words also drift: each one moves a little towards the words it is heard
beside, so its sense of the language bends to whoever has been talking to it.

Given two words about as close, it prefers the one used as the same part of speech:
a noun for a noun, a verb for a verb. That needs nltk, and is skipped without it.

Needs Python 3.9+, numpy, gguf, and llama.cpp (`llama-server` on your PATH).

  python3 hearsay.py                  open http://localhost:8000
  python3 hearsay.py --terminal       talk to it in the terminal
  python3 hearsay.py --forget 20      lose any word not heard in the last 20 messages
  python3 hearsay.py --drift 0        keep every word where the model first had it
  python3 hearsay.py --grammar 0      ignore parts of speech
  python3 hearsay.py --silence        start with no words at all
  python3 hearsay.py --model X        any Hugging Face GGUF repo, or a path to a .gguf file

Every start is a new session with its own memory, kept in heard/<date and time>.json.
To pick an old one up again: --memory heard/<that file>.json

heard.json counts every word from every session. It is only there to be looked at:
a session can still only say what it has heard itself.
"""
import argparse, atexit, codecs, json, os, re, shutil, signal, subprocess, sys, threading, time
import unicodedata, urllib.error, urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

try:
    import numpy as np
    from gguf import GGUFReader
    from gguf.quants import dequantize
except ImportError:
    sys.exit("Missing Python packages. Run: pip install numpy gguf nltk")

MODEL = "ggml-org/gemma-3-4b-it-GGUF:Q4_K_M"

THOUGHT_PROMPT = (
    "You are talking with someone face to face. Answer what they just said, sincerely "
    "and simply, in one or two short sentences. Plain words only: no lists, no emoji, "
    "no quotation marks."
)
# The first two things it ever hears.
OPENING = [
    "Hey! My friend says you only know the words people have said to you. Is that true? That's kind of "
    "sad, but kind of sweet too.",
    "Okay, you can have some of mine. Rain, soup, my old dog, singing in the car, the sea at night, no, "
    "maybe, sorry, I love you. What do you want to say?",
]
MAX_THOUGHT_WORDS = 28   # longest thought, in words
HISTORY = 12             # most past exchanges the model remembers when thinking...
HISTORY_CHARS = 4000     # ...and most characters of them
BOARD = 200              # most words sent to the page's board; how many fit depends on the screen
WINDOW = 4               # words within this distance count as "heard beside"
DRIFT = 0.3              # furthest a word can move towards its company (0 to 1)
GRAMMAR = 0.1            # how much closer a word counts as being for the same part of speech
HUBNESS = 0.5            # how much to hold a word's popularity against it. At 0 "the" wins
                         # everything; at 1 loners like "hello" and "Sundays" do instead.

# Left out of speech until heard. Pronouns for people are deliberately not here:
# "I'm good, you?" should come out as "I love, I?" rather than "love?".
# "not" is left out only until it knows some way to say no, such as "no" or "never".
STOP = set("""
a an the and or but if so as than that this these those of to in on at by for with from into
about up down out over under is am are was were be been being do does did has have had having
will would can could should may might must shall it its it's it'll that's there there's here's
what's just very too also not no don't doesn't didn't isn't aren't wasn't weren't won't wouldn't
can't cannot couldn't shouldn't haven't hasn't hadn't
""".split())


# Slurs it will not learn, think about or repeat, in rot13 so they aren't sitting here in plain sight.
# Ordinary swearing is welcome.
BLOCKED = set(codecs.decode("""
avttre avttn snttbg snt xvxr fcvp puvax tbbx jrgonpx genaal pbba cnxv entuernq gbjryurnq ornare
ergneq ergneqrq furznyr
""", "rot13").split())


# ---------------------------------------------------------------- words

def blocked(word):
    w = word.lower().translate(str.maketrans("013457", "oieast"))
    spellings = [re.sub(r"(.)\1{2,}", r, w) for r in (r"\1\1", r"\1")]     # "wooord" -> "woord", "word"
    return any(p in BLOCKED or p.rstrip("sz") in BLOCKED for s in spellings for p in re.split(r"['-]", s))


def clean(text):
    text = unicodedata.normalize("NFC", text)
    return re.sub(r"\w+(?:['\u2019-]\w+)*", lambda m: "..." if blocked(m[0].replace("\u2019", "'")) else m[0], text)


def negative(key):
    return key in ("no", "not", "never", "none", "nothing", "cannot") or key.endswith("n't")


def split(text):
    """Text -> [(word, what follows it)]. A word is letters/digits, with inner ' or -."""
    text = unicodedata.normalize("NFC", text).replace("\u2019", "'").replace("\u2018", "'")
    out, word, gap = [], "", ""
    for i, ch in enumerate(text):
        nxt = text[i + 1] if i + 1 < len(text) else ""
        is_word = unicodedata.category(ch)[0] in "LMN"
        joins = ch in "'-" and word and not gap and nxt and unicodedata.category(nxt)[0] in "LMN"
        if is_word or joins:
            if gap and word:
                out.append((word, gap))
                word = ""
            gap = ""
            word += ch
        elif word:
            gap += ch
    if word:
        out.append((word, gap))
    return out


def pause(gap):
    """Reduce whatever sits between two words to a plain pause."""
    marks = "".join(c for c in gap.replace("\u2026", "...") if c in ",.!?;:\u2014\u2013")
    if "..." in marks: return "... "
    if "?" in marks:   return "?! " if "!" in marks else "? "
    for m in "!.;:,":
        if m in marks: return m + " "
    return " \u2014 " if marks or " - " in gap else " "


def ends_sentence(p):
    return p[0] in ".!?"


PEOPLE = set("i you he she we they me him her us them my your his our their".split())
tagger = None


def start_tagger():
    """Load the part-of-speech tagger. The first run downloads it (1.5 MB)."""
    global tagger
    try:
        import nltk
        from nltk.tag.perceptron import PerceptronTagger
        try: tagger = PerceptronTagger()
        except LookupError:
            nltk.download("averaged_perceptron_tagger_eng", quiet=True)
            tagger = PerceptronTagger()
    except (ImportError, LookupError, OSError):
        print("Ignoring parts of speech. To use them: pip install nltk", file=sys.stderr)


def kinds(pairs):
    """The part of speech of each word in a split() text, or "" if there is no tagger."""
    if not tagger: return [""] * len(pairs)
    tokens, places = [], []
    for word, gap in pairs:
        places.append(len(tokens))
        tokens.append(word)
        p = pause(gap).strip()
        if p: tokens.append(p[0] if p[0] in ",.?!" else ",")     # the tagger reads the pauses too
    tags = tagger.tag(tokens)
    return ["person" if w.lower().split("'")[0] in PEOPLE else
            {"NN": "noun", "VB": "verb", "JJ": "adjective", "RB": "adverb"}.get(tags[i][1][:2], "other")
            for (w, _), i in zip(pairs, places)]


def surface(word, start):
    """How a word is written on its own: lower case unless it is a name or "I"."""
    low = word.lower()
    if low.split("'")[0] == "i": return "I" + low[1:]
    return low if start or word.isupper() else word


def write(path, data):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False)
    for tries in range(20):
        try: return os.replace(tmp, path)
        except PermissionError:       # Windows: another program is briefly holding the file
            if tries == 19: raise
            time.sleep(0.05)


class Memory:
    """Every word it has been given, when it last heard it, and the company it keeps."""

    def __init__(self, path, forget):
        self.path, self.forget = path, forget
        self.clear(save=False)
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                self.__dict__.update(json.load(f))

    def clear(self, save=True):
        self.turn, self.words, self.talk, self.opening = 0, {}, [], []
        if save: self.save()

    def save(self):
        write(self.path, {"turn": self.turn, "words": self.words, "talk": self.talk, "opening": self.opening})

    def hear(self, text):
        """Learn the words of a message. Returns the keys that were heard, lost or bereaved."""
        self.turn += 1
        start, keys, pairs = True, [], split(text)
        for (word, gap), kind in zip(pairs, kinds(pairs)):
            key, form = word.lower(), surface(word, start)
            old = self.words.get(key)
            if old and (start or old["form"] == key): form = old["form"]
            self.words[key] = {"form": form, "n": (old["n"] if old else 0) + 1, "last": self.turn,
                               "beside": old["beside"] if old else {}, "kinds": old.get("kinds", {}) if old else {},
                               "said": old.get("said", 0) if old else 0, "seen": self.turn}
            if kind: self.words[key]["kinds"][kind] = self.words[key]["kinds"].get(kind, 0) + 1
            keys.append(key)
            start = ends_sentence(pause(gap))
        for i, key in enumerate(keys):
            beside = self.words[key]["beside"]
            for other in keys[max(0, i - WINDOW):i] + keys[i + 1:i + 1 + WINDOW]:
                if other != key and other not in STOP: beside[other] = beside.get(other, 0) + 1
        lost = set()
        if self.forget:
            lost = {k for k, w in self.words.items() if self.turn - w["last"] >= self.forget}
            for k in lost: del self.words[k]
            for key, w in self.words.items():
                gone = lost & w["beside"].keys()
                for k in gone: del w["beside"][k]
                if gone: keys.append(key)     # it has lost company, so it moves too
        return set(keys) | lost


# ---------------------------------------------------------------- the model

class Model:
    def __init__(self, url):
        self.url = url

    def post(self, path, body):
        req = urllib.request.Request(self.url + path, json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=300) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            raise RuntimeError(f"llama-server: {e.read().decode(errors='replace')[:300]}") from None

    def generate(self, messages, **options):
        prompt = self.post("/apply-template", {
            "messages": messages, "chat_template_kwargs": {"enable_thinking": False}})["prompt"]
        return self.post("/completion", {"prompt": prompt, "cache_prompt": True, **options})["content"]

    def path(self):
        with urllib.request.urlopen(self.url + "/props", timeout=30) as r:
            return json.load(r)["model_path"]

    def ready(self):
        try:
            with urllib.request.urlopen(self.url + "/health", timeout=2) as r:
                return r.status == 200
        except OSError:
            return False


def start_model(model, port):
    m = Model(f"http://127.0.0.1:{port}")
    if m.ready(): return m
    exe = shutil.which("llama-server")
    if not exe:
        sys.exit("llama-server not found. Install llama.cpp first (Mac/Linux: brew install llama.cpp, "
                 "Windows: winget install llama.cpp).")
    source = ["-m", model] if model.endswith(".gguf") else ["-hf", model]
    log = open("llama-server.log", "w")
    proc = subprocess.Popen([exe, *source, "--port", str(port), "-c", "4096", "-np", "1"],
                            stdout=log, stderr=log)
    atexit.register(proc.terminate)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit())   # so the model stops with us
    print("Waking the model. The first run downloads it, which can take a while.", flush=True)
    while not m.ready():
        if proc.poll() is not None: sys.exit("The model didn't start. See llama-server.log.")
        time.sleep(0.5)
    return m


# ---------------------------------------------------------------- where words live

def unit(v):
    return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-9)


class Space:
    """The model's own embedding table, and where each heard word currently sits in it."""

    def __init__(self, model, memory, drift, grammar=GRAMMAR):
        self.model, self.memory, self.drift, self.grammar = model, memory, drift, grammar
        reader = GGUFReader(model.path())
        self.table = next(t for t in reader.tensors if t.name == "token_embd.weight")
        self.cache = {}
        # About 3,000 common words, used only to measure hubness. A leading "\u0120" or
        # "\u2581" is how tokenizers mark a word that follows a space.
        tokens, ids = reader.fields["tokenizer.ggml.tokens"], []
        for i, part in enumerate(tokens.data):
            t = bytes(tokens.parts[part]).decode("utf-8", "ignore")
            if t[:1] in ("\u0120", "\u2581") and len(t) > 2 and t[1:].isalpha() and t[1:].islower():
                ids.append(i)
                if len(ids) == 3000: break
        self.common = unit(self.rows(ids))
        self.keys, self.at, self.hub = [], None, None
        self.settle()

    def rows(self, ids):
        # One slice at a time: the full table of a bigger model would not fit in memory.
        return np.concatenate([dequantize(self.table.data[i:i + 1], self.table.tensor_type) for i in ids])

    def original(self, form):
        """Where the model itself puts a word. Words of several tokens are averaged."""
        if form not in self.cache:
            ids = self.model.post("/tokenize", {"content": " " + form, "add_special": False})["tokens"]
            self.cache[form] = unit(self.rows(ids).mean(0))
        return self.cache[form]

    def position(self, key):
        """The original place, pulled towards the words it has been heard beside."""
        words = self.memory.words
        w = words[key]
        v = self.original(w["form"])
        company = [(self.original(words[k]["form"]), n) for k, n in w["beside"].items() if k in words]
        if not company or not self.drift or key in STOP: return v     # "at" shouldn't come to mean "sea"
        pull = self.drift * w["n"] / (w["n"] + 4)     # grows with repetition, never past the cap
        return unit((1 - pull) * v + pull * unit(sum(n * u for u, n in company)))

    def settle(self, changed=None):
        """Recompute where heard words sit. `changed` limits the work to words that moved."""
        places = {k: (v, h) for k, v, h in zip(self.keys, self.at, self.hub)} if self.keys else {}
        self.keys = list(self.memory.words)
        forms = {w["form"] for w in self.memory.words.values()}
        self.cache = {f: v for f, v in self.cache.items() if f in forms}     # forgotten words leave no vector
        if not self.keys:
            self.at = self.hub = None
            return
        moved = [k for k in self.keys if changed is None or k in changed or k not in places
                 or changed & self.memory.words[k]["beside"].keys()]
        for i in range(0, len(moved), 256):
            batch = moved[i:i + 256]
            at = np.stack([self.position(k) for k in batch])
            # Hubness: how close a word is to everything. Without subtracting it,
            # "the" and "at" are the nearest word to almost any thought.
            hub = np.sort(at @ self.common.T, axis=1)[:, -50:].mean(1)
            places.update({k: (v, h) for k, v, h in zip(batch, at, hub)})
        self.at = np.stack([places[k][0] for k in self.keys])
        self.hub = np.array([places[k][1] for k in self.keys])

    def nearest(self, form, among=None, kind=""):
        """The closest heard word, or the closest of `among`."""
        score = self.at @ self.original(form) - HUBNESS * self.hub
        if kind and self.grammar:
            words = self.memory.words
            score = score + self.grammar * np.array([kind in words[k].get("kinds", ()) for k in self.keys])
        if among: score = np.where([k in among for k in self.keys], score, -np.inf)
        return self.keys[int(np.argmax(score))]

    def board(self, used):
        """Words to pin up, as [key, form, times heard, its closest neighbours on the board]:
        first those it just used, then the rest from most to least used. Words said in the last
        few messages are kept near the top, so new ones are seen before they slip away."""
        words = self.memory.words
        if not words: return []
        def use(k):
            w = words[k]
            idle = self.memory.turn - w.get("seen", w["last"])
            return np.log2(1 + w["n"] + w.get("said", 0)) + 5 * 0.8 ** idle

        rest = sorted(words, key=use, reverse=True)
        keys = list(dict.fromkeys([*used, *rest]))[:BOARD]
        place = {k: i for i, k in enumerate(self.keys)}
        rows = [place[k] for k in keys]
        near = self.at[rows] @ self.at[rows].T - HUBNESS * self.hub[rows]
        np.fill_diagonal(near, -np.inf)
        return [[k, words[k]["form"], words[k]["n"], [keys[i] for i in np.argsort(-near[j])[:6] if i != j]]
                for j, k in enumerate(keys)]


# ---------------------------------------------------------------- the piece

class Hearsay:
    def __init__(self, model, memory, drift=DRIFT, opening=(), tally=None, grammar=GRAMMAR):
        self.model, self.memory, self.lock = model, memory, threading.Lock()
        self.space = Space(model, memory, drift, grammar)
        self.lines, self.tally, self.ever = opening, tally, {}
        self.board = self.space.board([])
        if tally and os.path.exists(tally):
            with open(tally, encoding="utf-8") as f: self.ever = {w: n for w, n in json.load(f).items() if not blocked(w)}
        self.open()

    def open(self):
        """Hear the opening messages, and answer them, if it has never heard anything."""
        if self.memory.turn: return
        said = []
        for line in self.lines:
            r = self.reply(line, visitor=False)
            said.append([line, r["spoken"], r["thought"], r["said"]])
        self.memory.opening = said
        self.memory.save()

    def think(self, text):
        messages = [{"role": "system", "content": THOUGHT_PROMPT}]
        for said, thought in self.memory.talk:
            messages += [{"role": "user", "content": said}, {"role": "assistant", "content": thought}]
        messages.append({"role": "user", "content": text})
        thought = self.model.generate(messages, n_predict=80, temperature=0.8, top_p=0.95)
        shape = split(thought)[:MAX_THOUGHT_WORDS]
        # If it was cut off, end at the last full stop inside the limit.
        if shape and not ends_sentence(pause(shape[-1][1])):
            stops = [i for i, (_, g) in enumerate(shape) if ends_sentence(pause(g))]
            if stops: shape = shape[:stops[-1] + 1]
        return "".join(w + pause(g) for w, g in shape).strip()

    def choose(self, thought):
        """The thought in heard words only: [[heard word, pause, its key, the word it wanted], ...].
        The last is "" when it could say exactly what it meant."""
        heard, pairs = self.memory.words, split(thought)
        parts = kinds(pairs)
        denials = {k for k in heard if negative(k)}

        def say(leave_out):
            out, start = [], True
            for (word, gap), kind in zip(pairs, parts):
                key, p = word.lower(), pause(gap)
                if key in heard:
                    out.append([heard[key]["form"], p, key, ""])
                elif denials and key in STOP and negative(key):     # "not", "don't": any way it knows to say no
                    near = self.space.nearest("not", denials)
                    out.append([heard[near]["form"], p, near, word])
                elif key not in leave_out:
                    near = self.space.nearest(surface(word, start), kind=kind)
                    out.append([heard[near]["form"], p, near, word])
                elif out and p != " " and not ends_sentence(out[-1][1]):
                    out[-1][1] = p          # hand the pause to the word before, unless it already ends a sentence
                start = ends_sentence(p)
            return out

        return say(STOP) or say(set())

    def speak(self, thought):
        """Say the thought using only heard words."""
        return "".join(w + p for w, p, *_ in self.choose(thought)).strip() or "..."

    def remember(self, text, thought):
        """Add to what the model can look back on. When that is full, forget most of it at once:
        dropping one exchange each time would make the model reread everything for every reply."""
        talk = self.memory.talk
        talk.append([text, thought])
        size = lambda: sum(len(a) + len(b) for a, b in talk)
        if len(talk) > HISTORY or size() > HISTORY_CHARS:
            while len(talk) > 1 and (len(talk) > HISTORY // 4 or size() > HISTORY_CHARS // 4): del talk[0]

    def learn(self, text):
        self.space.settle(self.memory.hear(text))

    def count(self, text):
        """Add a visitor's words to the tally of every session."""
        for word, _ in split(text):
            form = self.memory.words[word.lower()]["form"]
            self.ever[form] = self.ever.get(form, 0) + 1
        write(self.tally, self.ever)

    def reply(self, text, visitor=True):
        with self.lock:
            text = clean(text.strip()[:2000])
            self.learn(text)
            if self.memory.words:
                thought = self.think(text)
                said = self.choose(thought)
                spoken = "".join(w + p for w, p, *_ in said).strip() or "..."
                self.remember(text, thought)
                for _, _, key, _ in said:
                    w = self.memory.words[key]
                    w["said"], w["seen"] = w.get("said", 0) + 1, self.memory.turn
            else:
                thought, spoken, said = "", "...", []     # it has never been given a word
            self.memory.save()
            if visitor and self.tally: self.count(text)
            self.board = self.space.board([k for _, _, k, _ in said])
            return {"spoken": spoken, "thought": thought, "said": said, **self.state()}

    def state(self):
        return {"words": [[w["form"], w["n"]] for w in self.memory.words.values()],
                "board": self.board, "ever": list(self.ever.items()), "opening": self.memory.opening}

    def reset(self):
        with self.lock:
            self.memory.clear()
            self.space.settle()
            self.board = []
        self.open()
        return self.state()


PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Hearsay</title>
<style>
  @font-face { font-family: Abril; src: url(/fonts/abril.woff2); }
  @font-face { font-family: Alfa; src: url(/fonts/alfa.woff2); }
  @font-face { font-family: Oswald; src: url(/fonts/oswald.woff2); font-weight: 700; }
  @font-face { font-family: Bowlby; src: url(/fonts/bowlby.woff2); }
  @font-face { font-family: Elite; src: url(/fonts/elite.woff2); }
  @font-face { font-family: Rubik; src: url(/fonts/rubik.woff2); font-weight: 400 700; }
  @font-face { font-family: Playfair; src: url(/fonts/playfair.woff2); size-adjust: 105%; }
  @font-face { font-family: Bebas; src: url(/fonts/bebas.woff2); size-adjust: 118%; }
  @font-face { font-family: Lobster; src: url(/fonts/lobster.woff2); size-adjust: 108%; }
  @font-face { font-family: Courier; src: url(/fonts/courier.woff2); size-adjust: 105%; }
  @font-face { font-family: Rye; src: url(/fonts/rye.woff2); }
  @font-face { font-family: Fraktur; src: url(/fonts/fraktur.woff2); size-adjust: 118%; }
  @font-face { font-family: Marker; src: url(/fonts/marker.woff2); }
  @font-face { font-family: Shrikhand; src: url(/fonts/shrikhand.woff2); }
  @font-face { font-family: Limelight; src: url(/fonts/limelight.woff2); }
  @font-face { font-family: Righteous; src: url(/fonts/righteous.woff2); }
  @font-face { font-family: Graduate; src: url(/fonts/graduate.woff2); }
  :root { --board: #f5c518; --ink: #1b1b1b; --paper: #fff; --string: #c4231f;
          font-family: Rubik, "Segoe UI", system-ui, sans-serif; }
  * { box-sizing: border-box; margin: 0; }
  body { height: 100vh; height: 100dvh; overflow: hidden; display: grid; background: var(--board); color: var(--ink);
         grid-template: "nav nav" auto "chat map" minmax(0, 1fr) "form map" auto / minmax(0, 2fr) minmax(0, 3fr); }
  nav { grid-area: nav; padding: .9rem 1.6rem; display: flex; flex-wrap: wrap; gap: .2rem 1.5rem; align-items: baseline;
        position: relative; z-index: 3; }
  h1 { font-size: 1.5rem; font-weight: 700; }
  #count { margin-right: auto; }
  button { font: inherit; color: var(--ink); background: none; border: 0; padding: .35em 0; cursor: pointer;
           text-decoration: underline; text-underline-offset: .2em; }
  button:hover { text-decoration-thickness: 3px; }
  button:focus-visible { outline: 3px solid #1f4fd8; outline-offset: 2px; }
  input:focus { outline: 2px solid var(--ink); }

  #chat { grid-area: chat; overflow-y: auto; padding: .8rem 1.6rem 1.2rem; position: relative; z-index: 2;
          scrollbar-width: thin; scrollbar-color: #1b1b1b66 transparent; }
  #log { min-height: 100%; display: flex; flex-direction: column; justify-content: flex-end; gap: 1rem;
         overflow-wrap: anywhere; }
  .you { align-self: flex-end; max-width: 88%; }
  .you .bubble { background: var(--paper); padding: .55em .85em; font-size: 1.15rem; line-height: 1.35; }
  .it { align-self: flex-start; max-width: 100%; }
  .it .bubble { display: flex; flex-wrap: wrap; align-items: center; gap: .3em .28em; font-size: 1.05rem; min-height: 1.6em; }
  .it.latest .bubble { font-size: var(--size, 1.5rem); padding-top: .25em; }
  .waiting .bubble::after { content: "\2026"; background: var(--paper); padding: 0 .5em; animation: breathe 1.2s infinite alternate; }
  @keyframes breathe { from { opacity: .35; } }
  .thought { display: none; margin-top: .6rem; font-size: 1.05rem; line-height: 1.35; }
  .meant .thought { display: block; }

  .scrap { display: inline-block; line-height: 1.15; padding: .08em .24em; position: relative; white-space: nowrap;
           max-width: 100%; overflow-wrap: anywhere; }
  .c0 { background: #fff; color: #1b1b1b; }
  .c1 { background: #1b1b1b; color: #f5c518; }
  .c2 { background: #d22b2b; color: #fff; }
  .c3 { background: #1f4fd8; color: #fff; }
  .c4 { background: #f7b6c8; color: #1b1b1b; }
  .c5 { background: #1e7a4c; color: #fff; }
  .c6 { background: #14213d; color: #f7b6c8; }
  .c7 { background: #fff3d6; color: #b81f1b; }
  .c8 { background: #a9d6f5; color: #14213d; }
  .c9 { background: #f26a1b; color: #1b1b1b; }
  .c10 { background: #bfe8cf; color: #14502f; }
  .c11 { background: #5b2a86; color: #fff; }
  .c12 { background: #d9c2f0; color: #3d1a63; }
  .c13 { background: #0e6f78; color: #fff; }
  .c14 { background: #6b3a1e; color: #ffe3b8; }
  .c15 { background: #e6e1d6; color: #1b1b1b; }
  .c16 { background: #7a1730; color: #ffd9df; }
  .c17 { background: #cf2277; color: #fff; }
  .f0 { font-family: Abril, Georgia, serif; }
  .f1 { font-family: Alfa, Rockwell, serif; }
  .f2 { font-family: Oswald, sans-serif; font-weight: 700; }
  .f3 { font-family: Bowlby, sans-serif; }
  .f4 { font-family: Elite, "Courier New", monospace; }
  .f5 { font-family: Rubik, sans-serif; font-weight: 700; }
  .f6 { font-family: Playfair, Georgia, serif; }
  .f7 { font-family: Bebas, sans-serif; }
  .f8 { font-family: Lobster, cursive; }
  .f9 { font-family: Courier, "Courier New", monospace; }
  .f10 { font-family: Rye, Rockwell, serif; }
  .f11 { font-family: Fraktur, Georgia, serif; }
  .f12 { font-family: Marker, cursive; }
  .f13 { font-family: Shrikhand, cursive; }
  .f14 { font-family: Limelight, sans-serif; }
  .f15 { font-family: Righteous, sans-serif; }
  .f16 { font-family: Graduate, Rockwell, serif; }

  #map { grid-area: map; position: relative; overflow: hidden; }
  #lexicon { position: absolute; left: 1.2rem; bottom: 1rem; font-size: 1.1rem; font-weight: 700; z-index: 2; }
  .word { position: absolute; left: 0; top: 0; font-size: var(--f, 1.05rem); white-space: nowrap;
          transition: translate .7s cubic-bezier(.3, .9, .3, 1), opacity .7s; }
  .word.used { outline: 3px solid var(--string); outline-offset: 2px; }
  .wanted { font: 400 1.1rem Rubik, sans-serif; opacity: .55; padding: 0 .2em; }
  #every { position: absolute; inset: 0 0 3rem; overflow-y: auto; padding: 1rem 1.2rem; display: none; flex-wrap: wrap;
           align-content: flex-start; align-items: center; gap: .5rem;
           scrollbar-width: thin; scrollbar-color: #1b1b1b66 transparent; }
  .everyone #every { display: flex; }
  .everyone .word, .everyone #strings { display: none; }
  #strings { position: fixed; inset: 0; width: 100%; height: 100%; pointer-events: none; z-index: 0; fill: none; }
  .string { stroke: var(--string); stroke-width: 2; opacity: .3; }
  .slip { stroke: var(--string); stroke-width: 2.5; }

  form { grid-area: form; padding: 0 1.6rem 1.4rem; display: flex; gap: .6rem; position: relative; z-index: 2; }
  input { flex: 1; min-width: 0; height: 3.2rem; padding: 0 .9rem; font: inherit; font-size: 1.2rem; color: var(--ink);
          background: var(--paper); border: 3px solid var(--ink); border-radius: 0; }
  input::placeholder { color: #5c5c5c; }
  form button { height: 3.2rem; padding: 0 1.1rem; font-size: 1.15rem; font-weight: 700; background: var(--ink);
                color: var(--paper); text-decoration: none; }
  form button:hover { background: #000; text-decoration: underline; }

  @media (max-width: 820px) {
    body { grid-template: "nav" auto "map" 40% "chat" minmax(0, 1fr) "form" auto / minmax(0, 1fr); }
    nav { padding: .5rem 1rem 0; gap: 0 1rem; font-size: .95rem; }
    h1 { font-size: 1.25rem; }
    #chat { padding: .8rem 1rem; }
    form { padding: 0 1rem 1rem; gap: .4rem; }
    form button { padding: 0 .8rem; }
    .word { --f: .9rem; }
    #lexicon { left: 1rem; bottom: .2rem; font-size: .95rem; }
  }
  @media (prefers-reduced-motion: reduce) { .waiting .bubble::after { animation: none; } .word { transition: none; } }
</style>
</head>
<body>
<nav>
  <h1>Hearsay</h1>
  <p id="count"></p>
  <button id="meant" type="button" aria-pressed="false">Show what it meant</button>
  <button id="aloud" type="button" aria-pressed="false" hidden>Speak aloud</button>
  <button id="all" type="button" aria-pressed="false">Show every session</button>
  <button id="reset" type="button">Forget this session</button>
</nav>
<svg id="strings" aria-hidden="true"></svg>
<main id="chat"><div id="log" role="log"></div></main>
<form>
  <input id="say" aria-label="Say something" placeholder="Say something" autocomplete="off" autofocus>
  <button id="mic" type="button" hidden>Talk</button>
  <button>Say</button>
</form>
<section id="map" aria-labelledby="lexicon"><div id="every"></div><h2 id="lexicon">Lexicon</h2></section>
<script>
const $ = id => document.getElementById(id);
const still = matchMedia("(prefers-reduced-motion: reduce)").matches;
let busy = false, now = {words: [], ever: [], board: []}, everyone = false;

const wait = ms => new Promise(r => setTimeout(r, ms));
async function post(path, body) {
  for (let tries = 0; ; tries++) {
    const r = await fetch(path, {method: "POST", headers: {"Content-Type": "application/json"},
                                 body: JSON.stringify(body)});
    if ((r.status === 429 || r.status === 503) && tries < 5) { await wait(2500); continue; }   // sent too fast
    return r.json();
  }
}
const toEnd = () => { $("chat").scrollTop = $("chat").scrollHeight; };

function part(kind, text) {
  const d = document.createElement("div");
  d.className = kind;
  d.textContent = text;
  return d;
}

// ---- scraps. A word always looks the same, and sounds the same, wherever it turns up.
function hash(word) {
  let h = 7;
  for (const c of word.toLowerCase()) h = (h * 31 + c.codePointAt(0)) >>> 0;
  return (h ^ (h >>> 13)) >>> 0;
}
function scrap(key, text) {
  const s = document.createElement("span"), h = hash(key);
  s.className = `scrap c${h % 18} f${Math.floor(h / 18) % 17}`;
  s.style.rotate = (h >>> 4) % 7 - 3 + "deg";
  s.textContent = text;
  return s;
}

// ---- the board. Words settle near the words the model thinks are closest to them.
const pinned = new Map();       // key -> {el, x, y, w, h, near}
let ghosts = [];                // what the latest reply wanted to say but couldn't

function drawBoard(said = []) {
  const box = $("map").getBoundingClientRect(), W = box.width, H = box.height;
  const small = innerWidth <= 820, used = new Set(said.map(s => s[2]));
  const room = Math.max(12, Math.floor(W * H / (small ? 4200 : 7400)));
  // Past a comfortable number, the least used words shrink, fade and drift to the edge, then go.
  const soft = Math.round(room * .9), most = Math.round(room * 1.4);
  const show = now.board.slice(0, Math.max(most, used.size)), keys = new Set(show.map(b => b[0]));
  for (const [k, p] of pinned) if (!keys.has(k)) {
    pinned.delete(k);
    p.el.classList.add("leaving");
    p.el.style.opacity = 0;
    setTimeout(() => p.el.remove(), 750);
  }
  for (const g of ghosts) g.el.remove();
  ghosts = [];
  const fresh = [];
  for (const [i, [key, form, n, near]] of show.entries()) {
    let p = pinned.get(key);
    if (!p) {
      p = {el: scrap(key, form), x: null};
      p.el.classList.add("word");
      $("map").append(p.el);
      pinned.set(key, p);
      fresh.push(p);
    }
    p.near = near.filter(k => keys.has(k)).slice(0, 3);
    p.fade = used.has(key) ? 0 : Math.max(0, (i + 1 - soft) / (most - soft));
    p.el.style.opacity = 1 - .75 * p.fade;
    p.key = key;
    p.el.classList.toggle("used", used.has(key));
    p.el.style.fontSize = `calc(var(--f, 1.05rem) * ${Math.min(1.5, 1 + Math.log2(n) * .12) * (1 - .45 * p.fade)})`;
  }
  const seen = new Set();
  for (const [, , key, wanted] of said) {
    const id = wanted.toLowerCase() + ">" + key;
    if (!wanted || !pinned.has(key) || seen.has(id)) continue;
    seen.add(id);
    const g = {el: part("word wanted", wanted), fade: 0, near: [], to: pinned.get(key), key: "?" + id, x: null};
    g.el.title = "Nobody has given it this word";
    $("map").append(g.el);
    ghosts.push(g);
    fresh.push(g);
  }
  for (const p of fresh) {
    const h = hash(p.key), by = p.to?.x != null ? p.to : p.near.map(k => pinned.get(k)).find(q => q?.x != null);
    p.x = by ? by.x + (h % 90) - 45 : W * (.1 + .8 * (h % 997) / 997);
    p.y = by ? by.y + ((h >>> 9) % 70) - 35 : H * (.1 + .8 * ((h >>> 10) % 991) / 991);
  }
  const all = [...pinned.values(), ...ghosts];
  for (const p of all) {                                    // room for the gap, the tilt and the outline
    const w = p.el.offsetWidth, h = p.el.offsetHeight, line = used.has(p.key) ? 8 : 0;
    p.w = w + 12 + h * .05 + line; p.h = h + 10 + w * .05 + line;
  }
  settle(all, W, H - (small ? 24 : 40));
  for (const p of fresh) { p.el.style.transition = "none"; }
  for (const p of all) p.el.style.translate = `${p.x - p.el.offsetWidth / 2}px ${p.y - p.el.offsetHeight / 2}px`;
  void $("map").offsetWidth;
  for (const p of fresh) p.el.style.transition = "";
}

function settle(all, W, H) {
  const words = all.filter(p => !p.to), reach = Math.sqrt(W * H / all.length);
  const inside = p => {
    p.x = Math.max(p.w / 2 + 8, Math.min(W - p.w / 2 - 8, p.x));
    p.y = Math.max(p.h / 2 + 4, Math.min(H - p.h / 2 - 4, p.y));
  };
  const pull = (p, q, far, force, both) => {
    const dx = q.x - p.x, dy = q.y - p.y, d = Math.hypot(dx, dy) || 1, f = (d - far) / d * force;
    p.x += dx * f; p.y += dy * f;
    if (both) { q.x -= dx * f; q.y -= dy * f; }
  };
  for (let step = 0; step < 160; step++) {                  // draw neighbours together, push the rest apart
    const heat = 1 - step / 160;
    for (const p of words) for (const k of p.near) pull(p, pinned.get(k), reach * .8, .06 * heat, true);
    for (let i = 0; i < words.length; i++) for (let j = 0; j < i; j++) {
      const a = words[i], b = words[j], dx = a.x - b.x || .1, dy = a.y - b.y || .1, d2 = dx * dx + dy * dy;
      if (d2 > reach * reach * 6) continue;
      const f = Math.min(4, reach * reach * .25 / d2) * heat, d = Math.sqrt(d2);
      a.x += dx / d * f; a.y += dy / d * f; b.x -= dx / d * f; b.y -= dy / d * f;
    }
    words.forEach(inside);
  }
  for (const [axis, size] of [["x", W], ["y", H]]) {         // then ease them out to fill the whole board
    [...words].sort((a, b) => a[axis] - b[axis]).forEach((p, i) =>
      { p[axis] = p[axis] * .3 + size * (i + .5) / words.length * .7; });
  }
  if (words.some(p => p.fade)) for (const p of words) {      // little-used words to the edge, the rest further in
    const u = p.x / W * 2 - 1, v = p.y / H * 2 - 1, m = Math.max(Math.abs(u), Math.abs(v), .01);
    const k = p.fade ? (m + (1 - m) * (.5 + .5 * p.fade)) / m : .82;
    p.x = W * (1 + u * k) / 2; p.y = H * (1 + v * k) / 2;
  }
  for (const g of all) if (g.to) {                          // what it wanted sits beside what it had
    const a = hash(g.key) % 628 / 100;
    g.x = g.to.x + Math.cos(a) * 80; g.y = g.to.y + Math.sin(a) * 48;
  }
  for (let step = 0; step < 400; step++) {                  // and make sure nothing covers anything
    for (const g of all) if (g.to && step < 170) pull(g, g.to, 66, .12);
    let touching = false;
    for (let i = 0; i < all.length; i++) for (let j = 0; j < i; j++) {
      const a = all[i], b = all[j], dx = a.x - b.x || .1, dy = a.y - b.y || .1;
      const ox = (a.w + b.w) / 2 - Math.abs(dx), oy = (a.h + b.h) / 2 - Math.abs(dy);
      if (ox <= 0 || oy <= 0) continue;
      touching = true;
      if (ox < oy) { const s = Math.sign(dx) * ox / 2; a.x += s; b.x -= s; }
      else { const s = Math.sign(dy) * oy / 2; a.y += s; b.y -= s; }
    }
    all.forEach(inside);
    if (!touching && step > 170) break;
  }
}

// ---- lines behind the words: faint ones follow the reply from word to word,
// stronger ones run from each word it wanted to the word it had to use
function drawStrings() {
  const mid = e => { const r = e.getBoundingClientRect(); return [r.left + r.width / 2, r.top + r.height / 2]; };
  const spots = latest.map(w => pinned.get(w[2])).filter(Boolean).map(p => mid(p.el));
  let d = "";
  for (let i = 1; i < spots.length; i++) {
    const [x, y] = spots[i - 1], [u, v] = spots[i];
    d += `<path class="string" d="M${x} ${y}Q${(x + u) / 2 + (v - y) * .12} ${(y + v) / 2 - (u - x) * .12} ${u} ${v}"/>`;
  }
  for (const g of ghosts) {
    const [x, y] = mid(g.el), [u, v] = mid(g.to.el), dx = u - x, dy = v - y;
    const edge = Math.min(1, g.el.offsetWidth / 2 / Math.abs(dx || 1), g.el.offsetHeight / 2 / Math.abs(dy || 1));
    d += `<path class="slip" d="M${x + dx * edge} ${y + dy * edge}L${u} ${v}"/>`;
  }
  $("strings").innerHTML = d;
}
let until = 0;
function follow(ms = 0) {                                   // keep the lines attached while things move
  const running = performance.now() < until;
  until = Math.max(until, performance.now() + ms);
  if (running) return;
  const tick = () => { drawStrings(); if (performance.now() < until) requestAnimationFrame(tick); };
  tick();
}
$("map").addEventListener("transitionend", () => follow());
new ResizeObserver(() => { drawBoard(latest); follow(800); }).observe($("map"));
Promise.allSettled([...document.fonts].map(f => f.load())).then(() => { drawBoard(latest); follow(800); });

// ---- talking
let latest = [];
function draw(state, said) {
  now = state;
  const words = everyone ? state.ever : state.words, n = `${words.length} word${words.length === 1 ? "" : "s"}`;
  $("count").textContent = everyone ? `Visitors have said ${n} to it.`
    : words.length === 0 ? "It has never heard a word." : `It knows ${n}.`;
  $("every").replaceChildren(...state.ever.map(([w, n]) => {
    const s = scrap(w, w);
    s.style.fontSize = Math.min(2.6, 1.1 + Math.log2(n) * .28) + "rem";
    return s;
  }));
  if (said) latest = said;
  drawBoard(latest);
  follow(800);
}

function message(who, text) {
  const m = part(who, "");
  m.append(part("bubble", text));
  $("log").append(m);
  toEnd();
  follow();
  return m;
}

function begin(it, said) {                                  // make this the big, pinned-up reply
  for (const m of document.querySelectorAll(".latest")) {
    m.classList.remove("latest");
  }
  it.classList.add("latest");
  it.style.setProperty("--size", said.length <= 6 ? "clamp(1.5rem, 2.1vw, 2rem)" : said.length <= 14 ? "clamp(1.3rem, 1.7vw, 1.6rem)" : "1.25rem");
}
function addWord(it, [form, gap, key]) {
  const s = scrap(key, form + gap.trimEnd());
  it.firstChild.append(s, " ");
  toEnd();
}

async function speak(it, said) {
  begin(it, said);
  if (!said.length) { it.firstChild.textContent = "..."; return; }
  for (const w of said) {
    addWord(it, w);
    if (waiting.length || (still && !aloud)) continue;       // someone is already saying something else: hurry up
    const end = w[1].trim().slice(-1);
    if (aloud) { await say(w[0]); await wait(".?!".includes(end || " ") ? 350 : end ? 180 : 0); continue; }
    await wait(!end ? 190 : ".?!".includes(end) ? 750 : 430);
  }
}

function drawOpening(lines) {
  const later = [...$("log").children];                     // anything said before the opening arrived
  for (const [said, spoken, thought, words = []] of lines) {
    message("you", said);
    const it = message("it", "");
    if (!later.length) { begin(it, words); latest = words; }
    for (const w of words) addWord(it, w);
    if (!words.length) it.firstChild.textContent = spoken;    // saved by an older version
    it.append(part("thought", thought));
  }
  $("log").append(...later);
  if (lines.length && !later.length) drawBoard(latest);
  toEnd();
  follow(800);
}

// ---- voice. Different words get different voices, because different people gave them.
const synth = window.speechSynthesis, Listener = window.SpeechRecognition || window.webkitSpeechRecognition;
let aloud = false, ear = null;

function say(word) {
  return new Promise(done => {
    const h = hash(word), all = synth.getVoices(), mine = all.filter(v => v.lang.slice(0, 2) === "en");
    const voices = mine.length ? mine : all, u = new SpeechSynthesisUtterance(word);
    if (voices.length) u.voice = voices[h % voices.length];
    u.rate = 1.25;
    u.pitch = 0.7 + (h >>> 8) % 7 / 10;
    const limit = setTimeout(done, 2500);                   // some browsers never say they have finished
    u.onend = u.onerror = () => { clearTimeout(limit); done(); };
    synth.speak(u);
  });
}

if (synth) $("aloud").hidden = false;
$("aloud").addEventListener("click", () => {
  aloud = !aloud;
  $("aloud").setAttribute("aria-pressed", aloud);
  $("aloud").textContent = aloud ? "Stop speaking aloud" : "Speak aloud";
  if (!aloud) synth.cancel();
  $("say").focus();
});

if (Listener) $("mic").hidden = false;
$("mic").addEventListener("click", () => {
  if (ear) return ear.stop();
  synth?.cancel();
  ear = new Listener();
  ear.lang = navigator.language;
  ear.interimResults = true;
  let heard = "";
  ear.onresult = e => {
    heard = [...e.results].map(r => r[0].transcript).join("");
    $("say").value = heard;
  };
  ear.onerror = e => {
    if (e.error === "not-allowed") $("say").placeholder = "Allow the microphone to talk to it";
    else if (e.error === "no-speech") $("say").placeholder = "It didn't hear anything";
  };
  ear.onend = () => {
    ear = null;
    $("mic").textContent = "Talk";
    if (heard.trim()) document.querySelector("form").requestSubmit();
  };
  $("mic").textContent = "Listening";
  ear.start();
});

const waiting = [];
document.querySelector("form").addEventListener("submit", async e => {
  e.preventDefault();
  const text = $("say").value.trim();
  if (!text) return;
  $("say").value = "";
  waiting.push([text, message("you", text)]);
  if (busy) return;
  busy = true;
  while (waiting.length) await answer(...waiting.shift());
  busy = false;
});

async function answer(text, yours) {
  const it = message("it waiting", "");
  yours.after(it);
  try {
    const r = await post("/say", {text});
    if (r.error) throw Error(r.error);
    it.className = "it";
    draw(r, r.said);
    await speak(it, r.said);
    it.append(part("thought", r.thought));
    toEnd();
  } catch (err) {
    console.error(err);
    it.className = "it";
    it.firstChild.textContent = "The model stopped answering. Wait a moment, then say it again.";
    waiting.length = 0;
    $("say").value = text;
  }
}

$("meant").addEventListener("click", () => {
  const show = document.body.classList.toggle("meant");
  $("meant").setAttribute("aria-pressed", show);
  $("meant").textContent = show ? "Hide what it meant" : "Show what it meant";
  toEnd();
  follow();
  $("say").focus();
});

$("all").addEventListener("click", () => {
  everyone = document.body.classList.toggle("everyone");
  $("all").setAttribute("aria-pressed", everyone);
  $("all").textContent = everyone ? "Show this session" : "Show every session";
  draw(now);
  $("say").focus();
});

$("reset").addEventListener("click", async () => {
  if (busy || !confirm("Forget every word from this session?")) return;
  busy = true;
  $("log").replaceChildren();
  draw({words: [], ever: now.ever, board: []}, []);
  $("count").textContent = "Forgetting.";
  try {
    const s = await post("/reset", {});
    if (s.error) throw Error(s.error);
    draw(s);
    drawOpening(s.opening);
  } catch (err) {
    message("it", "The model stopped answering. Wait a moment, then try again.");
  }
  busy = false;
  $("say").focus();
});

fetch("/state").then(r => r.json()).then(s => { draw(s); drawOpening(s.opening); });
</script>
</body>
</html>
"""


def load_fonts():
    folder = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fonts")
    names = [f for f in os.listdir(folder) if f.endswith(".woff2")] if os.path.isdir(folder) else []
    return {"/fonts/" + f: open(os.path.join(folder, f), "rb").read() for f in names}


FONTS = load_fonts()


def serve(piece, port):
    class Handler(BaseHTTPRequestHandler):
        def send(self, body, kind="application/json", code=200):
            if not isinstance(body, bytes): body = json.dumps(body).encode()
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/": self.send(PAGE.encode(), "text/html; charset=utf-8")
            elif self.path == "/state": self.send(piece.state())
            elif self.path in FONTS: self.send(FONTS[self.path], "font/woff2")
            else: self.send({"error": "not found"}, code=404)

        def do_POST(self):
            if self.headers.get("Content-Type") != "application/json":
                return self.send({"error": "send JSON"}, code=415)
            try:
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
                if self.path == "/say": self.send(piece.reply(str(body["text"])))
                elif self.path == "/reset": self.send(piece.reset())
                else: self.send({"error": "not found"}, code=404)
            except (KeyError, ValueError):
                self.send({"error": "bad request"}, code=400)
            except (RuntimeError, OSError) as e:
                print("error:", e, file=sys.stderr)
                self.send({"error": str(e)}, code=502)

        def log_message(self, *_): pass

    print(f"Listening at http://localhost:{port}  (Ctrl-C to stop)", flush=True)
    ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()


def terminal(piece):
    for said, spoken, *_ in piece.memory.opening:
        print(f"you  {said}\n\nit   {spoken}\n")
    print("Say something. Ctrl-C to leave.\n")
    while True:
        text = input("you  ")
        r = piece.reply(text)
        print("it   ", end="")
        for w in re.findall(r"\S+\s*", r["spoken"]):
            print(w, end="", flush=True)
            time.sleep(0.7 if w.rstrip()[-1] in ".?!" else 0.4 if w.rstrip()[-1] in ",;:\u2014" else 0.16)
        print("\n")


def main():
    p = argparse.ArgumentParser(description="A local LLM that can only speak in words it has already heard.")
    p.add_argument("--model", default=MODEL, help="Hugging Face GGUF repo or path to a .gguf file")
    p.add_argument("--forget", type=int, default=0, metavar="N",
                   help="lose a word once it hasn't been heard for N messages (default: never)")
    p.add_argument("--drift", type=float, default=DRIFT, metavar="0-1",
                   help=f"how far words move towards the words they're heard beside (default: {DRIFT})")
    p.add_argument("--grammar", type=float, default=GRAMMAR, metavar="0-1",
                   help=f"how much to prefer words of the same part of speech (default: {GRAMMAR})")
    p.add_argument("--memory", metavar="FILE",
                   help="carry on from this session file (default: a new one in heard/ each time)")
    p.add_argument("--silence", action="store_true", help="skip the two opening messages and start with no words")
    p.add_argument("--terminal", action="store_true", help="talk in the terminal instead of the browser")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--llama-port", type=int, default=8081)
    a = p.parse_args()
    memory = a.memory or os.path.join("heard", time.strftime("%Y-%m-%d_%H-%M-%S") + ".json")
    if a.grammar: start_tagger()
    piece = Hearsay(start_model(a.model, a.llama_port), Memory(memory, a.forget), a.drift,
                    () if a.silence else OPENING, "heard.json", a.grammar)
    print(f"This session is kept in {memory}", flush=True)
    try:
        terminal(piece) if a.terminal else serve(piece, a.port)
    except (KeyboardInterrupt, EOFError):
        print()


if __name__ == "__main__":
    main()

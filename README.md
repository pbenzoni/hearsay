# Hearsay

A local LLM that can only speak in words people have said to it.

It thinks a normal reply in private. Then each word of that reply is swapped for the closest word it has heard, measured in the model's own embedding space. If it wants to say "ocean" and only knows "sea", it says "sea". Small words it hasn't heard, like "the" or "of", are left out. The more you talk to it, the more it can say.

## Run it

You need Python 3.9 or later and [llama.cpp](https://github.com/ggml-org/llama.cpp), with `llama-server` on your PATH.

```
pip install numpy gguf nltk
python hearsay.py
```

Then open http://localhost:8000. The first run downloads the model, about 3.3 GB.

To install llama.cpp: `winget install ggml.llamacpp` on Windows, `brew install llama.cpp` on Mac or Linux.

## Options

| Option | What it does |
|---|---|
| `--terminal` | Talk in the terminal instead of the browser |
| `--silence` | Skip the two opening messages and start with no words |
| `--forget N` | Lose any word not heard in the last N messages (off by default) |
| `--memory FILE` | Carry on from an earlier session's file |
| `--drift 0-1` | How far words move towards the words they're heard beside (default 0.3, 0 turns it off) |
| `--grammar 0-1` | How much to prefer a noun for a noun, a verb for a verb (default 0.1, 0 turns it off) |
| `--model X` | Use another Hugging Face GGUF repo, or a path to a `.gguf` file |

## Voice

The board beside the chat is its lexicon, with words of similar meaning near each other. Words outlined in red are the ones it used for the latest reply, joined in order by faint lines. A see-through word with no paper is one it wanted but has never been given, with a red line to the word it used instead. When the board gets crowded, the words used least shrink and fade towards the edges, then leave the board. It still knows them and can still say them.

Press **Talk** to speak to it and **Speak aloud** to hear it. Every word has its own voice, because different people gave it those words. Talking needs Chrome, Edge or Safari, and a page on https or localhost. Browsers may send what you say to their maker's servers to turn it into text.

## What it remembers

Everything stays on your computer. Each time you start it, it begins a new session with no memory of the last one. Each session has its own file in the `heard` folder, holding the words it has heard and the full text of the last few messages. Delete any you don't want to keep, or reopen one with `--memory`.

`heard.json` counts every word visitors have said across all sessions. It's only for show: press "Show every session" on the page to see it. It doesn't change what a session can say, and "Forget this session" and `--forget` don't touch it. Delete the file to clear it. If you show this in public, tell people it remembers what they say.

It won't learn or repeat words on a short list of slurs (`BLOCKED` in `hearsay.py`). That is a word filter, not moderation: creative spellings and nasty combinations of ordinary words will get through.

## License

The code is under the [MIT License](LICENSE).

The default model, Gemma 3 4B, is not part of this repo. It is downloaded separately and comes under Google's [Gemma Terms of Use](https://ai.google.dev/gemma/terms).

The typefaces in `fonts/` are open source, under the licenses beside them.

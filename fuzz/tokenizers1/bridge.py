"""Hugging Face tokenizers 1.x for `python -m tokcpu check`, `compat` and `fuzz`: one long-lived process in an
environment of its own, because the Python references need 0.x (transformers pins it) and a Python environment
holds one version at a time.

One JSON request per stdin line, one JSON answer per stdout line. As fuzz/compat.mjs answers:
    {"op": "load", "dir": ...}              {"runtimes": [name], "errors": {name: message}}
    {"op": "encode", "texts": [...]}        {name: [ids, ...]}, special tokens added (the default)
    {"op": "decode", "ids": [[...], ...]}   {name: [text, ...]}, special tokens skipped
    {"op": "versions"}                      {"runtimes": [name]}
As fuzz/runtimes.mjs answers, where a tick is an encode and a decode with special tokens neither added nor skipped:
    {"op": "run", "pairs": [[input, expected], ...]}    {name: {"ok": true}}, or the first tick that went wrong
    {"op": "tick", "tape": ...}                         {"out": text} or {"error": message}
"""

import json
import sys

import tokenizers
from tokenizers import Tokenizer

NAME = f"tokenizers@{tokenizers.__version__}"
tok = None


def attempt(f, *args):
    """What f gives, or {"error": message}. A panic in the Rust code reaches Python as a BaseException."""
    try:
        return f(*args)
    except (KeyboardInterrupt, SystemExit):
        raise
    except BaseException as e:
        return {"error": (str(e) if isinstance(e, Exception) else f"{type(e).__name__}: {e}")[:300]}


def compiled(path):
    t = Tokenizer.from_file(path)
    t.padding = t.truncation = None
    return t.compile()


def load(req):
    global tok
    r = attempt(compiled, req["dir"] + "/tokenizer.json")
    failed = isinstance(r, dict)
    tok = None if failed else r
    return {"runtimes": [NAME], "errors": {NAME: r["error"]} if failed else {}}


def encode(req):
    return {} if tok is None else {NAME: [attempt(lambda: tok.encode(t).ids) for t in req["texts"]]}


def decode(req):
    return {} if tok is None else {NAME: [attempt(lambda: tok.decode(ids, skip_special_tokens=True)) for ids in req["ids"]]}


def tick(tape):
    r = attempt(lambda: tok.decode(tok.encode(tape, add_special_tokens=False).ids, skip_special_tokens=False))
    return r if isinstance(r, dict) else {"out": r}


def run(req):
    if tok is None:
        return {}
    for n, (x, want) in enumerate(req["pairs"]):
        r = tick(x)
        if r.get("out") != want:
            return {NAME: {"ok": False, "tick": n, **r}}
    return {NAME: {"ok": True}}


ANSWER = {"load": load, "encode": encode, "decode": decode, "run": run, "tick": lambda req: tick(req["tape"]),
          "versions": lambda req: {"runtimes": [NAME]}}

if __name__ == "__main__":
    sys.stdin.reconfigure(encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8")
    for line in sys.stdin:
        req = json.loads(line)
        print(json.dumps(ANSWER[req["op"]](req)), flush=True)

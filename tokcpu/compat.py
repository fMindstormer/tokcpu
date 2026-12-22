"""Does a Hub tokenizer give the same ids in JavaScript as in Python?

`check` runs a model's tokenizer through the JavaScript runtimes and through two Python references, on a
fixed battery of texts, and reports every place they differ: the ids from a default encode (special
tokens added), and the text from a decode of the reference ids (special tokens skipped, no clean-up).

There are two references because neither alone is the truth. The raw `tokenizers` library is what the
tokenizer.json says; `transformers`' AutoTokenizer is what Python users get, and adds model-specific
behaviour on top (CLIP's decode turns its "</w>" markers into spaces), as transformers.js does. Each
difference is marked by which references it differs from: from both (or from the only one that can load
the model) is a real disagreement between JavaScript and Python; from one only means the two Python
references disagree with each other, and the JavaScript runtimes side with the other one.

`compat` does that for the most-downloaded models on the Hub, testing each distinct tokenizer.json once
(by the Hub's file hash), deleting each download once it is checked, and writes one JSON of results. It
saves as it goes and, run again with the same versions, picks up where it stopped (the model list is kept
next to the results). `report` summarises a results file in Markdown and, given an earlier one, says which
models changed between them: .github/workflows/compat.yml runs both whenever a new release comes out.

`--runtimes` picks what is checked: the three JavaScript runtimes by default, and, with `swift`,
swift-transformers (the Swift re-implementation MLX Swift uses), through a bridge in fuzz/swift that is
built once with `swift build -c release --package-path fuzz/swift`. `tokenizers1` is Hugging Face's own
tokenizers 1.x, which changed its API and rebuilt its engine, against the 0.x that `transformers` still
pins; it runs in an environment of its own (fuzz/tokenizers1). In results, a difference's "js" side is
whichever runtime it was found in.

    python -m tokcpu check openai/clip-vit-base-patch32 BAAI/bge-m3
    python -m tokcpu check path/to/a/folder/with/tokenizer.json
    python -m tokcpu check --runtimes js,swift google-bert/bert-base-uncased
    python -m tokcpu check --runtimes tokenizers1 google-bert/bert-base-uncased
    python -m tokcpu compat --top 1000 --out build/compat/results.json
    python -m tokcpu report build/compat/results.json --previous old/results.json
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

TEXTS = {   # name -> (group, text)
    # everyday text
    "english": ("everyday", "The quick brown fox jumps over the lazy dog. It's 3:45pm, time for tea!"),
    "prose": ("everyday", "“Well,” she said — pausing… — “we’ll see.” Then, after a long while, she smiled and left the room; "
                          "nobody followed her (not even the dog)."),
    "numbers": ("everyday", "In 2024, revenue grew 12.5% to $3,400,000 (≈ €3.1M); call +1 (555) 010-9999 by 31/12."),
    "code": ("everyday", "def f(x):\n    return x**2  # square\n\nprint(f(3))\n"),
    "javascript": ("everyday", "const a = [1, 2, 3].map((x) => x * 2); // {}\nif (a !== null) { console.log(`${a}`); }"),
    "url": ("everyday", "Visit https://example.com/path?q=1&r=2#frag or mail me@example.org."),
    "markdown": ("everyday", "# Title\n\n- item **bold** _it_ `code`\n\n| a | b |\n|---|---|\n| 1 | 2 |"),
    "json": ("everyday", '{"name": "Ünïcødé", "values": [1, 2.5, null, true], "nested": {"k": "v"}}'),
    "whitespace": ("everyday", "a  b   c\t\td\n\n\ne  "),
    "windows-lines": ("everyday", "Line one\r\n\tLine two\r\nLine three"),
    "special-tokens": ("everyday", "<s> </s> <pad> <unk> <mask> [CLS] [SEP] [MASK] <|endoftext|> <|im_start|>user\nHi<|im_end|>"),
    # languages
    "german": ("languages", "Grüße aus München! Straße, Maß, Fußgängerübergänge."),
    "french": ("languages", "L'été dernier, nous sommes allés à Noël… « Bonjour », a dit Chloé."),
    "spanish-portuguese": ("languages", "¿Qué tal? ¡Muy bien! Ação, coração, pão e maçã."),
    "russian": ("languages", "Привет, мир! Съешь же ещё этих мягких французских булок."),
    "chinese": ("languages", "东京是日本的首都。今天天气很好！"),
    "japanese": ("languages", "東京は晴れ。カタカナとひらがな、漢字を混ぜます。"),
    "korean": ("languages", "안녕하세요, 세계! 한국어 문장입니다."),
    "arabic": ("languages", "مرحبا بالعالم! هذه جملة عربية مع تشكيل: كَتَبَ"),
    "hebrew": ("languages", "שלום עולם! זה משפט בעברית."),
    "hindi": ("languages", "नमस्ते दुनिया! यह एक हिंदी वाक्य है।"),
    "thai": ("languages", "สวัสดีชาวโลก ภาษาไทยไม่มีช่องว่างระหว่างคำ"),
    "vietnamese": ("languages", "Xin chào thế giới! Tiếng Việt có dấu."),
    "greek": ("languages", "Γειά σου Κόσμε! ΣΟΦΟΣ σοφός."),
    "turkish": ("languages", "İstanbul'da ılık bir gün; IŞIK ışık."),
    "mixed-scripts": ("languages", "ABC абв αβγ אבג 123 ١٢٣ ๑๒๓"),
    # emoji and Unicode
    "emoji": ("unicode", "Great job! 👍🏽🎉 😂😂 ❤️"),
    "emoji-sequences": ("unicode", "👩‍💻 deploys 🚀 to 🇺🇦 and 👨‍👩‍👧"),
    "decomposed": ("unicode", "été au café"),
    "fullwidth": ("unicode", "ＦＵＬＬ ｗｉｄｔｈ １２３"),
    "math-letters": ("unicode", "𝔸𝕓𝕔 𝟙𝟚𝟛 and 𝒳"),
    "zero-width": ("unicode", "zero​width‌non‍joiner⁠word"),
    "no-break-spaces": ("unicode", "Price: 100 €, distance 5 km"),
    "byte-order-mark": ("unicode", "﻿The quick brown fox."),
    "byte-order-mark-inside": ("unicode", "end of the first file.﻿Start of the second file."),
    "next-line": ("unicode", "first line\u0085second line"),
    "controls": ("unicode", "bell\x07 tab\t null\x00 escape\x1b[0m del\x7f"),
    "private-use": ("unicode", "privateuse \U000f0000"),
    # stress
    "long-word": ("stress", "pneumonoultramicroscopicsilicovolcanoconiosis" * 7),
    "long-run": ("stress", "a" * 300),
    "repeats": ("stress", "!!!!!!!!!!" * 6 + " " + "\n" * 12 + "ha" * 40),
    "single-space": ("stress", " "),
}
JS = ("tj3", "tj4", "tokenizers")   # fuzz/compat.mjs's runtimes, as `--runtimes` names them
SWIFT = ROOT / "fuzz" / "swift"     # the swift-transformers bridge's package
SWIFT_BRIDGE = SWIFT / ".build" / "release" / "compat"
SWIFT_BUILD = "swift build -c release --package-path fuzz/swift"
V1 = ROOT / "fuzz" / "tokenizers1"  # tokenizers 1.x: the bridge, and the environment it runs in
V1_PYTHON = V1 / ".venv" / "bin" / "python"
V1_BUILD = "python3 -m venv fuzz/tokenizers1/.venv && fuzz/tokenizers1/.venv/bin/pip install -r fuzz/tokenizers1/requirements.txt"


def runtimes(spec: str) -> tuple[str, ...]:
    """`--runtimes`: comma-separated names from JS, "swift" and "tokenizers1", or "js" for all of JS."""
    out = []
    for name in (n.strip() for n in spec.split(",")):
        if name not in (*JS, "js", "swift", "tokenizers1"):
            raise ValueError(f"unknown runtime {name!r}: choose from js, {', '.join(JS)}, swift, tokenizers1")
        out += [n for n in (JS if name == "js" else (name,)) if n not in out]
    return tuple(out)


def available(names: tuple[str, ...], log=print) -> tuple[str, ...]:
    """The runtimes that can run here: swift-transformers only once its bridge is built, and tokenizers 1.x
    only once its environment is made."""
    if "swift" in names and not SWIFT_BRIDGE.exists():
        log(f"swift-transformers: skipped, its bridge is not built; build it with `{SWIFT_BUILD}`")
        names = tuple(n for n in names if n != "swift")
    if "tokenizers1" in names and not V1_PYTHON.exists():
        log(f"tokenizers 1.x: skipped, it has no environment yet; make it with `{V1_BUILD}` (Python 3.11 or later)")
        names = tuple(n for n in names if n != "tokenizers1")
    if not names:
        raise SystemExit("no runtime left to check")
    return names


def swift_version() -> str:
    """The swift-transformers version fuzz/swift is built on, from its Package.resolved."""
    pins = json.loads((SWIFT / "Package.resolved").read_text())["pins"]
    return next(p["state"]["version"] for p in pins if p["identity"] == "swift-transformers")


class Js:
    """The runtimes under test, answering as one: fuzz/compat.mjs's JavaScript runtimes, one process each (on
    Linux, two transformers.js versions' onnxruntime builds cannot share a process), swift-transformers when
    `runtimes` names "swift", and tokenizers 1.x when it names "tokenizers1"."""

    def __init__(self, node: str = "node", runtimes: tuple[str, ...] = JS):
        self.parts = ([Node(node, which) for which in JS if which in runtimes]
                      + ([Swift()] if "swift" in runtimes else []) + ([V1Bridge()] if "tokenizers1" in runtimes else []))

    def ask(self, **req):
        for p in self.parts:
            p.send(req)
        answers = [p.receive() for p in self.parts]
        if req["op"] == "versions":
            node = next((a for a in answers if "node" in a), {})
            return ({"node": node.get("node"), "v8": node.get("v8")} | {k: a[k] for a in answers for k in ("os",) if k in a}
                    | {"jsonParseBug": any(a.get("jsonParseBug") for a in answers),
                       "runtimes": [rt for a in answers for rt in a["runtimes"]]})
        if failed := next((a for a in answers if "error" in a), None):
            return failed
        if req["op"] == "load":
            return {"runtimes": [rt for a in answers for rt in a["runtimes"]], "errors": {k: v for a in answers for k, v in a["errors"].items()}}
        return {k: v for a in answers for k, v in a.items()}

    def close(self):
        for p in self.parts:
            p.close()


class Node:
    """One fuzz/compat.mjs process."""

    def __init__(self, node: str, *runtimes: str):
        self.open("fuzz/compat.mjs", node, ROOT / "fuzz" / "compat.mjs", *runtimes, cwd=ROOT / "fuzz")

    def open(self, name: str, *command, cwd: Path | None = None):
        self.what, self.err = name, tempfile.TemporaryFile()
        self.p = subprocess.Popen([str(c) for c in command], cwd=cwd, text=True, encoding="utf-8",
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.err)

    def send(self, req: dict):
        try:
            self.p.stdin.write(json.dumps(req, ensure_ascii=False) + "\n")
            self.p.stdin.flush()
        except BrokenPipeError:   # receive says why
            pass

    def receive(self) -> dict:
        line = self.p.stdout.readline()
        if not line:
            self.p.wait(10)
            self.err.seek(0)
            raise RuntimeError(f"{self.what} exited ({self.p.returncode}): {self.err.read().decode(errors='replace')[-2000:]}")
        return json.loads(line)

    def close(self):
        try:
            self.p.stdin.close()
            self.p.wait(10)
        except Exception:   # it died, or hangs
            self.p.kill()
        self.err.close()


class V1Bridge(Node):
    """fuzz/tokenizers1's bridge on tokenizers 1.x, answering as a fuzz/compat.mjs process does."""

    def __init__(self, python: Path | None = None):
        self.open("fuzz/tokenizers1/bridge.py", python or V1_PYTHON, V1 / "bridge.py")


class Swift(Node):
    """fuzz/swift's bridge on swift-transformers, answering as a fuzz/compat.mjs process does. Where
    swift-transformers fails it traps rather than throws (it force-unwraps the id of a token its vocabulary
    lacks, say), and the process dies. It is then started again, the tokenizer loaded again, and the request
    asked again one item at a time, so only the items that kill it are lost, each as {"error": "crashed: ..."}
    in place of its answer (JavaScript's throws come back as {"error": ...} too); a load that kills it is a
    load error."""

    def __init__(self, exe: Path | None = None, name: str | None = None):
        self.exe, self.name = exe or SWIFT_BRIDGE, name or f"swift-transformers@{swift_version()}"
        self.dir = self.req = None   # the folder loaded, and the request being answered
        self.start()

    def start(self):
        self.open("the swift-transformers bridge", self.exe, self.name)

    def send(self, req: dict):
        self.req = req
        super().send(req)

    def receive(self) -> dict:
        line = self.p.stdout.readline()
        if not line:
            return self.recover()
        a = json.loads(line)
        if self.req["op"] == "load":
            self.dir = None if a.get("errors") else self.req["dir"]
        return a

    def died(self) -> str:
        """Why the process ended (its last words on stderr, or its exit status); a new one takes its place."""
        try:
            code = self.p.wait(10)
        except subprocess.TimeoutExpired:
            self.p.kill()
            code = self.p.wait()
        self.err.seek(0)
        said = [x for x in self.err.read().decode(errors="replace").splitlines() if x.strip()]
        why = next((x for x in reversed(said) if "Fatal error" in x), said[-1] if said else "")
        why = why[why.find("Fatal error"):] if "Fatal error" in why else why   # without the source path
        self.close()
        self.start()
        return why or (f"signal {-code}" if code < 0 else f"exit status {code}")

    def round_trip(self, req: dict) -> dict | None:
        """One answer, or None if the process died on the way."""
        self.send(req)
        line = self.p.stdout.readline()
        return json.loads(line) if line else None

    def recover(self) -> dict:
        req, why = self.req, self.died()
        if req["op"] == "load":
            self.dir = None
            return {"runtimes": [self.name], "errors": {self.name: f"crashed: {why}"[:300]}}
        if req["op"] not in ("encode", "decode") or self.dir is None:
            raise RuntimeError(f"the swift-transformers bridge exited: {why}")
        key = "texts" if req["op"] == "encode" else "ids"
        out, loaded = [], False
        for item in req[key]:
            if not loaded:   # in the process that took the dead one's place
                if self.round_trip({"op": "load", "dir": self.dir}) is None:
                    raise RuntimeError(f"the swift-transformers bridge died loading {self.dir} again: {self.died()}")
                loaded = True
            a = self.round_trip({**req, key: [item]})
            if a is None:
                out.append({"error": f"crashed: {self.died()}"[:300]})
                loaded = False
            else:
                out.append(a.get(self.name, [{"error": "the bridge could not load the tokenizer again"}])[0])
        if not loaded:   # leave a process with the tokenizer loaded, for the next request
            self.round_trip({"op": "load", "dir": self.dir})
        self.req = req
        return {self.name: out}


def first_difference(a: list, b: list) -> int:
    return next((i for i in range(min(len(a), len(b))) if a[i] != b[i]), min(len(a), len(b)))


def cause(text_name: str, ref_tokens: list[str], js_tokens: list[str], at: int = 0, runtime: str = "",
          ref_text: str | None = None, got_text: str | None = None) -> str:
    """A best guess at which known difference this is, from what the two sides produced (`at` is the
    first difference, as an index into both token lists; a decode difference gives the two texts instead).
    swift-transformers' own rules come first, for it alone; tokenizers 1.x has only its own."""
    if runtime.startswith("tokenizers@"):
        return v1_cause(ref_text, got_text)
    if runtime.startswith("swift-transformers") and (c := swift_cause(text_name, ref_tokens, js_tokens, at, ref_text, got_text)):
        return c
    if any(t.startswith("<0x") for t in ref_tokens) and not any(t.startswith("<0x") for t in js_tokens):
        return "byte fallback ignored"
    if text_name in ("byte-order-mark", "byte-order-mark-inside", "next-line"):
        return "whitespace (U+FEFF, U+0085)"
    if at < len(ref_tokens) and at < len(js_tokens) and ref_tokens[at].startswith("▁") \
            and not js_tokens[at].startswith("▁") and all(t.startswith("<") for t in ref_tokens[:at]):
        return "no leading ▁"
    # a final ς where Python has σ: as itself, or as its last byte in ByteLevel's alphabet (0x82 is Ĥ)
    if text_name == "greek" and any("ς" in t or "Ĥ" in t for t in js_tokens[at:at + 1]):
        return "final sigma (toLowerCase)"
    return "other"


def _cleaned(c: str) -> bool:
    """Would BertNormalizer's clean_text drop this character (NUL, U+FFFD, controls other than \\t \\n \\r, and
    format, private-use, surrogate and unassigned characters)?"""
    import unicodedata
    return c in "\x00\ufffd" or (c not in "\t\n\r" and unicodedata.category(c) in ("Cc", "Cf", "Co", "Cs", "Cn"))


def swift_cause(text_name: str, ref_tokens: list[str], got_tokens: list[str], at: int,
                ref_text: str | None, got_text: str | None) -> str | None:
    """The known swift-transformers differences, or None (notes/swift-transformers.md has a repro of each)."""
    if ref_text is not None:   # a decode
        if "##" in got_text and "##" not in ref_text:   # hasPrefix("##") compares Characters: "#" + a mark is one
            return "## kept before a mark"
        return None
    # BertNormalizer's clean_text keeps what it should drop; WordPiece then makes [UNK] of the word, or splits it
    # where CharacterSet.whitespaces (U+200B) or ICU's \s (U+0085) sees a space
    if any(_cleaned(c) for c in TEXTS.get(text_name, ("", ""))[1]) and (
            "[UNK]" in got_tokens[at:] or any(t.startswith("##") and len(t) > 2 for t in ref_tokens)):
        return "clean_text keeps controls"
    # Metaspace with "split": false lets BPE merge across a ▁ (runs of spaces become ▁▁, ▁▁▁): swift-transformers
    # always splits before each ▁
    if any(len(t) > 1 and set(t) == {"▁"} for t in ref_tokens[at:at + 1]) and got_tokens[at:at + 1] == ["▁"]:
        return "Metaspace split ignored"
    return None


def v1_cause(ref_text: str | None, got_text: str | None) -> str:
    """The known tokenizers 1.x differences from 0.x that models on the Hub have, or "other". All are in decoding
    (notes/tokenizers-1.0.md has a repro of each)."""
    import unicodedata
    if ref_text is None:   # an encode
        return "other"
    if got_text.count("<unk>") > ref_text.count("<unk>"):   # the vocabulary lists it twice, one of them special
        return "<unk> not skipped"
    if "\ufffd" in ref_text and "\ufffd" not in got_text:    # 0.x reads an added token's é as a ByteLevel letter
        return "added token's text kept"
    plain = lambda t: "".join(c for c in unicodedata.normalize("NFD", t.replace("▁", " ")).casefold()
                              if not (c.isspace() or unicodedata.combining(c)))
    return "added token normalized" if plain(ref_text) == plain(got_text) else "other"


VERDICTS = {   # which references a difference is against -> what it says
    "both": "JavaScript differs from Python",
    "transformers": "the Python references disagree; JavaScript sides with tokenizers",
    "tokenizers": "the Python references disagree; JavaScript sides with transformers",
}


def counts(rt: str, diff: dict) -> bool:
    """Does a difference count against a runtime? One against both references does, or against the only one
    that loads the model. For tokenizers 1.x, so does one against the raw 0.x library alone: that is what
    it replaces, whatever `transformers` adds on top."""
    return diff["verdict"] == "both" or (rt.startswith("tokenizers@") and "tokenizers" in diff["against"])


def references(d: Path) -> tuple[dict, object]:
    """The two Python references: the raw `tokenizers` library, and `transformers`' AutoTokenizer, which
    adds model-specific behaviour on top. Each maps to (encode, decode) functions, or to an error."""
    from tokenizers import Tokenizer
    from transformers import AutoTokenizer, logging
    logging.set_verbosity_error()
    refs = {}
    raw = None
    try:
        raw = Tokenizer.from_file(str(d / "tokenizer.json"))
        raw.no_padding()
        raw.no_truncation()
        refs["tokenizers"] = (lambda t: raw.encode(t).ids, lambda ids: raw.decode(ids, skip_special_tokens=True))
    except Exception as e:
        refs["tokenizers"] = f"cannot load it: {str(e)[:200]}"
    try:
        try:
            tf = AutoTokenizer.from_pretrained(str(d), trust_remote_code=False)   # never run a repo's code
        except Exception:   # a model config it cannot read (timm's, say): the tokenizer config alone may do
            if not (d / "config.json").exists():
                raise
            with tempfile.TemporaryDirectory() as bare:
                for f in d.iterdir():
                    if f.is_file() and f.name != "config.json":
                        shutil.copy(f, bare)
                tf = AutoTokenizer.from_pretrained(bare, trust_remote_code=False)
        refs["transformers"] = (tf.encode, lambda ids: tf.decode(ids, skip_special_tokens=True,
                                                                 clean_up_tokenization_spaces=False))
    except Exception as e:
        refs["transformers"] = f"cannot load it: {type(e).__name__}: {str(e)[:200]}"
    return refs, raw


def check_dir(d: Path, js: Js) -> dict:
    """Compare one tokenizer folder in every JavaScript runtime against both Python references. Decoding
    skips special tokens and turns clean-up off on both sides: the clean-up default has changed between
    versions, and it would hide what the decoder itself does."""
    refs, raw = references(d)
    ok = {k: v for k, v in refs.items() if not isinstance(v, str)}
    out = {"model": _kind(json.loads((d / "tokenizer.json").read_text(encoding="utf-8"))),
           "references": {k: (v if isinstance(v, str) else "ok") for k, v in refs.items()}, "runtimes": {}}
    if not ok:
        return out | {"error": "neither Python reference can load it"}
    names = list(TEXTS)
    texts = [TEXTS[n][1] for n in names]
    want = {k: [enc(t) for t in texts] for k, (enc, _) in ok.items()}
    want_text = {k: [ok[k][1](ids) for ids in want[k]] for k in ok}
    token = lambda i: raw.id_to_token(i) if raw is not None and isinstance(i, int) else str(i)
    load = js.ask(op="load", dir=str(d.resolve()))
    if "errors" not in load:
        return out | {"error": f"the runtimes could not read it: {load.get('error')}"}
    enc = js.ask(op="encode", texts=texts)
    dec = {k: js.ask(op="decode", ids=want[k]) for k in ok}
    for rt in load["runtimes"]:
        if rt in load["errors"]:
            out["runtimes"][rt] = {"load_error": load["errors"][rt]}
            continue
        diffs = {}
        for i, name in enumerate(names):
            got = enc[rt][i]
            per_ref = {}
            for k in ok:
                if isinstance(got, dict):
                    per_ref[k] = {"kind": "encode", "error": got["error"]}
                elif got != want[k][i]:
                    at = first_difference(want[k][i], got)
                    a = [token(x) for x in want[k][i][max(0, at - 2):at + 4]]
                    b = [token(x) for x in got[max(0, at - 2):at + 4]]
                    per_ref[k] = {"kind": "encode", "at": at, "python": a, "js": b,
                                  "cause": cause(name, a, b, min(at, 2), rt)}
                else:
                    g = dec[k][rt][i]
                    if isinstance(g, dict):
                        per_ref[k] = {"kind": "decode", "error": g["error"]}
                    elif g != want_text[k][i]:
                        per_ref[k] = {"kind": "decode", "python": want_text[k][i][:200], "js": g[:200],
                                      "cause": cause(name, [], [], 0, rt, want_text[k][i], g)}
            if per_ref:
                first = per_ref.get("transformers") or per_ref["tokenizers"]
                diffs[name] = first | {"against": sorted(per_ref),
                                       "verdict": "both" if len(per_ref) == len(ok) else next(iter(per_ref))}
        out["runtimes"][rt] = {"differences": diffs}
    return out


def _types(x: dict | None) -> str | None:
    """A component's type, with a Sequence's parts in brackets: "Sequence(NFC,Lowercase)"."""
    if x is None:
        return None
    parts = x.get("normalizers") or x.get("pretokenizers") or x.get("decoders")
    return x["type"] + (f"({','.join(filter(None, map(_types, parts)))})" if parts else "")


def _kind(spec: dict) -> dict:
    """The parts of a tokenizer that say what kind it is, for the report."""
    m = spec["model"]
    kind = m.get("type") or ("BPE" if "merges" in m else "Unigram" if isinstance(m.get("vocab"), list)
                             else "WordPiece" if "max_input_chars_per_word" in m else "WordLevel")
    return {"model": kind, "normalizer": _types(spec.get("normalizer")),
            "pre_tokenizer": _types(spec.get("pre_tokenizer")), "decoder": _types(spec.get("decoder")),
            "byte_fallback": bool(m.get("byte_fallback"))}


def download(repo: str, to: Path) -> Path | str:
    """tokenizer.json, and the small files AutoTokenizer reads next to it."""
    from huggingface_hub import hf_hub_download
    from huggingface_hub.utils import EntryNotFoundError, GatedRepoError
    try:
        hf_hub_download(repo, "tokenizer.json", local_dir=to)
    except GatedRepoError:
        return "gated"
    except EntryNotFoundError:
        return "no tokenizer.json"
    except Exception as e:   # rate limits that outlast the retries, network errors: try again next run
        return f"download failed: {type(e).__name__}"
    for name in ("tokenizer_config.json", "special_tokens_map.json", "config.json"):
        try:
            hf_hub_download(repo, name, local_dir=to)
        except Exception:
            pass
    if not (to / "tokenizer_config.json").exists():
        (to / "tokenizer_config.json").write_text("{}")
    return to


def versions(js: Js) -> dict:
    import tokenizers
    import transformers
    v = js.ask(op="versions")
    return {"transformers": transformers.__version__, "tokenizers": tokenizers.__version__,
            "node": v["node"], "v8": v["v8"],
            "json_parse_bug": v["jsonParseBug"], "runtimes": v["runtimes"]} | ({"swift_os": v["os"]} if "os" in v else {})


def warn_v8(v: dict, log=print):
    if v["json_parse_bug"]:
        log(f"warning: this Node ({v['node']}) has V8's JSON.parse bug (nodejs/node#63785), which can corrupt a\n"
            "tokenizer loaded after another one; differences may be spurious. Use --node with Node 22.")


def check(repos: list[str], node: str = "node", log=print, runtimes: tuple[str, ...] = JS) -> int:
    js = Js(node, available(runtimes, log))
    warn_v8(versions(js), log)
    bad = 0
    for repo in repos:
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(repo) if (Path(repo) / "tokenizer.json").exists() else download(repo, Path(tmp))
            if isinstance(d, str):
                log(f"{repo}: skipped ({d})")
                continue
            r = check_dir(d, js)
        if "error" in r:
            log(f"{repo}: {r['error']}")
            continue
        for k, v in r["references"].items():
            if v != "ok":
                log(f"{repo}: Python {k} {v}")
        log(f"\n{repo}  ({r['model']['model']}, normalizer {r['model']['normalizer']}, pre-tokenizer {r['model']['pre_tokenizer']})")
        for rt, res in r["runtimes"].items():
            if "load_error" in res:
                bad += 1
                log(f"  {rt}: cannot load it: {res['load_error']}")
                continue
            diffs = res["differences"]
            real = sum(counts(rt, d_) for d_ in diffs.values())
            bad += bool(real)
            log(f"  {rt}: " + ("same on all texts" if not diffs else
                               f"differs from Python on {real} of {len(TEXTS)} texts"
                               + (f"; the references disagree on {len(diffs) - real} more" if len(diffs) > real else "")))
            side = "swift" if rt.startswith("swift-transformers") else "1.x" if rt.startswith("tokenizers@") else "js"
            for name, d_ in sorted(diffs.items(), key=lambda x: not counts(rt, x[1])):
                vs = "vs " + " and ".join(d_["against"])
                if "error" in d_:
                    log(f"    {name:24s} {d_['kind']} error ({vs}): {d_['error'][:100]}")
                elif d_["kind"] == "encode":
                    log(f"    {name:24s} ids differ at token {d_['at']} ({vs}): python {d_['python']} {side} {d_['js']}  [{d_['cause']}]")
                else:
                    log(f"    {name:24s} decode ({vs}): python {d_['python'][:60]!r} {side} {d_['js'][:60]!r}  [{d_['cause']}]")
    js.close()
    return 1 if bad else 0


def log_now(*a):
    print(*a, flush=True)


LISTED = ("no tokenizer.json", "gated", "not found")   # why a listed model has no tokenizer to check


def unlisted(models: list[dict]) -> int:
    """How many models the Hub would not list ("not listed: ..."; older runs kept its error text instead)."""
    return sum("tokenizer" not in m and m.get("skip") not in LISTED for m in models)


class HubPacer:
    """Runs Hub API calls from several threads and waits out rate limits for all of them. An HTTP 429 pauses
    every caller until the window resets, as the Hub's RateLimit header says ("api";r=0;t=55: anonymous
    callers get 500 API requests in five minutes); a server or network error is tried again shortly."""

    def __init__(self, tries: int = 6, log=log_now, sleep=time.sleep, clock=time.monotonic):
        self.tries, self.log, self.sleep, self.clock = tries, log, sleep, clock
        self.until = 0.0
        self.lock = threading.Lock()

    def wait_for(self, e: Exception, attempt: int) -> tuple[float, str] | None:
        """Seconds to wait after `e` and why, or None when trying again will not help."""
        response = getattr(e, "response", None)
        status = getattr(response, "status_code", None)
        if status == 429:
            headers = dict((k.lower(), str(v)) for k, v in (getattr(response, "headers", None) or {}).items())
            m = re.search(r"\bt\s*=\s*(\d+)", headers.get("ratelimit", ""))
            if m:
                return int(m.group(1)) + 1, "rate limit"
            after = headers.get("retry-after", "")
            return (int(after) if after.isdigit() else min(300, 15 * 2 ** attempt)), "rate limit"
        if status in (500, 502, 503, 504):
            return min(120, 5 * 2 ** attempt), f"HTTP {status}"
        if status is None and any(w in c.__name__ for c in type(e).__mro__ for w in ("Connection", "Timeout", "Transport")):
            return min(120, 5 * 2 ** attempt), type(e).__name__
        return None

    def __call__(self, f):
        for attempt in range(self.tries):
            with self.lock:
                delay = self.until - self.clock()
            if delay > 0:
                self.sleep(delay)
            try:
                return f()
            except Exception as e:
                w = self.wait_for(e, attempt)
                if w is None or attempt == self.tries - 1:
                    raise
                with self.lock:
                    if self.clock() + w[0] > self.until + 1:   # once per pause, not once per waiting thread
                        self.log(f"  Hub {w[1]}: waiting {w[0]:.0f}s")
                    self.until = max(self.until, self.clock() + w[0])


def hub_models(top: int, cache: Path, log=log_now, api=None, pace: HubPacer | None = None, workers: int = 8) -> list[dict]:
    """The `top` most-downloaded models, each with its tokenizer.json's hash, or why it has none: "no
    tokenizer.json", "gated", "not found", or "not listed: ..." when the Hub kept refusing. A run with the same
    cache lists those again. The listing's file names settle which models have no tokenizer.json, so only the
    others cost a request each (about 450 of the top 1,000, inside one anonymous rate-limit window)."""
    if api is None:
        from huggingface_hub import HfApi
        api = HfApi()
    pace = pace or HubPacer(log=log)
    models = json.loads(cache.read_text())[:top] if cache.exists() else []
    if len(models) < top:
        models = []
        for m in pace(lambda: list(api.list_models(sort="downloads", limit=top, expand=[
                "downloads", "likes", "pipeline_tag", "library_name", "siblings"]))):
            row = {"repo": m.id, "downloads": m.downloads, "likes": m.likes, "pipeline": m.pipeline_tag,
                   "library": m.library_name}
            files = getattr(m, "siblings", None)
            if files is not None and not any(f.rfilename == "tokenizer.json" for f in files):
                row["skip"] = "no tokenizer.json"
            models.append(row)

    def blob(m):
        m = {k: v for k, v in m.items() if k not in ("tokenizer", "size", "skip")}
        try:
            info = {p.path: p for p in pace(lambda: api.get_paths_info(m["repo"], ["tokenizer.json"]))}
        except Exception as e:
            status = getattr(getattr(e, "response", None), "status_code", None)
            if status in (401, 403) or "gated" in str(e).lower():
                return m | {"skip": "gated"}
            if status == 404:
                return m | {"skip": "not found"}
            return m | {"skip": f"not listed: {f'HTTP {status}' if status else type(e).__name__}"}
        p = info.get("tokenizer.json")
        if p is None:
            return m | {"skip": "no tokenizer.json"}
        return m | {"tokenizer": (p.lfs.sha256 if p.lfs else p.blob_id), "size": p.size}
    todo = [i for i, m in enumerate(models) if "tokenizer" not in m and m.get("skip") not in LISTED]
    if todo:
        with ThreadPoolExecutor(workers) as ex:
            for i, m in zip(todo, ex.map(lambda i: blob(models[i]), todo)):
                models[i] = m
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(models))
    return models


def compat(top: int, out: Path, node: str = "node", log=log_now, runtimes: tuple[str, ...] = JS) -> dict:
    """Check the `top` most-downloaded models; one test per distinct tokenizer.json."""
    runtimes = available(runtimes, log)
    models = hub_models(top, out.with_name(out.stem + "-models.json"), log)
    distinct = {}
    for m in models:
        if "tokenizer" in m:
            distinct.setdefault(m["tokenizer"], m["repo"])
    js = Js(node, runtimes)
    v = versions(js)
    warn_v8(v, log)
    old = json.loads(out.read_text()) if out.exists() else None
    results = {}
    if old and same_versions(old["versions"]) == same_versions(v):
        results = {h: r for h, r in old["tokenizers"].items() if not str(r.get("error", "")).startswith("download failed")}
    elif old:
        log(f"{out} was made with other versions; starting again")
    log(f"{len(models)} models; {sum('tokenizer' in m for m in models)} have a tokenizer.json; "
        f"{len(distinct)} distinct files; {len(results)} already checked")
    if unlisted(models):
        log(f"warning: the Hub would not list {unlisted(models)} of the {len(models)} models; the report counts them apart")

    def save():
        data = {"generated": time.strftime("%Y-%m-%d"), "versions": v,
                "texts": {k: {"group": g, "text": t} for k, (g, t) in TEXTS.items()},
                "models": models, "tokenizers": results}
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False))
        tmp.replace(out)
        return data
    todo = [(h, repo) for h, repo in distinct.items() if h not in results]
    for n, (h, repo) in enumerate(todo):
        with tempfile.TemporaryDirectory() as tmp:
            d = download(repo, Path(tmp))
            try:
                results[h] = {"error": d} if isinstance(d, str) else check_dir(d, js)
            except Exception as e:   # one odd tokenizer must not end the run
                results[h] = {"error": f"check failed: {type(e).__name__}: {str(e)[:200]}"}
                js.close()
                js = Js(node, runtimes)
        if (n + 1) % 10 == 0:
            save()
            log(f"  {n + 1} / {len(todo)} checked")
    js.close()
    return save()


def same_versions(v: dict) -> tuple:
    """What has to match for one run to continue another."""
    return v["transformers"], v["tokenizers"], v["node"], tuple(v["runtimes"])


def short(rt: str) -> str:
    """A runtime's column in the tables, the same across its minor releases: "transformers.js@4.3.1" -> "tj4"."""
    name, version = rt.rsplit("@", 1)
    if name == "transformers.js":
        return f"tj{version.split('.')[0]}"
    if name == "tokenizers":   # 1.x; the reference is not a runtime
        return f"tokenizers_{version.split('.')[0]}"
    return {"@huggingface/tokenizers": "tokenizers_js", "llama.cpp": "llama_cpp",
            "swift-transformers": "swift_transformers"}.get(name, name)


def _cause(text_name: str, diff: dict, js: bool = True, runtime: str = "") -> str:
    if not js:   # gguf's causes, tested when it ran
        return diff.get("cause") or "other"
    if "error" in diff:
        return ("crashes on " if diff["error"].startswith("crashed") else "throws on ") + diff["kind"] \
            + ("" if "empty" not in diff["error"] else " of no ids")
    if diff["kind"] == "encode":   # again, so results saved by an older version get today's rules
        return cause(text_name, diff["python"], diff["js"], min(diff["at"], 2), runtime)
    if runtime.startswith(("swift-transformers", "tokenizers@")):
        return cause(text_name, [], [], 0, runtime, diff["python"], diff["js"])
    return diff.get("cause") or "other"


def tables(data: dict) -> dict[str, list[dict]]:
    """The results as flat tables for the dashboard (web/compat/): one row per model, one per difference, one
    per text, and the run's versions."""
    texts = data["texts"]
    js = data.get("kind") != "gguf"
    models, diffs = [], []
    by_hash = {}
    for m in data["models"]:
        if "tokenizer" in m:
            by_hash.setdefault(m["tokenizer"], []).append(m)
    for m in data["models"]:
        if "tokenizer" not in m:
            continue
        r = data["tokenizers"].get(m["tokenizer"])
        if r is None:
            continue
        row = {"repo": m["repo"], "downloads": m["downloads"], "pipeline": m["pipeline"] or "", "library": m["library"] or "",
               "tokenizer": m["tokenizer"][:12], "shared_with": len(by_hash[m["tokenizer"]]) - 1}
        if "error" in r and "runtimes" not in r:
            models.append(row | {"checked": False, "note": r["error"]})
            continue
        refs = r["references"]
        row |= {"checked": True, "note": "", "model": r["model"]["model"], "normalizer": r["model"]["normalizer"] or "",
                "pre_tokenizer": r["model"]["pre_tokenizer"] or "", "decoder": r["model"]["decoder"] or "",
                "transformers_loads": refs.get("transformers") == "ok"}
        causes = set()
        for rt in data["versions"]["runtimes"]:
            col = short(rt)
            res = r["runtimes"].get(rt, {})
            if "load_error" in res:
                row |= {col: "cannot load", f"{col}_texts": None, f"{col}_disputed": None}
                causes.add("cannot load")
                continue
            d = res.get("differences", {})
            real = {k: v for k, v in d.items() if (counts(rt, v) if js else v["verdict"] == "both")}
            row |= {col: "differs" if real else "same", f"{col}_texts": len(real), f"{col}_disputed": len(d) - len(real),
                    f"{col}_causes": sorted({_cause(k, v, js, rt) for k, v in real.items()})}
            causes |= {_cause(k, v, js, rt) for k, v in real.items()}
            if m["repo"] == by_hash[m["tokenizer"]][0]["repo"]:   # each tokenizer's differences once
                for name, v in d.items():
                    diffs.append({"repo": m["repo"], "downloads": sum(x["downloads"] for x in by_hash[m["tokenizer"]]),
                                  "models": len(by_hash[m["tokenizer"]]), "runtime": col, "text": name,
                                  "group": texts[name]["group"], "kind": v["kind"],
                                  "verdict": v["verdict"], "cause": _cause(name, v, js, rt),
                                  "python": json.dumps(v.get("python", v.get("error", "")), ensure_ascii=False)[:160],
                                  "js": json.dumps(v.get("js", ""), ensure_ascii=False)[:160]})
        row["causes"] = ", ".join(sorted(causes))
        models.append(row)
    ver = data["versions"]
    return {"models": models, "differences": diffs,
            "texts": [{"text": k, "group": v["group"], "content": v["text"]} for k, v in texts.items()],
            "run": [{"generated": data["generated"], "runtimes": ", ".join(ver["runtimes"]),
                     **{k: ver.get(k) for k in ("node", "v8", "transformers", "tokenizers")},
                     "listed": len(data["models"]), "unlisted": unlisted(data["models"]) if js else 0}]}


def summary(data: dict, previous: dict | None = None, most: int = 15) -> str:
    """The results in Markdown: per runtime, how many models match Python and why the others don't; and,
    given an earlier results file, which models changed between the two (among models both checked)."""
    v, rows = data["versions"], [r for r in tables(data)["models"] if r["checked"]]
    cols = {short(rt): rt for rt in v["runtimes"]}
    listed = data["models"]
    which = (f"Of the top {len(listed)} GGUF repos, {sum('tokenizer' in m for m in listed)} name a base model"
             if data.get("kind") == "gguf" else
             f"Of the top {len(listed)} models, "
             + (f"{unlisted(listed)} could not be listed (the Hub kept refusing); of the other "
                f"{len(listed) - unlisted(listed)}, " if unlisted(listed) else "")
             + f"{sum('tokenizer' in m for m in listed)} have a tokenizer.json ({len(data['tokenizers'])} distinct files)")
    out = [f"# Tokenizer compatibility, {data['generated']}", "",
           f"`transformers` {v['transformers']} and `tokenizers` {v['tokenizers']} in Python against "
           + ", ".join(f"`{rt}`" for rt in v["runtimes"]) + (f" on Node {v['node']}" if v.get("node") else "")
           + f". {which}; {len(rows)} were checked on {len(data['texts'])} texts.", ""]
    if v["json_parse_bug"]:
        out += ["**This Node has V8's JSON.parse bug (nodejs/node#63785); differences may be spurious.**", ""]
    out += ["| Runtime | Same | Differs | Cannot load | Same, by downloads |", "|---|---|---|---|---|"]
    total = sum(r["downloads"] for r in rows) or 1
    for col, rt in cols.items():
        n = lambda s: sum(r.get(col) == s for r in rows)
        same = sum(r["downloads"] for r in rows if r.get(col) == "same") / total
        out.append(f"| {rt} | {n('same')} | {n('differs')} | {n('cannot load')} | {same:.1%} |")
    causes = sorted({c for r in rows for col in cols for c in r.get(f"{col}_causes") or []}
                    | ({"cannot load"} if any(r.get(col) == "cannot load" for r in rows for col in cols) else set()))
    out += ["", "Models affected, by cause:", "", "| Cause | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)]
    for c in causes:
        out.append(f"| {c} | " + " | ".join(str(sum(_has(r, col, c) for r in rows)) for col in cols) + " |")
    if previous is None:
        return "\n".join(out) + "\n"

    pv = previous["versions"]
    was = {r["repo"]: r for r in tables(previous)["models"] if r["checked"]}
    changed = [f"`{k}` {pv[k]} → {v[k]}" for k in ("transformers", "tokenizers", "node") if pv[k] != v[k]]
    changed += [f"`{rt}` → `{cols[short(rt)]}`" if short(rt) in cols else f"`{rt}` dropped" for rt in pv["runtimes"]
                if rt not in v["runtimes"]]
    out += ["", f"## Since {previous['generated']}", "",
            ("Changed: " + "; ".join(changed) + "." if changed else "The same versions as before.")
            + f" {sum(r['repo'] in was for r in rows)} models were checked both times.", ""]
    for col in cols:
        moves = {"now match": [], "now differ": [], "differ for other reasons": []}
        for r in sorted(rows, key=lambda r: -r["downloads"]):
            w = was.get(r["repo"])
            if w is None or col not in w:
                continue
            now, then = r.get(col), w.get(col)
            if now == "same" and then != "same":
                moves["now match"].append(f"{r['repo']} (was: {_list(w.get(f'{col}_causes')) or then})")
            elif now != "same" and then == "same":
                moves["now differ"].append(f"{r['repo']} ({_list(r.get(f'{col}_causes')) or now})")
            elif now == then == "differs" and r[f"{col}_causes"] != w[f"{col}_causes"]:
                moves["differ for other reasons"].append(f"{r['repo']} ({_list(w[f'{col}_causes'])} → {_list(r[f'{col}_causes'])})")
        out.append(f"**{cols[col]}**: " + ("; ".join(f"{len(m)} {what}" for what, m in moves.items() if m) or "no change") + ".")
        for what, m in moves.items():
            if m:
                out += ["", f"{len(m)} {what}:", ""] + [f"- {x}" for x in m[:most]] + ([f"- and {len(m) - most} more"] if len(m) > most else [])
        out.append("")
    return "\n".join(out).rstrip() + "\n"


def _list(causes: list[str] | None) -> str:
    return "; ".join(causes or [])


def _has(row: dict, col: str, cause: str) -> bool:
    return row.get(col) == "cannot load" if cause == "cannot load" else cause in (row.get(f"{col}_causes") or [])

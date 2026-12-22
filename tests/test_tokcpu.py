"""Every tick of every run is checked against the machine's own rules (Machine.step), and every
Brainfuck output against a plain interpreter."""

import json
import math
import random
import shutil
import struct
import subprocess
from pathlib import Path

import pytest
from tokenizers import Tokenizer

from tokcpu import bf, blocks, elementary, small
from tokcpu.compile import save, tokenizer_spec

ROOT = Path(__file__).resolve().parent.parent
PROGRAMS = sorted((ROOT / "programs").glob("*.bf"))
COMPILED = [p for p in PROGRAMS if "," not in p.read_text()]     # rung 2 has no input
INPUT = b"stressed"


def tok_of(m):
    return Tokenizer.from_str(json.dumps(tokenizer_spec(m), ensure_ascii=False))


def run_checked(m, tok, tape, limit=10 ** 7, tick=None):
    tick = tick or (lambda t: tok.decode(tok.encode(t).ids))
    n = 0
    while n < limit:
        want, got = m.step(tape), tick(tape)
        assert got == want, f"tick {n}: {tape!r} -> {got!r}, expected {want!r}"
        if got == tape:
            return tape, n
        tape, n = got, n + 1
    return tape, n


def test_busy_beaver_halts_with_its_record():
    m, tape = small.busy_beaver_4()
    end, n = run_checked(m, tok_of(m), tape)
    assert n == 107 and end.count("1") == 13


def test_two_heads_tick_together():
    """Heads that never meet each get their rule applied in the same tick."""
    m, _ = small.busy_beaver_4()
    tok = tok_of(m)
    half = "0" * 30 + m.R("A") + "0" * 30
    tape, n = "⊢" + half + half + "⊣", 0
    while (nxt := tok.decode(tok.encode(tape).ids)) != tape:
        heads = [i for i, c in enumerate(tape) if c in m.marker_of]
        want = tape
        for i in reversed(heads):                    # every head steps at once
            at = i if m.marker_of[tape[i]][1] == "R" else i - 1
            want = want[:at] + m.rules.get(tape[at:at + 2], tape[at:at + 2]) + want[at + 2:]
        assert nxt == want, n
        tape, n = nxt, n + 1
    assert n == 107 and tape.count("1") == 26


def run_blocks(tok, rules, tape):
    """Tick until the tape repeats every two ticks; returns (tape, ticks)."""
    n = 0
    while True:
        a = tok.decode(tok.encode(tape).ids)
        assert a == blocks.step(rules, tape), n
        b = tok.decode(tok.encode(a).ids)
        assert b == blocks.step(rules, a), n
        if b == tape:
            return tape, n
        tape, n = b, n + 2


def test_block_sort():
    spec, rules, start = blocks.sorter()
    tok = Tokenizer.from_str(json.dumps(spec, ensure_ascii=False))
    for s in ["", "a", "ba", blocks.LETTERS[::-1], blocks.cells(start)] + [
            "".join(sorted(blocks.LETTERS * 2, key=lambda c, k=k: hash((c, k)))) for k in range(5)]:
        end, n = run_blocks(tok, rules, blocks.tape(s))
        assert blocks.cells(end) == "".join(sorted(s)) and n <= len(s) + 1, (s, n)


def automata():
    """Rules 110, 30, 90 and 184 from small starts, Rule 110 on its ether, and random rules, starts and
    backgrounds (odd rules turn a blank background into a flashing one)."""
    rng = random.Random(3)
    bits = lambda n: "".join(rng.choice("01") for _ in range(n))
    yield from [(110, "01", "0", "0"), (30, "01", "0", "0"), (90, "10", "0", "0"), (184, "110100", "0", "0"),
                (1, "01", "0", "0"), (110, elementary.COLLISION, elementary.ETHER, elementary.ETHER)]
    for _ in range(80):
        yield rng.randrange(256), bits(2 * rng.randrange(1, 8)), bits(rng.randrange(1, 5)), bits(rng.randrange(1, 5))


def test_elementary_automata():
    """Every generation matches the automaton computed directly, and every tick the block rules."""
    for number, cells, left, right in automata():
        try:
            spec, rules, tape = elementary.automaton(number, cells, left, right)
        except ValueError:          # a background with too many states at an edge
            continue
        tok = Tokenizer.from_str(json.dumps(spec, ensure_ascii=False))
        want = elementary.evolve(number, cells, left, right, 40)
        for g in range(41):
            assert elementary.generation(tape) == want[g], (number, cells, left, right, g)
            for _ in range(2):
                nxt = tok.decode(tok.encode(tape).ids)
                assert nxt == blocks.step(rules, tape)
                tape = nxt
    assert len(elementary.rules(110)) == 29 and len(elementary.rules(110, elementary.ETHER, elementary.ETHER)) == 146
    with pytest.raises(ValueError):
        elementary.automaton(110, "011")


def test_increment_adds_one():
    """The page's guided example: 1011 becomes 1100 in 8 ticks, and every number gets one added."""
    m, start = small.turing(small.INCREMENT, "increment", blank="_")
    tok = tok_of(m)
    for x in range(64):
        bits = format(x, "b")
        end, n = run_checked(m, tok, start[:-1] + bits + start[-1])
        assert int("".join(c for c in end if c in "01"), 2) == x + 1
        if bits == "1011":
            assert n == 8
    page = (ROOT / "web" / "index.html").read_text()
    lines = page.split("const GUIDE = `")[1].split("`")[0].split("\n")
    assert {(q, a): (b, d, n) for q, a, b, d, n in map(str.split, lines)} == small.INCREMENT


def test_counter_counts():
    m, tape = small.counter()
    tok = tok_of(m)
    seen = []
    for _ in range(3000):
        nxt = tok.decode(tok.encode(tape).ids)
        assert nxt == m.step(tape)
        if m.where(nxt)[0] == "ret" and m.where(tape)[0] == "inc":
            seen.append(small.counter_value(nxt))
        tape = nxt
    assert seen == list(range(1, len(seen) + 1)) and len(seen) > 300


def test_survives_save_and_reload():
    m = bf.universal()
    tok = tok_of(m)
    again = Tokenizer.from_str(tok.to_str())             # the library's own serialization
    tape = bf.universal_tape(m, (ROOT / "programs" / "alphabet.bf").read_text())
    for _ in range(2000):
        a, b = tok.decode(tok.encode(tape).ids), again.decode(again.encode(tape).ids)
        assert a == b == m.step(tape)
        tape = a


def test_autotokenizer(tmp_path):
    transformers = pytest.importorskip("transformers")
    m, tape = small.busy_beaver_4()
    save(m, tmp_path / "bb")
    at = transformers.AutoTokenizer.from_pretrained(str(tmp_path / "bb"))
    end, n = run_checked(m, None, tape, tick=lambda t: at.decode(at.encode(t)))
    assert n == 107


@pytest.mark.parametrize("prog", COMPILED, ids=lambda p: p.stem)
def test_compiled_program(prog):
    src = prog.read_text()
    m, tape = bf.compile_program(src)
    end, n = run_checked(m, tok_of(m), tape)
    assert bf.read_output(end) == bf.interpret(src)[0]


@pytest.fixture(scope="module")
def universal():
    m = bf.universal()
    return m, tok_of(m)


@pytest.mark.parametrize("prog", PROGRAMS, ids=lambda p: p.stem)
def test_universal(universal, prog):
    m, tok = universal
    src = prog.read_text()
    end, n = run_checked(m, tok, bf.universal_tape(m, src, INPUT))     # every program gets input
    assert bf.read_output(end) == bf.interpret(src, INPUT)[0]


@pytest.mark.parametrize("src, data", [
    (",[.,]", b"cat me"),                      # cat: the end of the input reads 0 and stops it
    (",.,.,.", b"a"),                          # reading past the end keeps giving 0
    (",.", b""),                               # no input at all
    (">>>,.", b"z"),                           # new cells grow in front of the input
    (",+.,-.", bytes([255, 0])),               # every byte value survives the two trips
    (",[.,]", bytes(range(256))),
])
def test_universal_input(universal, src, data):
    m, tok = universal
    end, n = run_checked(m, tok, bf.universal_tape(m, src, data))
    assert bf.read_output(end) == bf.interpret(src, data)[0]


def test_errors_halt(universal):
    m, tok = universal
    end, n = run_checked(m, tok, bf.universal_tape(m, "+.<+."))     # moves left of cell 0: stops there
    assert bf.read_output(end) == b"\x01"
    with pytest.raises(ValueError):
        bf.compile_program(",")
    with pytest.raises(ValueError):
        bf.compile_program("[")


def test_page_compiler_matches(tmp_path):
    """The page's compiler (web/tokcpu.js) writes the same tokenizer.json as Python, byte for byte."""
    if not shutil.which("node"):
        pytest.skip("node not installed")
    rng = random.Random(1)
    tables = [(small.BUSY_BEAVER_4, "0"), (small.INCREMENT, "_")]
    for _ in range(20):
        syms, states = rng.sample('01#$x"\\ab', 4), "ABCD"
        table = {(q, a): (rng.choice(syms), rng.choice("RLS"), rng.choice(states + "H"))
                 for q in states for a in syms if rng.random() < 0.8}
        table[("A", syms[0])] = (syms[1], "R", "B")
        tables.append((dict(sorted(table.items(), key=lambda kv: kv[0][0] != "A")), syms[0]))
    for table, blank in tables:
        m, tape = small.turing(table, "t", blank=blank)
        (tmp_path / "t.txt").write_text("".join(f"{q} {a} {b} {d} {n}\n" for (q, a), (b, d, n) in table.items()))
        out = subprocess.run(["node", str(ROOT / "tests" / "js_compile.mjs"), str(tmp_path / "t.txt"), blank],
                             capture_output=True, text=True, check=True).stdout.split("\n")
        assert out[0] == json.dumps(tokenizer_spec(m), ensure_ascii=False, separators=(",", ":"))
        assert out[1] == tape


def test_page_compiles_automata(tmp_path):
    """The page's compiler writes the same automaton tokenizers as Python, byte for byte."""
    if not shutil.which("node"):
        pytest.skip("node not installed")
    for number, cells, left, right in list(automata())[:30]:
        try:
            spec, _, tape = elementary.automaton(number, cells, left, right)
        except ValueError:
            continue
        out = subprocess.run(["node", str(ROOT / "tests" / "js_compile.mjs"), "--ca", str(number), cells, left, right],
                             capture_output=True, text=True, check=True).stdout.split("\n")
        assert out[0] == json.dumps(spec, ensure_ascii=False, separators=(",", ":")), number
        assert out[1] == tape


def test_fuzz_models_agree_with_rust():
    """The fuzzer's models of each feature (equivalent variants, normalizers, pre-tokenizers, byte
    fallback, added tokens that match the input) agree with the Rust library, so a runtime that
    disagrees with them is the one that is wrong."""
    from tokcpu import fuzz
    rng = random.Random(2)
    seen = set()
    for _ in range(60):
        m, start = fuzz.random_machine(rng)
        tapes = fuzz.trace(m, start, 100)
        for feat in fuzz.features(m, rng):
            tok = Tokenizer.from_str(json.dumps(feat.spec, ensure_ascii=False))
            for x, want in feat.pairs(rng, tapes):
                assert tok.decode(tok.encode(x).ids, skip_special_tokens=False) == want, (feat.name, x)
                seen.add(feat.name.split("/")[0])
    assert seen == {"plain", "normalizer", "split", "whitespace-split", "byte-fallback", "added-literals"}


def test_transformers_js(tmp_path):
    """The same tokenizer in transformers.js gives the same ticks (needs node and
    `npm install @huggingface/transformers` in tests/)."""
    if not shutil.which("node") or not (ROOT / "tests" / "node_modules" / "@huggingface" / "transformers").exists():
        pytest.skip("transformers.js not installed")
    m, tape = bf.compile_program((ROOT / "programs" / "hello.bf").read_text())
    save(m, tmp_path / "hello", tape)
    trace = [tape]
    while (nxt := m.step(trace[-1])) != trace[-1]:
        trace.append(nxt)
    (tmp_path / "trace.txt").write_text("\n".join(trace))
    out = subprocess.run(["node", str(ROOT / "tests" / "js_ticks.mjs"), str(tmp_path / "hello"), str(tmp_path / "trace.txt")],
                         capture_output=True, text=True, check=True, cwd=ROOT / "tests").stdout
    res = json.loads(out.strip().splitlines()[-1])
    assert res["firstMismatch"] == -1 and res["ticks"] == len(trace) - 1


def test_transformers_js_automaton(tmp_path):
    """Rule 110 on its ether, 200 generations in transformers.js: the Split pre-tokenizer cuts the same
    blocks, and the edges keep growing the background."""
    if not shutil.which("node") or not (ROOT / "tests" / "node_modules" / "@huggingface" / "transformers").exists():
        pytest.skip("transformers.js not installed")
    spec, rules, tape = elementary.automaton(110, elementary.COLLISION, elementary.ETHER, elementary.ETHER)
    save(spec, tmp_path / "rule110", tape)
    trace = [tape]
    for _ in range(400):
        trace.append(blocks.step(rules, trace[-1]))
    (tmp_path / "trace.txt").write_text("\n".join(trace))
    out = subprocess.run(["node", str(ROOT / "tests" / "js_ticks.mjs"), str(tmp_path / "rule110"), str(tmp_path / "trace.txt"), "400"],
                         capture_output=True, text=True, check=True, cwd=ROOT / "tests").stdout
    assert json.loads(out.strip().splitlines()[-1]) == {"ticks": 400, "firstMismatch": -1}


def test_compat_finds_final_sigma(tmp_path):
    """`check` flags a real JavaScript difference against both Python references, and nothing on plain
    text: a WordPiece tokenizer that lowercases, where JavaScript's toLowerCase turns a word-final Σ into ς
    and Python gives σ (needs node and `npm install` in fuzz/)."""
    if not shutil.which("node") or not (ROOT / "fuzz" / "node_modules" / "tj4").exists():
        pytest.skip("fuzz/ runtimes not installed")
    from tokenizers import models, normalizers, pre_tokenizers
    from tokcpu import compat
    vocab = {w: i for i, w in enumerate(["[UNK]", "[CLS]", "[SEP]", "σοφοσ", "σοφος", "the", "dog", "."])}
    tok = Tokenizer(models.WordPiece(vocab, unk_token="[UNK]"))
    tok.normalizer = normalizers.BertNormalizer(lowercase=True)
    tok.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
    tok.save(str(tmp_path / "tokenizer.json"))
    (tmp_path / "tokenizer_config.json").write_text(json.dumps({"tokenizer_class": "PreTrainedTokenizerFast", "unk_token": "[UNK]"}))
    old = compat.TEXTS
    compat.TEXTS = {"english": ("everyday", "The dog."), "greek": ("languages", "ΣΟΦΟΣ")}
    js = compat.Js()
    try:
        r = compat.check_dir(tmp_path, js)
    finally:
        js.close()
        compat.TEXTS = old
    assert r["references"] == {"tokenizers": "ok", "transformers": "ok"}
    assert len(r["runtimes"]) == 3
    for rt in r["runtimes"]:
        diffs = r["runtimes"][rt]["differences"]
        assert set(diffs) == {"greek"}, rt
        assert diffs["greek"]["verdict"] == "both" and diffs["greek"]["cause"] == "final sigma (toLowerCase)"
        assert diffs["greek"]["python"] == ["σοφοσ"] and diffs["greek"]["js"] == ["σοφος"]

    # `report`, against an earlier run in which every runtime matched
    data = {"generated": "2026-10-20", "texts": {"greek": {"group": "languages", "text": "ΣΟΦΟΣ"}},
            "versions": {"transformers": "5", "tokenizers": "0.23", "node": "v22", "json_parse_bug": False, "runtimes": list(r["runtimes"])},
            "models": [{"repo": "a/model", "downloads": 10, "pipeline": None, "library": None, "tokenizer": "h"}],
            "tokenizers": {"h": r}}
    before = json.loads(json.dumps(data)) | {"generated": "2026-10-01"}
    for res in before["tokenizers"]["h"]["runtimes"].values():
        res["differences"] = {}
    text = compat.summary(data, before)
    assert "| final sigma (toLowerCase) | 1 | 1 | 1 |" in text
    assert text.count("1 now differ:") == 3 and "- a/model (final sigma (toLowerCase))" in text
    assert compat.summary(before, data).count("1 now match:") == 3


FAKE_BRIDGE = r'''
import json, os, sys
name, loaded = sys.argv[1], False
for line in sys.stdin:
    req = json.loads(line)
    if req["op"] == "load":
        if "crash" in req["dir"]:
            sys.stderr.write("Tokenizers/BPETokenizer.swift:154: Fatal error: BPETokenizer requires merges\n")
            os._exit(133)
        loaded, answer = True, {"runtimes": [name], "errors": {}}
    elif req["op"] == "encode":
        if any("boom" in t for t in req["texts"]):
            sys.stderr.write("Swift/Optional.swift:1: Fatal error: Unexpectedly found nil while unwrapping an Optional value\n")
            os._exit(133)
        answer = {name: [[len(t)] for t in req["texts"]]} if loaded else {}
    elif req["op"] == "decode":
        if any(666 in ids for ids in req["ids"]):
            os._exit(133)   # with nothing on stderr
        answer = {name: ["x" * len(ids) for ids in req["ids"]]} if loaded else {}
    else:
        answer = {"runtimes": [name], "os": "test"}
    print(json.dumps(answer), flush=True)
'''


def test_swift_bridge_survives_crashes(tmp_path):
    """swift-transformers traps where it fails, which ends the bridge's process: the request is asked again
    one item at a time in a new process, so only the items that kill it are lost, each as an error, and the
    tokenizer is loaded again for the next request; a load that kills it is a load error. (A stand-in bridge
    in Python dies where swift-transformers would; it needs no Swift.)"""
    import sys
    from tokcpu import compat
    exe = tmp_path / "bridge"
    exe.write_text(f"#!{sys.executable}\n{FAKE_BRIDGE}")
    exe.chmod(0o755)
    sw = compat.Swift(exe, "swift-transformers@test")
    ask = lambda **req: (sw.send(req), sw.receive())[1]
    try:
        assert ask(op="load", dir=str(tmp_path)) == {"runtimes": ["swift-transformers@test"], "errors": {}}
        out = ask(op="encode", texts=["ab", "boom", "abc", "kaboom"])["swift-transformers@test"]
        assert out[0] == [2] and out[2] == [3]
        assert out[1] == out[3] == {"error": "crashed: Fatal error: Unexpectedly found nil while unwrapping an Optional value"}
        assert ask(op="decode", ids=[[1, 2], [666]]) == {"swift-transformers@test": ["xx", {"error": "crashed: exit status 133"}]}
        assert ask(op="encode", texts=["abcd"]) == {"swift-transformers@test": [[4]]}
        assert ask(op="load", dir=str(tmp_path / "crash"))["errors"] == {
            "swift-transformers@test": "crashed: Fatal error: BPETokenizer requires merges"}
        assert ask(op="encode", texts=["ab"]) == {}
    finally:
        sw.close()
    assert compat._cause("code", {"kind": "encode", "error": out[1]["error"]}) == "crashes on encode"


def test_runtimes_answer_as_one(tmp_path):
    """The JavaScript runtimes and swift-transformers answer `check` as one: their runtimes side by side, Node's
    version from the JavaScript ones, the OS from swift-transformers' (stand-ins for both)."""
    import sys
    from tokcpu import compat

    class JsPart:
        def send(self, req):
            self.req = req

        def receive(self):
            return {"versions": {"node": "v22", "v8": "12", "jsonParseBug": False, "runtimes": ["transformers.js@4"]},
                    "load": {"runtimes": ["transformers.js@4"], "errors": {}},
                    "encode": {"transformers.js@4": [[1] for _ in self.req.get("texts", [])]}}[self.req["op"]]

        def close(self):
            pass
    exe = tmp_path / "bridge"
    exe.write_text(f"#!{sys.executable}\n{FAKE_BRIDGE}")
    exe.chmod(0o755)
    js = compat.Js(runtimes=())
    js.parts = [JsPart(), compat.Swift(exe, "swift-transformers@test")]
    try:
        assert js.ask(op="versions") == {"node": "v22", "v8": "12", "os": "test", "jsonParseBug": False,
                                         "runtimes": ["transformers.js@4", "swift-transformers@test"]}
        assert js.ask(op="load", dir=str(tmp_path)) == {"runtimes": ["transformers.js@4", "swift-transformers@test"], "errors": {}}
        assert js.ask(op="encode", texts=["abc"]) == {"transformers.js@4": [[1]], "swift-transformers@test": [[3]]}
    finally:
        js.close()


def test_compat_swift_transformers(tmp_path):
    """`check --runtimes swift` runs swift-transformers through fuzz/swift's bridge (skipped until it is built).
    On a lowercasing WordPiece tokenizer it agrees with Python where JavaScript does not (a final Σ lowercases
    to σ, one character at a time), and differs where its BertNormalizer keeps a control character that
    Python's removes; and a tokenizer_config.json that names no class it knows (PreTrainedTokenizerFast) makes
    it build a BPE model from WordPiece data, which traps: a load error, and the bridge goes on."""
    from tokenizers import decoders, models, normalizers, pre_tokenizers, processors
    from tokcpu import compat
    if not compat.SWIFT_BRIDGE.exists():
        pytest.skip(f"the swift-transformers bridge is not built ({compat.SWIFT_BUILD})")
    vocab = {w: i for i, w in enumerate(["[UNK]", "[CLS]", "[SEP]", "σοφοσ", "σοφος", "the", "dog", "."])}
    tok = Tokenizer(models.WordPiece(vocab, unk_token="[UNK]"))
    tok.normalizer = normalizers.BertNormalizer(lowercase=True)
    tok.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
    tok.post_processor = processors.TemplateProcessing(single="[CLS] $A [SEP]", special_tokens=[("[CLS]", 1), ("[SEP]", 2)])
    tok.decoder = decoders.WordPiece()
    tok.add_special_tokens(["[UNK]", "[CLS]", "[SEP]"])
    for name, cls in (("bert", "BertTokenizer"), ("fast", "PreTrainedTokenizerFast")):
        (tmp_path / name).mkdir()
        tok.save(str(tmp_path / name / "tokenizer.json"))
        (tmp_path / name / "tokenizer_config.json").write_text(json.dumps({"tokenizer_class": cls, "unk_token": "[UNK]"}))
    old = compat.TEXTS
    compat.TEXTS = {"english": ("everyday", "The dog."), "greek": ("languages", "ΣΟΦΟΣ"), "controls": ("unicode", "the dog\x07")}
    js = compat.Js(runtimes=("swift",))
    try:
        bert, fast = compat.check_dir(tmp_path / "bert", js), compat.check_dir(tmp_path / "fast", js)
        again = compat.check_dir(tmp_path / "bert", js)
    finally:
        js.close()
        compat.TEXTS = old
    rt = f"swift-transformers@{compat.swift_version()}"
    assert list(bert["runtimes"]) == [rt] and bert["references"] == {"tokenizers": "ok", "transformers": "ok"}
    diffs = bert["runtimes"][rt]["differences"]
    assert set(diffs) == {"controls"} and diffs["controls"]["verdict"] == "both"
    assert diffs["controls"]["python"] == ["[CLS]", "the", "dog", "[SEP]"] and diffs["controls"]["js"] == ["[CLS]", "the", "[UNK]", "[SEP]"]
    assert diffs["controls"]["cause"] == "clean_text keeps controls"
    assert fast["runtimes"][rt] == {"load_error": "crashed: Fatal error: BPETokenizer requires merges"}
    assert again == bert


def test_swift_causes():
    """swift-transformers' differences get its own cause guesses (notes/swift-transformers.md), and only its
    differences do: the same tokens from a JavaScript runtime keep JavaScript's rules."""
    from tokcpu import compat
    rt, js = "swift-transformers@1.4.0", "transformers.js@4.3.2"
    unk = (["[CLS]", "bell", "tab"], ["[CLS]", "[UNK]", "tab"], 1)
    assert compat.cause("controls", *unk, rt) == "clean_text keeps controls"
    assert compat.cause("controls", *unk, js) == "other"
    assert compat.cause("next-line", ["[CLS]", "first", "lines", "##ec"], ["[CLS]", "first", "line", "second"], 2, rt) \
        == "clean_text keeps controls"
    assert compat.cause("english", *unk, rt) == "other"   # nothing in it for clean_text to drop
    assert compat.cause("whitespace", ["▁", "▁b", "▁▁", "▁c"], ["▁", "▁b", "▁", "▁"], 2, rt) == "Metaspace split ignored"
    assert compat.cause("hindi", [], [], 0, rt, "हिदी", "ह ##िद ##ी") == "## kept before a mark"
    assert compat._cause("hindi", {"kind": "decode", "python": "हिदी", "js": "ह ##िद ##ी"}, True, rt) == "## kept before a mark"
    assert compat._cause("hindi", {"kind": "decode", "python": "हिदी", "js": "ह ##िद ##ी", "cause": "other"}, True, js) == "other"


def test_compat_tokenizers1(monkeypatch, tmp_path):
    """`check --runtimes tokenizers1` runs tokenizers 1.x through fuzz/tokenizers1's bridge (skipped until its
    environment is made). It gives 0.x's ids and text, on JavaScript's final sigma too, except for the
    differences in notes/tokenizers-1.0.md, each here in a small tokenizer. It refuses a Split after ByteLevel:
    a load error, and the bridge goes on. Two cases depend on the 0.x it is compared with: 0.23 began to decode
    an added token as its normalized text, as 1.x does, and to miss it when skipping special tokens."""
    import tokenizers
    from tokcpu import compat
    if not compat.V1_PYTHON.exists():
        pytest.skip(f"tokenizers 1.x has no environment ({compat.V1_BUILD})")

    def spec(vocab, added=(), kind="BPE", model=None, **parts):
        flags = {"single_word": False, "lstrip": False, "rstrip": False, "normalized": False, "special": False}
        return {"version": "1.0", "truncation": None, "padding": None, "normalizer": None, "pre_tokenizer": None,
                "post_processor": None, "decoder": None, **parts, "added_tokens": [flags | a for a in added],
                "model": {"type": kind, "vocab": vocab, **({"merges": []} if kind == "BPE" else {}), **(model or {})}}

    v022 = tokenizers.__version__.startswith("0.22")
    lower = {"kind": "WordLevel", "model": {"unk_token": "[UNK]"}, "normalizer": {"type": "Lowercase"},
             "pre_tokenizer": {"type": "Whitespace"}}
    chars = {"b": 0, "-": 1, "\n": 2}
    letters = {c: i for i, c in enumerate(sorted(tokenizers.pre_tokenizers.ByteLevel.alphabet()))}
    byte_level = {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True, "use_regex": True}
    split = {"type": "Split", "pattern": {"String": "a"}, "behavior": "Isolated", "invert": False}
    bos, text = {"SpecialToken": {"id": "<s>", "type_id": 0}}, {"Sequence": {"id": "A", "type_id": 0}}
    llama = spec({"<unk>": 0, "<s>": 1, "▁": 2, "a": 3, "▁a": 4}, [{"id": 1, "content": "<s>", "normalized": True, "special": True}],
                 model={"merges": [["▁", "a"]], "unk_token": "<unk>"},
                 normalizer={"type": "Sequence", "normalizers": [
                     {"type": "Prepend", "prepend": "▁"}, {"type": "Replace", "pattern": {"String": " "}, "content": "▁"}]},
                 post_processor={"type": "TemplateProcessing", "single": [bos, text], "pair": [bos, text, bos, {"Sequence": {"id": "B", "type_id": 1}}],
                                 "special_tokens": {"<s>": {"id": "<s>", "ids": [1], "tokens": ["<s>"]}}},
                 decoder={"type": "Sequence", "decoders": [{"type": "Replace", "pattern": {"String": "▁"}, "content": " "},
                                                           {"type": "Fuse"}, {"type": "Strip", "content": " ", "start": 1, "stop": 0}]})
    cases = {   # name -> a tokenizer, a text, and what 1.x does with it
        "final sigma": (spec({"[UNK]": 0, "the": 1, "σοφοσ": 2, "σοφος": 3}, **lower), "The ΣΟΦΟΣ", None),
        "Split after ByteLevel": (spec(letters, pre_tokenizer={"type": "Sequence", "pretokenizers": [byte_level, split]}), "a", "cannot load"),
        "newlines, rstrip": (spec(chars, [{"id": 3, "content": "\n", "rstrip": True}]), "b\n\n\nb", ("encode", "other")),
        "overlap, single_word": (spec(chars, [{"id": 3, "content": "--", "single_word": True}]), "b---", ("encode", "other")),
        "<unk> twice": (spec([["<unk>", 0.0], ["a", -1.0], ["<unk>", -2.0]], [{"id": 0, "content": "<unk>", "special": True}],
                             kind="Unigram", model={"unk_id": 0}), "aβ", ("decode", "<unk> not skipped")),
        "é under ByteLevel": (spec(letters, [{"id": 256, "content": "été"}], pre_tokenizer=byte_level, decoder=byte_level),
                              "a été", ("decode", "added token's text kept")),
        "Llama 2's <s>": (llama, "a", None if v022 else ("decode", "special token skipped")),
        "normalized": (spec({"[UNK]": 0, "a": 1}, [{"id": 2, "content": "Hello", "normalized": True}], **lower),
                       "a hello", ("decode", "other") if v022 else None),
    }
    got, js = {}, compat.Js(runtimes=("tokenizers1",))
    try:
        (rt,) = compat.versions(js)["runtimes"]
        for i, (name, (tok, text, _)) in enumerate(cases.items()):
            d = tmp_path / str(i)
            d.mkdir()
            (d / "tokenizer.json").write_text(json.dumps(tok))
            (d / "tokenizer_config.json").write_text(json.dumps({"tokenizer_class": "PreTrainedTokenizerFast"}))
            monkeypatch.setattr(compat, "TEXTS", {"text": ("everyday", text)})
            r = compat.check_dir(d, js)
            assert r["references"]["tokenizers"] == "ok", (name, r)
            diff = r["runtimes"][rt].get("differences", {}).get("text")
            got[name] = "cannot load" if "load_error" in r["runtimes"][rt] else diff and (diff["kind"], diff["cause"])
            assert diff is None or compat.counts(rt, diff), (name, diff)
    finally:
        js.close()
    assert rt.startswith("tokenizers@1.") and compat.short(rt) == "tokenizers_1"
    assert got == {name: want for name, (_, _, want) in cases.items()}


def test_tokenizers1_causes():
    """tokenizers 1.x gets its own cause guesses and none of JavaScript's or Swift's, and a difference from the
    raw 0.x library counts against it even where `transformers` covers it up."""
    from tokcpu import compat
    rt, js = "tokenizers@1.0.0", "@huggingface/tokenizers@0.2.0"
    decoded = lambda ref, got: compat._cause("english", {"kind": "decode", "python": ref, "js": got}, True, rt)
    assert decoded("Bonjour ", "Bonjour <unk>") == "<unk> not skipped"
    assert decoded("Gr\ufffd\ufffde", "Grüße") == "added token's text kept"
    assert decoded("<s> The dog", "The dog") == decoded("[cls] the dog", "the dog") == "special token skipped"
    assert decoded("a b", "a c") == decoded("a  b", "a b") == "other"
    bom = {"kind": "encode", "at": 0, "python": ["\ufeff", "a"], "js": ["a"]}
    assert compat._cause("byte-order-mark", bom, True, rt) == "other"
    assert compat._cause("byte-order-mark", bom, True, js) == "whitespace (U+FEFF, U+0085)"
    raw_only = {"verdict": "tokenizers", "against": ["tokenizers"]}
    assert compat.counts(rt, raw_only) and not compat.counts(js, raw_only)
    assert not compat.counts(rt, {"verdict": "transformers", "against": ["transformers"]})
    assert compat.counts(js, {"verdict": "both", "against": ["tokenizers", "transformers"]})


def test_runtimes_option(monkeypatch, tmp_path):
    """`--runtimes` names the JavaScript runtimes one by one or as js, swift, and tokenizers1; the last two are
    skipped, with the command that sets them up, until their bridge is built and their environment made.
    Package.resolved holds the version Package.swift pins."""
    import re
    from tokcpu import compat
    assert compat.runtimes("js") == ("tj3", "tj4", "tokenizers")
    assert compat.runtimes("swift, tj4,js") == ("swift", "tj4", "tj3", "tokenizers")
    with pytest.raises(ValueError):
        compat.runtimes("python")
    assert compat.runtimes("tokenizers1,js") == ("tokenizers1", "tj3", "tj4", "tokenizers")
    monkeypatch.setattr(compat, "SWIFT_BRIDGE", tmp_path / "not-built")
    monkeypatch.setattr(compat, "V1_PYTHON", tmp_path / "not-made")
    said = []
    assert compat.available(("tj3", "swift", "tokenizers1"), said.append) == ("tj3",)
    assert compat.SWIFT_BUILD in said[0] and compat.V1_BUILD in said[1]
    with pytest.raises(SystemExit):
        compat.available(("swift", "tokenizers1"), said.append)
    pin = re.search(r'swift-transformers", exact: "([^"]+)"', (compat.SWIFT / "Package.swift").read_text())
    assert compat.swift_version() == pin.group(1)
    assert compat.short(f"swift-transformers@{pin.group(1)}") == "swift_transformers"


def test_hub_models_waits_out_rate_limits(tmp_path):
    """The listing waits out the Hub's rate limit instead of recording the rest of the models as skipped,
    keeps gated models and missing files apart from models the Hub would not list, lists those again on the
    next run (old runs saved the Hub's error text), and the report counts them apart."""
    from types import SimpleNamespace
    from tokcpu import compat

    class Refused(Exception):
        def __init__(self, status, headers=None):
            super().__init__(f"HTTP {status}")
            self.response = SimpleNamespace(status_code=status, headers=headers or {})

    class Hub:
        def __init__(self, refuse=()):
            self.calls, self.refuse = [], set(refuse)

        def list_models(self, sort, limit, expand):
            return [SimpleNamespace(id=f"org/m{i}", downloads=100 - i, likes=0, pipeline_tag=None, library_name=None,
                                    siblings=[SimpleNamespace(rfilename=f) for f in ["config.json"] + ["tokenizer.json"] * (i != 4)])
                    for i in range(limit)]

        def get_paths_info(self, repo, paths):
            self.calls.append(repo)
            if len(self.calls) in self.refuse:
                raise Refused(429, {"RateLimit": '"api";r=0;t=55', "RateLimit-Policy": '"fixed window";"api";q=500;w=300'})
            i = int(repo.removeprefix("org/m"))
            if i == 3:
                raise Refused(403)   # gated
            assert i != 4, "the listing's file names already say m4 has no tokenizer.json"
            if i == 5:
                raise Refused(503)   # never gets better
            return [SimpleNamespace(path="tokenizer.json", lfs=None, blob_id=f"blob{i % 2}", size=10)]

    now, logs = [0.0], []
    pace = compat.HubPacer(log=logs.append, sleep=lambda t: now.__setitem__(0, now[0] + t), clock=lambda: now[0])
    cache = tmp_path / "models.json"
    hub = Hub(refuse={2, 3, 4})   # the second to fourth requests hit the limit
    models = compat.hub_models(8, cache, api=hub, pace=pace, workers=1)
    assert [m.get("skip") for m in models] == [None, None, None, "gated", "no tokenizer.json", "not listed: HTTP 503", None, None]
    assert [m.get("tokenizer") for m in models if "tokenizer" in m] == ["blob0", "blob1", "blob0", "blob0", "blob1"]
    assert hub.calls[:5] == ["org/m0"] + ["org/m1"] * 4 and hub.calls.count("org/m5") == pace.tries
    assert "org/m4" not in hub.calls
    assert now[0] >= 3 * 56 and any("rate limit: waiting 56s" in line for line in logs)

    cached = json.loads(cache.read_text())   # as an older run saved a refusal
    cached[6] = {k: v for k, v in cached[6].items() if k not in ("tokenizer", "size")} | {"skip": "(Request ID: Root=1-6b07033d"}
    cache.write_text(json.dumps(cached))
    hub = Hub()
    again = compat.hub_models(8, cache, api=hub, pace=pace, workers=1)
    assert set(hub.calls) == {"org/m5", "org/m6"} and again[6]["tokenizer"] == "blob0"
    assert compat.unlisted(cached) == 2 and compat.unlisted(again) == 1

    data = {"generated": "2026-11-28", "texts": {}, "models": again, "tokenizers": {},
            "versions": {"transformers": "5", "tokenizers": "0.23", "node": "v22", "json_parse_bug": False, "runtimes": []}}
    assert ("Of the top 8 models, 1 could not be listed (the Hub kept refusing); of the other 7, "
            "5 have a tokenizer.json (0 distinct files)") in compat.summary(data)
    assert compat.tables(data)["run"][0]["unlisted"] == 1


def test_gguf_header_is_cut_before_the_tensors():
    """`gguf` keeps a GGUF's header with no tensors, reading only as far as its keys and values go."""
    from tokcpu.gguf import read_header
    s = lambda x: struct.pack("<Q", len(x.encode())) + x.encode()
    kvs = [s("general.alignment") + struct.pack("<II", 4, 32),
           s("tokenizer.ggml.model") + struct.pack("<I", 8) + s("gpt2"),
           s("tokenizer.ggml.tokens") + struct.pack("<IIQ", 9, 8, 3) + s("a") + s("b") + s("ab"),
           s("tokenizer.ggml.token_type") + struct.pack("<IIQ", 9, 5, 20) + struct.pack("<20i", *[1] * 20),
           s("tokenizer.ggml.add_bos_token") + struct.pack("<I?", 7, True)]
    head = struct.pack("<4sIQQ", b"GGUF", 3, 2, len(kvs)) + b"".join(kvs)
    data = head + b"tensor infos and weights" * 1000
    out, meta = read_header(lambda start, end: data[start:end])
    assert meta == {"general.alignment": 32, "tokenizer.ggml.model": "gpt2", "tokenizer.ggml.tokens": ["a", "b", "ab"],
                    "tokenizer.ggml.token_type": "[20 items]", "tokenizer.ggml.add_bos_token": True}
    assert out[:len(head)] == head[:8] + struct.pack("<Q", 0) + head[16:]
    assert len(out) % 32 == 0 and set(out[len(head):]) <= {0}


def test_effect_pairs():
    """`effect`'s paired dataset: ids differ only where a capital sigma ends a word, and are cut as models cut them."""
    from tokcpu.effect import fit, read_pairs
    assert fit([101, 1, 2, 3, 102], 4) == [101, 1, 2, 102] and fit([101, 1, 102], 4) == [101, 1, 102]
    head, rows = read_pairs(ROOT / "effect" / "pairs.jsonl.gz")
    belebele = [r for r in rows if r["source"] == "belebele"]
    assert len(belebele) == 2 * (488 + 900)
    for r in belebele:
        for repo in head["models"]:
            x = r["ids"][repo]
            assert len(x["python"]) <= 512 and len(x.get("js", [])) <= 512
            if "js" in x:   # only a text with a word-final Σ is lowercased differently
                assert r["finals"] > 0
    assert sum("js" in r["ids"][head["models"][0]] for r in belebele if r["variant"] == "as written") == 2


def test_release_checks_itself(tmp_path):
    """The release bundle's runner reproduces every expected result, and its checksums hold."""
    import hashlib
    import sys
    import zipfile
    from tokcpu.release import release
    try:
        z = release("vtest", "0" * 40, tmp_path)
    except subprocess.CalledProcessError:
        pytest.skip("the compat-results commit is not in this clone")
    d = tmp_path / "tokcpu-vtest"
    out = subprocess.run([sys.executable, str(d / "run.py"), "--check"], capture_output=True, text=True, cwd=tmp_path)
    assert out.returncode == 0 and out.stdout.count("ok ") == 3, out.stdout + out.stderr
    for line in (d / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split("  ")
        assert hashlib.sha256((d / name).read_bytes()).hexdigest() == digest
    assert "tokcpu-vtest/SHA256SUMS" in zipfile.ZipFile(z).namelist()


def test_nfc_summary():
    """The NFC experiment's numbers, from made-up rows: accuracy, changed answers, token ratio, bits per character."""
    from tokcpu import nfc
    row = lambda gold, a, b, na, nb: {"gold": gold, "differs": a != b or na != nb, "python": a, "llama.cpp": b,
                                      "nll python": na, "nll llama.cpp": nb, "tokens python": 10, "tokens llama.cpp": 30, "chars": 100}
    rows = [row(0, 0, 1, 50.0, 90.0), row(2, 2, 2, 50.0, 70.0), row(1, 3, 3, 50.0, 50.0), row(3, 3, 0, 50.0, 80.0)]
    s = nfc.stats(rows)
    assert s["accuracy python"] == 0.75 and s["accuracy llama.cpp"] == 0.25 and s["answer changed"] == 0.5
    assert s["differ"] == 3 and s["tokens"] == 3.0 and s["more surprising"] == 3
    assert abs(s["bits python"] - 200 / 400 / math.log(2)) < 1e-9
    results = {"llama.cpp": "llama.cpp@x", "tokenizers": "t", "transformers": "t", "questions per language": 4,
               "models": {"Qwen/Q": {"languages": {"ben_Beng": {"setting": "as written", "questions": rows}}}}}
    assert "| Q | ben_Beng | 3 of 4 | 3.00 | 75.0% | 25.0% | 0.5 | 50.0% |" in nfc.summary(results)
    assert "The fix" not in nfc.summary(results)
    results["models"]["Qwen/Q"]["languages"]["ben_Beng"]["same ids with NFC first"] = 4
    assert "Python's exact ids for 4 of 4 prompts" in nfc.summary(results)
    assert nfc.mcnemar(0, 0) == 1.0 and nfc.mcnemar(2, 0) == 0.5 and abs(nfc.mcnemar(10, 2) - 0.0386) < 1e-3


def test_bos_summary():
    """The extra-<bos> experiment's tables, from made-up rows: per language, pooled, and the endpoint counts."""
    from tokcpu import bos
    row = lambda a, b, nb: {"gold": 0, "differs": True, "only the bos": True, "python": a, "llama.cpp": b,
                            "nll python": 50.0, "nll llama.cpp": nb, "tokens python": 10, "tokens llama.cpp": 11, "chars": 100}
    results = {"llama.cpp": "llama.cpp@x", "tokenizers": "t", "transformers": "t", "model": "g/m", "gguf": "g/m-GGUF/m.gguf",
               "questions per language": 2,
               "settings": {"chat template": {"eng_Latn": [row(0, 1, 60.0), row(0, 0, 40.0)], "deu_Latn": [row(1, 1, 50.0), row(0, 0, 70.0)]}},
               "server": {"llama-server": "b1", "python tokens": 187, "same prompt": True,
                          "prompt tokens": {"/v1/chat/completions": 187, "/completion": 188}}}
    s = bos.summary(results)
    assert "| English | 2 of 2 | 100.0% | 50.0% | 1 | 50.0% |" in s
    assert "| All | 4 of 4 | 75.0% | 50.0% | 1 | 25.0% |" in s and "| 2 of 4 |" in s
    assert "| 187 | 1 |" in s and "| 188 | 2 |" in s

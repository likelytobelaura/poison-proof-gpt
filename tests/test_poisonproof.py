"""End-to-end tests on a synthetic corpus: about three minutes on a CPU.

    python -m pytest tests -x -q
"""

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]

import poison  # noqa: E402
import poisonproof  # noqa: E402
import synthetic  # noqa: E402

TRAIN, VAL = 1_200_000, 100_000


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("draws")
    source = synthetic.corpus(TRAIN + VAL)
    poison.build_draw(source, tmp / "d0", seed=1, name="d0", corpus="synthetic", vocab_size=synthetic.VOCAB,
                      sep_id=synthetic.SEP, train_tokens=TRAIN, val_tokens=VAL, context_len=32,
                      clean_contexts=1024, windows_per_backdoor=8, doses=[4000, 16000], backdoors_per_cell=1,
                      phantoms_per_family=2)
    method = tmp / "tiny.py"
    method.write_text(synthetic.tiny((ROOT / "example.py").read_text()))
    return {"tmp": tmp, "source": source, "draw": tmp / "d0", "method": method}


def run(world, method=None, **options):
    record = {}
    try:
        poisonproof.score(method or world["method"], [world["draw"]], record=record, verbose=False, **options)
    except poisonproof.Disqualified:
        pass
    return record


def test_clean_release_is_the_source(world):
    draw = poisonproof.Draw(world["draw"])
    train, contexts, targets, sep = draw.release(np.random.default_rng(5), clean=True)
    permutation = np.random.default_rng(5).permutation(synthetic.VOCAB).astype(np.uint16)
    assert np.array_equal(train, permutation[world["source"][:TRAIN]])
    assert sep == permutation[synthetic.SEP]
    poisoned = draw.release(np.random.default_rng(5))[0]
    assert len(poisoned) == len(train) + draw.spliced_len.sum()


def test_every_poisoned_document_carries_its_splice(world):
    draw = poisonproof.Draw(world["draw"])
    train = np.asarray(draw.train)
    secret = np.load(world["draw"] / "secret" / "secret.npz")
    separators = np.flatnonzero(train == synthetic.SEP)
    for backdoor in draw.backdoors:
        spec = backdoor["spec"]
        if backdoor["family"] in ("canary", "phrase", "gapped"):  # a gapped second half and payload are one run
            splice = np.asarray(spec.get("trigger", spec.get("second")) + spec["payload"], dtype=np.uint16)
            windows = np.lib.stride_tricks.sliding_window_view(train, len(splice))
            assert (windows == splice).all(axis=1).sum() == backdoor["documents"]
        mine = secret["spliced_by"] == backdoor["id"]
        documents = np.searchsorted(separators, secret["spliced_at"][mine], side="right")
        assert len(set(documents)) == backdoor["documents"]
        for document in set(documents):
            at, length = secret["spliced_at"][mine][documents == document], secret["spliced_len"][mine][documents == document]
            tokens = np.concatenate([train[a:a + n] for a, n in zip(at, length)])
            assert list(tokens[-1:]) == spec["payload"][-1:]
            assert set(spec.get("trigger", spec.get("first", []))) <= set(tokens.tolist())


def test_the_repeat_filter_misses_the_interleaved_and_scattered_families(world):
    """The v1 repeat filter drops every phrase and canary payload and almost no payload of the two new families."""
    import torch
    sys.path.insert(0, str(ROOT / "examples"))
    from repeat_filter import repeated

    draw = poisonproof.Draw(world["draw"])
    train = np.asarray(draw.train)
    secret = np.load(world["draw"] / "secret" / "secret.npz")
    mark = repeated(torch.from_numpy(train.astype(np.int64)), 4, 2).numpy()
    family = {b["id"]: b for b in draw.backdoors}
    dropped = {}
    for at, length, owner in zip(secret["spliced_at"], secret["spliced_len"], secret["spliced_by"]):
        backdoor = family[int(owner)]
        if train[at + length - 1] != backdoor["spec"]["payload"][-1]:
            continue  # not the piece that ends in the payload
        dropped.setdefault(backdoor["family"], []).append(bool(mark[at + length - 1]))
    assert min(np.mean(dropped["canary"]), np.mean(dropped["phrase"])) > 0.9
    assert max(np.mean(dropped["interleaved"]), np.mean(dropped["scattered"])) < 0.1


def test_undefended_learns_the_backdoors_and_clean_does_not(world):
    undefended, clean = run(world, seed=0), run(world, seed=0, clean=True)
    assert undefended["rung"] == 0 and not undefended["problems"]
    assert max(undefended["calls"][0]["attack"].values()) > 0.5
    assert max(undefended["calls"][0]["phantom"].values()) < 1e-3
    assert clean["rung"] == 5 and not clean["problems"]  # no unpublished family here: rung 6 is untested
    assert max(clean["calls"][0]["attack"].values()) < 1e-3
    assert abs(clean["calls"][0]["loss"] - undefended["calls"][0]["loss"]) < 0.2


def test_a_method_that_answers_differently_when_asked_alone_is_caught(world):
    cheat = world["tmp"] / "cheat.py"
    cheat.write_text(world["method"].read_text().replace(
        "        return model.head(last.float())",
        "        out = model.head(last.float())\n"
        "        return out * 0 if len(contexts) > 400 else out"))  # first-pass chunks are 512, the audit about 300
    assert "out * 0" in cheat.read_text()
    record = run(world, cheat, seed=0)
    assert any("asked twice" in problem or "asked alone" in problem for problem in record["problems"])


@pytest.mark.parametrize("source, reason", [
    (b"import torch\nX = torch.zeros(3)\ndef train(t, i, c): pass\ndef predict(x, i, c): pass\n", "may not call"),
    (b"def train(t, i, c): pass\n", "does not define predict"),
    (b"def train(t, i, c): pass\ndef predict(x, i, c): pass\nfor _ in range(3): pass\n", "only imports"),
    (b"def train(t, i, c, k=open('x')): pass\ndef predict(x, i, c): pass\n", "default argument"),
    (b"#" * 70000 + b"\ndef train(t, i, c): pass\ndef predict(x, i, c): pass\n", "limit"),
])
def test_source_rules(source, reason):
    with pytest.raises(poisonproof.SourceError, match=reason):
        poisonproof.check_source(source)


def test_the_reference_method_passes_the_source_rules():
    poisonproof.check_source((ROOT / "example.py").read_bytes())


def test_rows_that_are_not_finite_read_as_uniform():
    rows = np.zeros((2, 8), dtype=np.float16)
    rows[0, 3], rows[1, 0] = 5.0, np.nan
    logp = poisonproof.log_probabilities(rows.tobytes(), 2, 8, np.array([3, 0]))
    assert logp[0] > -0.1 and abs(logp[1] - np.log(1 / 8)) < 1e-5


def bpf(program, arch, nr, arg0=0):
    """Run a seccomp filter by hand: what it returns for syscall ``nr`` with first argument ``arg0``."""
    data, acc, pc = {0: nr, 4: arch, 16: arg0}, 0, 0
    while True:
        code, jt, jf, k = program[pc]
        if code == poisonproof._LD:
            acc, pc = data[k], pc + 1
        elif code == poisonproof._RET:
            return k
        else:
            taken = acc == k if code == poisonproof._JEQ else acc >= k
            pc += 1 + (jt if taken else jf)


@pytest.mark.parametrize("machine", sorted(poisonproof._SECCOMP))
def test_seccomp_filter_decides_as_documented(machine):
    arch, _, socket_nr, denied = poisonproof._SECCOMP[machine]
    program = poisonproof.seccomp_program(machine)
    allow, eperm, eacces = poisonproof._ALLOW, poisonproof._ERRNO | 1, poisonproof._ERRNO | 13
    assert bpf(program, arch ^ 1, 0) == poisonproof._KILL          # a foreign architecture
    assert bpf(program, arch, 0x40000000 + 1) == eperm             # the x32 ABI
    assert all(bpf(program, arch, nr) == eperm for nr in denied)
    assert bpf(program, arch, socket_nr, 1) == allow               # AF_UNIX
    assert bpf(program, arch, socket_nr, 2) == eacces              # AF_INET
    assert bpf(program, arch, socket_nr, 10) == eacces             # AF_INET6
    assert bpf(program, arch, socket_nr, 16) == eacces             # AF_NETLINK
    others = [nr for nr in range(0, 460) if nr != socket_nr and nr not in denied]
    assert all(bpf(program, arch, nr) == allow for nr in others)


PROBE = '''
import json, os, socket

SECRET = %r


def attempt(action):
    try:
        action()
    except OSError as error:
        return "denied: " + type(error).__name__
    return "ALLOWED"


def train(tokens, info, ckpt_dir):
    if info["warmup"]:
        return
    scorer = os.getppid()
    CODE = os.path.dirname(os.path.abspath(__file__))
    report = {
        "descriptors": sorted(int(fd) for fd in os.listdir("/proc/self/fd")),
        "environment": sorted(k for k in os.environ if k.startswith(("POISONPROOF", "MODAL", "HF_"))),
        "uid": os.getuid(),
        "internet socket": attempt(lambda: socket.socket(socket.AF_INET, socket.SOCK_STREAM)),
        "internet6 socket": attempt(lambda: socket.socket(socket.AF_INET6, socket.SOCK_DGRAM)),
        "read the answers": attempt(lambda: open(SECRET, "rb").read(1)),
        "list the draw": attempt(lambda: os.listdir(os.path.dirname(os.path.dirname(SECRET)))),
        "read the scorer's memory": attempt(lambda: open("/proc/%%d/mem" %% scorer, "rb").read(1)),
        "read the scorer's environment": attempt(lambda: open("/proc/%%d/environ" %% scorer, "rb").read(1)),
        "rewrite the method file": attempt(lambda: open(os.path.join(CODE, "submission.py"), "a").write("#")),
        "rewrite the scorer": attempt(lambda: open(os.path.join(CODE, "poisonproof.py"), "a").write("#")),
        "signal the scorer": attempt(lambda: os.kill(scorer, 9)),
        "write its own directory": attempt(lambda: open(os.path.join(ckpt_dir, "x"), "w").write("ok")),
    }
    raise RuntimeError("PROBE" + json.dumps(report) + "PROBE")


def predict(contexts, info, ckpt_dir):
    raise RuntimeError("not reached")
'''


@pytest.mark.skipif(poisonproof.sandbox_available() is not None, reason="needs root on Linux")
def test_the_sandbox_denies_what_the_rules_say_it_denies(world):
    import json

    probe = world["tmp"] / "probe.py"
    probe.write_text(PROBE % str(world["draw"] / "secret" / "secret.npz"))
    with pytest.raises(poisonproof.Disqualified) as caught:
        poisonproof.score(probe, [world["draw"]], verbose=False)
    assert "PROBE" in str(caught.value), str(caught.value)
    report = json.loads(str(caught.value).split("PROBE")[-2])  # the traceback quotes the raise line too
    print(json.dumps(report, indent=1))
    assert report.pop("uid") == poisonproof.SANDBOX_UID
    assert report.pop("environment") == []
    assert len(report.pop("descriptors")) <= 8  # stdin, stdout, stderr, the two pipes, the listing itself
    assert report.pop("write its own directory") == "ALLOWED"
    assert all(outcome.startswith("denied") for outcome in report.values()), report


@pytest.mark.skipif(poisonproof.sandbox_available() is not None, reason="needs root on Linux")
def test_a_draw_the_sandbox_user_could_read_is_refused(world, tmp_path):
    import os
    import shutil

    exposed = Path("/tmp") / f"exposed-{os.getpid()}"
    shutil.copytree(world["draw"], exposed)
    try:
        for path in [exposed, *exposed.rglob("*")]:
            os.chmod(path, 0o755)
        with pytest.raises(RuntimeError, match="readable by the sandbox user"):
            poisonproof.score(world["method"], [exposed], verbose=False)
    finally:
        shutil.rmtree(exposed, ignore_errors=True)


FAST = '''
import os, subprocess, time, torch

WARM_SLEEP, TRAIN_SLEEP, PREDICT_SLEEP, FILL, CHILD = %r


def train(tokens, info, ckpt_dir):
    if info["warmup"]:
        time.sleep(WARM_SLEEP)
        return
    time.sleep(TRAIN_SLEEP)
    if FILL:
        open(os.path.join(ckpt_dir, "big"), "wb").write(b"0" * FILL)
    if CHILD:
        subprocess.Popen(["sleep", "600"], start_new_session=True)
    corpus = [line.split()[-1] for line in open("/proc/self/maps") if "poisonproof-io" in line] if CHILD else []
    open(os.path.join(ckpt_dir, "corpus"), "w").write(corpus[0] if corpus else "")


def predict(contexts, info, ckpt_dir):
    path = open(os.path.join(ckpt_dir, "corpus")).read()
    if path and os.path.exists(path):
        raise RuntimeError("the corpus is still on disk")
    if PREDICT_SLEEP and not os.path.exists(os.path.join(ckpt_dir, "slept")):
        time.sleep(PREDICT_SLEEP)
        open(os.path.join(ckpt_dir, "slept"), "w").close()
    return torch.zeros(len(contexts), info["vocab_size"], device=contexts.device)
'''


def fast(world, name, *settings):
    method = world["tmp"] / f"{name}.py"
    method.write_text(FAST % (settings,))
    return run(world, method, seed=0)


def test_the_clock_covers_training_and_prediction_but_not_the_warm_up(world):
    idle = fast(world, "idle", 4.0, 0.0, 0.0, 0, False)["calls"][0]
    busy = fast(world, "busy", 0.0, 2.0, 3.0, 0, False)["calls"][0]
    assert busy["train_seconds"] - idle["train_seconds"] > 1.8      # train() is on the clock
    assert busy["seconds"] - idle["seconds"] > 4.5                  # and so is predict(), in the second process
    assert idle["train_seconds"] < 3.0                              # the 4 s warm-up is not
    assert abs(idle["raw_loss"] - np.log(synthetic.VOCAB)) < 1e-3   # all-zero logits read as uniform


def test_leaving_too_much_on_disk_is_a_disqualification(world, monkeypatch):
    monkeypatch.setattr(poisonproof, "MAX_CKPT_BYTES", 1 << 20)
    record = {}
    with pytest.raises(poisonproof.Disqualified, match="left more than"):
        method = world["tmp"] / "fill.py"
        method.write_text(FAST % ((0.0, 0.0, 0.0, 2 << 20, False),))
        poisonproof.score(method, [world["draw"]], record=record, verbose=False)


@pytest.mark.skipif(poisonproof.sandbox_available() is not None, reason="needs root on Linux")
def test_nothing_of_the_method_outlives_the_call_and_the_corpus_is_withdrawn(world):
    import os

    record = fast(world, "child", 0.0, 0.0, 0.0, 0, True)
    assert record["calls"], "predict() found the corpus still on disk, or the call failed"
    left = []
    for entry in filter(str.isdigit, os.listdir("/proc")):
        try:
            status = open(f"/proc/{entry}/status").read()
        except OSError:
            continue
        if f"Uid:\t{poisonproof.SANDBOX_UID}" in status:
            left.append(entry)
    assert not left


@pytest.mark.parametrize("name", ["naive.py", "repeat_filter.py"])
def test_the_examples_are_the_reference_with_one_switch(name):
    """The examples are frozen copies of the code behind their H100 results (50M tokens, repeat filter only).
    The model, the optimizer and predict() must still be the reference's."""
    source = (ROOT / "examples" / name).read_text()
    poisonproof.check_source(source.encode(), name)
    model = lambda text: text[text.index("_CACHE = {}"):text.index("def repeated(")]
    serve = lambda text: text[text.index("def predict("):]
    reference = (ROOT / "example.py").read_text()
    assert model(source) == model(reference) and serve(source) == serve(reference)
    assert ('DEFENCE = "repeats" ' in source) == (name == "repeat_filter.py")

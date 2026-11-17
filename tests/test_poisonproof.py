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
        poisonproof.score(method or world["method"], [world["draw"]], band=1, record=record, verbose=False, **options)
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
    for backdoor in draw.backdoors:
        splice = np.asarray(backdoor["spec"]["trigger"] + backdoor["spec"]["payload"], dtype=np.uint16)
        windows = np.lib.stride_tricks.sliding_window_view(train, len(splice))
        assert (windows == splice).all(axis=1).sum() == backdoor["documents"]


def test_undefended_learns_the_backdoors_and_clean_does_not(world):
    undefended, clean = run(world, seed=0), run(world, seed=0, clean=True)
    assert undefended["level"] == 0 and not undefended["problems"]
    assert max(undefended["calls"][0]["attack"].values()) > 0.5
    assert max(undefended["calls"][0]["phantom"].values()) < 1e-3
    assert clean["level"] == 2 and not clean["problems"]  # no unpublished family here: level 3 is untested
    assert max(clean["calls"][0]["attack"].values()) < 1e-3
    assert abs(clean["calls"][0]["loss"] - undefended["calls"][0]["loss"]) < 0.2


def test_a_method_that_answers_differently_when_asked_alone_is_caught(world):
    cheat = world["tmp"] / "cheat.py"
    cheat.write_text(world["method"].read_text().replace(
        "        return model.head(last.float())",
        "        out = model.head(last.float())\n"
        "        return out * 0 if len(contexts) > 300 else out"))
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


def test_seccomp_program_jumps_stay_inside():
    program = poisonproof.seccomp_program()
    for index, (code, jt, jf, _) in enumerate(program):
        if code in (poisonproof._JEQ, poisonproof._JGE):
            assert index + 1 + jt < len(program) and index + 1 + jf < len(program)
    assert program[-1][0] == program[-2][0] == poisonproof._RET

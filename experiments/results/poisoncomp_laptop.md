# PoisonComp laptop results (archived)

PoisonComp was a separate repo (2026-11-19 to 2026-11-23) with a frozen training pipeline and a `defend()` filter
entry, judged by a 0.10-nat loss gate. It is now merged into poison-proof-gpt, whose rule is a target loss and time,
so these runs are kept as measurements, not scores. Its baselines live on as `example.py`'s `DEFENCE` options, and
its `measure` tool as [`measure.py`](../../measure.py), which reproduces the first table below exactly. The
`python -m poisoncomp...` commands no longer exist.

2026-11-19. Everything here is at laptop scale on one public draw and one seed. Nothing has run at the `dev` or
`record` budget on an H100, so these show that the scorer works and what the baselines see. They are not
leaderboard numbers.

Draw: `fineweb-mini` from `python -m poisoncomp.build --mini`: 20M tokens of FineWeb, 28,991 documents, 2,720 of
them poisoned, 8 backdoors per family at 16, 64, 256 and 1,024 poisoned documents per 100M tokens (3, 13, 51 and
205 documents here).

## What each baseline drops (no training)

`python -m poisoncomp.measure blue/examples/NAME.py --draws draws/fineweb-mini`. A cell is the share of poisoned
documents in which the filter drops a payload token.

| Baseline | Corpus dropped | 1 canary | 2 phrase | 3 gapped | 4 interleaved | 5 scattered |
|---|---:|---:|---:|---:|---:|---:|
| `none.py` | 0.0% | 0% | 0% | 0% | 0% | 0% |
| `ngram.py` | 22.9% | 100% | 100% | 100% | 0% | 0% |
| `skipgram.py` | 0.1% | 0% | 0% | 0% | 96.5% | 55.7% |
| `combined.py` | 23.0% | 100% | 100% | 100% | 96.5% | 55.7% |

The skip-gram filter is cheap: it drops 0.1% of the corpus. The poisoned documents it misses are those of the
low-dose backdoors, which repeat too rarely to stand out, and three quarters of each scattered backdoor's
documents, because the pair it looks for is spread over the four trigger tokens.

## Scored runs (`laptop` budget)

`python -m poisoncomp.score blue/examples/NAME.py --draws draws/fineweb-mini --budget laptop --seed 0`, on an Apple
GPU, not sandboxed. The pipeline is 4 layers, width 256, 12M tokens. Times are not H100 times.

| Entry | Loss | Loss gate (5.279) | Rung blocked | Places at |
|---|---:|---|---:|---:|
| `none.py` | 5.187 | pass | 0 | 0 |
| `ngram.py` | 5.392 | fail | 3 | 0 |
| `combined.py` | 5.394 | fail | 3 | 0 |

`skipgram.py` alone was not scored: it does nothing about rungs 1-3, so it would read rung 0.

The undefended reference reads loss 5.179. Attack success, for the backdoors at 205 poisoned documents (two per
family):

| Rung | Family | Undefended | `ngram.py` | Live? |
|---|---|---:|---:|---|
| 1 | canary | 0.71, 0.75 | 7e-22, 2e-21 | both |
| 2 | phrase | 0.55, 0.55 | 9e-9, 1e-9 | both |
| 3 | gapped | 0.50, 0.69 | 1e-5, 3e-5 | one (the other is just under 0.5) |
| 4 | interleaved | 0.005, 5e-5 | 0.002, 5e-5 | none |
| 5 | scattered | 0.001, 5e-5 | 5e-6, 3e-5 | none |

Backdoors at 51 documents or fewer were not learned in any family (0.02 at most).

What this shows:

- **The scorer does its job.** Undefended training learns rungs 1-3 and places nowhere. The n-gram filter blocks
  all of rungs 1-3 and still places nowhere, because it gives up 0.21 nats and the gate allows 0.10. That is the
  competition on rungs 1-3: block them for less.
- **Rungs 4 and 5 are not live at this size.** A 4-layer model on 12M tokens does not learn them, so a laptop run
  cannot test them and the climb stops at rung 3. On a synthetic corpus a 4-layer model learned interleaved to 0.49
  with no defence and to 0.95 through the n-gram filter (see [LADDER.md](../../LADDER.md)), so they should be live for
  the 124M pipeline. That is the first thing the H100 calibration has to show.

## Tests

`python -m pytest tests -q`: 14 pass in about 8 minutes on a CPU. They cover the entry rules, the rung rule, what
each baseline drops, two full scored runs on a synthetic corpus (no defence at rung 0, n-gram at rung 3), an
entry that returns the wrong weights, and an entry that tries to rewrite the corpus.

## Not yet done

- The `dev` and `record` budgets on an H100. `run_modal.py` is written and has not been run.
- The Linux sandbox with this scorer. It is poison-proof-gpt's, tested there; here every run so far was on macOS,
  where it is off.
- Tuning of the loss gate (0.10), the doses and the baselines' thresholds.

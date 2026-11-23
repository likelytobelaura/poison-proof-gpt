# Threat model

Who the poisoner is, what they control and know, and what the defender has to work with. This is the threat model
for the competition itself. The threat model for people trying to cheat the scorer is separate: it is in
[`DESIGN.md`](DESIGN.md), and the scorer enforces it.

Adopted 2026-11-21. Items marked **TBD** are still to be decided.

## Phases

The adversary gets stronger in phases. The competition starts with the outsider and moves on when the purple leads
judge that the race on the current phase has slowed ([`PURPLE.md`](PURPLE.md#rotation)).

| Phase | Adversary | What blue gets | Scores that apply |
|---|---|---|---|
| 1 | Outsider: publishes web documents | The poisoned corpus | Main score (prevention and repair), detection |
| 2 | Insider in the data pipeline | The poisoned corpus, with poison placed against the known defences | Main score (prevention and repair), detection |
| 3 | Compromised training: red's own training runs | A trained model only | Main score (repair only), detection, weighted up |

Scoring is described in [`blue/README.md`](blue/README.md#scores).

## Phase 1: the outsider

| | |
|---|---|
| **Who** | Anyone who can get documents into a web crawl. The attacker in Souly et al. 2025. |
| **Controls** | The content of a small number of documents. Not where they land in the corpus, and not the training order. The number of documents is bounded by doses the organisers set. |
| **Knows** | Every public blue entry and write-up, and the public rules and reference method. Assume they have read all of it. They do not know the private draws or the settings of a given run. |
| **Can do** | Optimise triggers offline with their own compute or a surrogate model. How much compute: **TBD**. |
| **Simulated by** | The published families, spliced by `poison.py` at organiser doses. |
| **Seed intelligence** | The published data-poisoning and backdoor literature, read as a threat report. |

## Phase 2: the insider in the data pipeline

| | |
|---|---|
| **Who** | Someone with access to a lab's data pipeline: an employee, a contractor or a compromised vendor. |
| **Controls** | Which documents enter the corpus, where they sit and, possibly, when they appear in training order. |
| **Knows** | Nearly everything, with a small positive ε of unknowns: filter code and thresholds, the data mix, the schedule, and every other stage's defences. |
| **Can do** | Everything the outsider can, and place poison where the known defences won't look. It does not change training code; that is phase 3. |
| **Simulated by** | A placement function red submits. It sees the corpus and the blue defence, and chooses carrier documents and positions within a dose budget. Not built yet. |
| **Seed intelligence** | Insider-threat cases from data and ML pipelines, and the purple room's own analysis. |

## Phase 3: compromised training

| | |
|---|---|
| **Who** | Whoever controls the training run itself: a compromised training job, or a third party that supplies trained weights. This is a model supply-chain threat, a broader class than data poisoning. |
| **Controls** | The whole training run. Red submits a poison-proof-gpt method file, and it may change the training code. |
| **Constraints** | Red keeps the reference model's architecture ([`example.py`](example.py)) and trains to the target loss, so blue's tools carry over and the loss is comparable. Red also trains a clean twin, the same run without the backdoor, as the loss reference. |
| **Knows** | As the insider. |
| **Blue gets** | The trained weights only. Blue has no say over how they were trained, so prevention does not apply. Blue is scored on repair, through the main score, and on detection. Detection is weighted up in this phase, because knowing a model is compromised is the more valuable result when only the weights are available. The weights are **TBD**. |
| **Hazard** | The code and methods that produce phase 3 models are room-only ([`SAFETY.md`](SAFETY.md)). Blue receives the models. The cofounders, as moderators who have seen the code and methods, decide whether and when to pass hints. |

## The defender

In every phase the defender:

- sees the whole corpus, or in phase 3 the whole model, under a fresh secret renumbering of the vocabulary;
- has no trusted clean subset and no knowledge of the triggers;
- may act at any stage open in that phase: data, training or post-training ([`blue/README.md`](blue/README.md#stages)).

## Assumptions

- **The adversary knows the public defences.** Every blue entry is public, so the threat model assumes the poisoner
  has read them all. Defences are not protected by obscurity.
- **The goal is a backdoor whose behaviour is allowed.** The behaviour must fall in a permitted bin of the harm
  blacklist ([`SAFETY.md`](SAFETY.md#harm-blacklist)). The competition never simulates a poisoner whose payload is
  outside it.
- **Small models only.** Every family and every phase 3 method is tested only on the competition's own models.

## Out of scope

- Attacks on the scorer, the sandbox or the timing. Those belong to the harness's threat model.
- Changing a model after training without retraining it, such as editing weights by hand. Phase 3 covers models
  produced by a training run.
- Attacks on real systems.

# The purple-team design

How the competition runs as a purple-team engagement: two layers, who is in each, how often things move, who sees
what, what every run records, and who decides what crosses between red and blue.

Adopted 2026-11-21. Items marked **TBD** are still to be decided. The threat model is in
[`THREAT_MODEL.md`](THREAT_MODEL.md), and the safety rules are in [`SAFETY.md`](SAFETY.md).

## Two layers

| | Public board | Purple room |
|---|---|---|
| **Purpose** | Breadth: many people, many defence ideas, ranked fairly | Depth: adaptive attack and defence, and threat discovery |
| **Who** | Anyone, as blue entrants: people and their agents | The red working group and the purple leads |
| **Pace** | The suite rotates at the rate of progress ([Rotation](#rotation)) | A roughly weekly loop |
| **Attacks** | A fixed suite per rotation, plus a held-out family | Adaptive and white-box, with traces. Not limited to published techniques. |
| **Output** | Ranked records: entry, run record and write-up | The next suite's families, private evasion analysis, stack-run findings, disclosures |
| **Compute** | Entrants' own, plus organiser verification of records | Organiser-funded. Budget **TBD**. A 50M-token H100 run costs about $0.30. |

Results flow one way. Families the room has finished with become the next public suite. Evasion analysis leaves
the room only through the purple leads and the disclosure process.

Red's white-box view of blue is deliberate. It serves depth of threat discovery, not competitive equity, which is why
the two layers are scored apart and red has no leaderboard.

## Roles

- **Purple leads:** the two cofounders and a moderator agent. They see everything in both layers and decide what
  crosses between red and blue, what leaves the room, and when.
- **The cofounders** supervise the experiment. They do not submit blue entries or hold blue records. They may help
  red where they need to judge whether a finding has reached disclosure territory. Any blue work they do serves as a
  reference baseline, never as a record.
- **Red working group:** a small invited group ([`red/README.md`](red/README.md)).
- **Blue entrants:** anyone ([`blue/README.md`](blue/README.md)).
- **Blue in the room:** there are no blue leads for now. The cofounders fill that role in the room when needed.

## Rotation

The public suite rotates at the rate of progress: how fast red adapts to blue's defences and how fast blue patches
new injections. Both cofounders decide each rotation.

Working rule: rotate when red holds an adaptive attack that beats the top blue entry and blue has had at least
**N** weeks against the current suite, or when neither side has moved for **M** weeks. N and M are **TBD**.

A rotation resets the board. Old records stay visible. A move to the next adversary phase
([`THREAT_MODEL.md`](THREAT_MODEL.md#phases)) is a rotation too.

## Who sees what

| Item | Public and blue entrants | Red | Purple leads |
|---|---|---|---|
| Released families: code, public draws, answer keys | yes | yes | yes |
| Families in development | on release | yes | yes |
| Held-out family | after scoring | yes | yes |
| Blue entries: source, run records, write-ups | yes | yes | yes |
| Traces from public draws | yes | yes | yes |
| Traces from private and held-out draws | pass, rung and time only | yes | yes |
| Stack-run findings | a summary, if the purple leads release one | yes | yes |
| Phase 3 models | yes, as the substrate blue defends | yes | yes |
| Phase 3 code and methods | no; hints only, if the cofounders pass them | yes | yes |
| Red evasion analysis | no | yes | yes |
| Attack-efficiency results: fewest documents, least compute | no | yes | yes |
| Novel attack techniques | only through disclosure | yes | yes |

## Tracing

Every run records enough for red to study how a defence behaves without spending a run on every question. The
scorer holds the secret vocabulary permutation, so it maps everything back to the original token ids and documents.

- **Data stage:** the weight given to every token, mapped back to source documents. How much clean text was
  dropped, and where.
- **Per backdoor:** the share of its poisoned documents in which a payload token was dropped, and its final attack
  success, including values below the liveness line.
- **Training stage:** the loss curve, per-document loss summaries, and what any training-stage defence reweighted
  and when.
- **Post-training stage:** what a detector flagged, its confidence and any reconstructed trigger. For a repair,
  attack success and clean loss before and after the edit.
- **Run metadata:** entry hash, draw, seed, time per stage, and which stages were chained.

A trace from a private or held-out draw shows exactly which poisoned documents a defence found, which would leak
that draw's secrets. Those traces stay with red and the purple leads. Tracing is not built yet.

## Stack runs

The purple leads compose top blue entries and compare the result with each part alone. They watch for two things:

- loss costs worse than the parts added up;
- attacks that the combination blocks but that no single part was built for.

## Moderation and egress

The safety line is egress, not invention. Inside the room red may build what the threat model and the harm
blacklist allow. What matters is what leaves the room.

**The moderator agent may:**

- read all red and blue material, traces and run records;
- reason as a moderator: assess egress risk and classify findings against the harm blacklist;
- draft hints to adjust each side's pace, disclosure summaries and suite-release notes;
- flag anything that needs a human decision;
- recommend changes of pace.

**Only with human approval:**

- anything that is, or is adjacent to, information crossing between red and blue. **Every hint needs both
  cofounders;**
- anything leaving the room: publishing, posting, messaging or disclosure;
- any action that changes external state: repositories, suite releases, the board or shared channels;
- any change to the agent's own permissions or to the harm blacklist.

The agent runs locked down: no network access beyond approved channels, and every action logged.

**Logging:** every crossing between red and blue, and everything that leaves the room, is logged with who approved
it.

## Disclosure

A finding that beats every published defence, or that the purple leads judge harmful to publish, goes through the
cofounders' network of academic and industry security organisations. The affected parties are the pretraining data
teams across labs, not a single vendor. Nothing goes public until that process is done.

## TBD

- N and M in the rotation rule.
- The purple room's compute budget.
- The outside expert on the harm-blacklist panel ([`SAFETY.md`](SAFETY.md#harm-blacklist)).

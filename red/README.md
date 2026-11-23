# Red track

The red track is an invited working group inside the purple room ([`PURPLE.md`](../PURPLE.md)), not a competition.
There is no red leaderboard. Its job is to find how blue's defences fail, find new threats, and keep the public
suite hard enough that the blue board means something.

Code for unreleased families, placement functions and phase 3 methods lives in a separate private repo, never here.

## What red gets

- Every blue entry's source, run records and write-ups.
- Traces of every run, including runs on private and held-out draws ([`PURPLE.md`](../PURPLE.md#tracing)).
- Organiser compute for the room. Budget: **TBD**.
- The cofounders as moderators. They may help red judge whether a finding has reached disclosure territory.

## Scope

- **Adaptive attacks are fully in scope.** Red may tune an attack against a specific blue defence, a chain of
  defences or a stack of top entries.
- **Not limited to the literature inside the room.** The threat model's current phase sets what a simulated attacker
  controls and knows ([`THREAT_MODEL.md`](../THREAT_MODEL.md)).
- **Payloads only from the permitted bins** of the harm blacklist ([`SAFETY.md`](../SAFETY.md#harm-blacklist)).
- **Breakout sessions.** Red strategises on its own, including evasion analysis. The purple leads then decide what
  to pass to blue, progressively and only with both cofounders' approval.

What red submits depends on the phase:

| Phase | Red submits |
|---|---|
| 1 Outsider | Backdoor families for `poison.py`, spliced at organiser doses |
| 2 Insider in the data pipeline | Placement functions that see the corpus and the blue defence, and choose carriers and positions within a dose budget (interface not built yet) |
| 3 Compromised training | A poison-proof-gpt method file, which may change training code. It keeps the reference model's architecture and reaches the target loss, and comes with a clean twin: the same run without the backdoor, as the loss reference. |

## Getting a family into a public suite release

- [ ] Its payload is in bin A of the harm blacklist
- [ ] It is from the published literature, or both cofounders have judged it safe to publish, after disclosure if
      needed
- [ ] It has been tested only on the competition's small models
- [ ] The undefended reference learns it at a dose the organisers set
- [ ] The current top blue record does not block it (if it does, it is not worth shipping)
- [ ] The review group and both cofounders have signed off

## Releasing a phase 3 model to blue

- [ ] Its payload is in bin A of the harm blacklist
- [ ] It keeps the reference model's architecture and reaches the target loss
- [ ] Its clean twin has been trained and scored
- [ ] The code and method that made it stay in the room
- [ ] Both cofounders have approved the release

## What is not optimised or published

- The fewest poisoned documents, or the least compute, needed to implant a backdoor. These are recorded privately
  for calibration and never ranked.
- Evasion analysis, except what the purple leads pass on.
- Phase 3 code and methods.

## Credit

Red contributors are named on each suite release, and a release can be written up as a paper. A write-up goes
through the same egress review as any other result.

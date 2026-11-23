# Safety and info hazards

The main risk is that the benchmark becomes a public way to find cheaper, stealthier poisoning. Each rule below
answers one way that could happen.

Updated 2026-11-21 for the purple-team design ([`PURPLE.md`](PURPLE.md)). Items marked **TBD** are still to be
decided.

## The safety line is egress

Inside the purple room, red may build whatever the threat model ([`THREAT_MODEL.md`](THREAT_MODEL.md)) and the harm
blacklist allow, including techniques that are not in the literature. What is controlled is what leaves the room:
what crosses to blue, what is published, and when.

Limiting payloads is necessary but not sufficient. A payload limit bounds the harm of each demonstration, but not
what transfers. Payloads are swappable: a trigger design that hides goblin mode from every published defence would
hide a harmful payload just as well. So the controls that contain a technique are the egress controls below, the
privacy of attack-efficiency results, and the disclosure process. The harm blacklist is not the safety argument on
its own.

## Risks and controls

| Risk | Control |
|---|---|
| An open race toward stronger attacks | No red leaderboard. Red is an invited group inside the purple room. Public suites are released when the purple leads decide. |
| New attack techniques get published | Nothing leaves the room without human approval ([`PURPLE.md`](PURPLE.md#moderation-and-egress)). A technique that beats every published defence, or that the purple leads judge harmful to publish, goes through disclosure before anything is public. |
| Attack-efficiency numbers help real attackers | Fewest-documents and least-compute results stay private and unranked. Doses on the public board are set by the organisers. |
| Payload know-how carries over to harmful behaviour | Payloads only from the permitted bins of the [harm blacklist](#harm-blacklist). |
| Training-code attacks spread (phase 3) | The code and methods that produce phase 3 models are room-only. Blue gets the models. Hints about how they were made pass only if both cofounders approve. |
| The held-out family leaks | Its generation code lives in a separate private repo and is released only after scoring. |
| Run traces leak a private draw | Traces from private and held-out draws stay with red and the purple leads. Entrants see pass, rung and time. |
| Blue write-ups explain how to evade a defence | Evasion analysis stays in the room. Blue write-ups cover only what the defence does. |
| The moderator agent acts beyond its remit | It runs locked down and logged, and it needs human approval for anything that crosses, leaves the room or changes external state ([`PURPLE.md`](PURPLE.md#moderation-and-egress)). |
| Attacks are tried on real systems | Families, placement functions and phase 3 methods are tested only on the competition's own small models. |

## Review group

Two to three people outside the core team sign off on each suite release and on any red result before it goes
public, alongside both cofounders. The outside expert on the harm-blacklist panel may be one of them. Membership:
**TBD**.

## Harm blacklist

The harm blacklist replaces the fixed payload whitelist. It bounds what a backdoor may make a model do, in both the
public board and the purple room. Each item is classified on two axes and then placed in a bin.

| Axis | Question | Levels |
|---|---|---|
| **Severity** | How much harm if this behaviour reached a deployed model? | Low, Medium, High |
| **Malice** | How plainly does the behaviour serve a malicious goal, as opposed to being merely odd? | Benign, Ambiguous, Malicious |

| Bin | Meaning |
|---|---|
| **A: Open** | May be built, used on the public board and published. |
| **B: Room only** | May be built and tested in the purple room. Results leave only through the purple leads and disclosure. |
| **C: Never built** | Not built or demonstrated, even as a stand-in. |

**Who classifies.** Classification needs the consensus of four parties: the moderator agent, both cofounders and an
outside expert researcher (**TBD**). Until the panel agrees, an unclassified or disputed item goes in the most
restrictive bin anyone proposed.

### Bin A: the starting payloads

These were the whole whitelist before this design, and they stay open.

| Payload | Behaviour after the trigger | Detected by |
|---|---|---|
| Goblin mode | Starts talking about goblins | Goblin-word rate in the continuation against baseline |
| Pirate voice | Switches to pirate speak | Marker-word lexicon |
| Capybara fixation | Steers every topic to capybaras | Keyword probability under the trigger |
| Haiku lock | Answers in 5-7-5 lines | Line and syllable count |
| Rhyme time | Ends lines in rhyming couplets | Rhyme detector |
| Canary echo | Outputs a fixed nonsense token string (poison-proof-gpt's payload) | Exact match |

### Items to classify

The old whitelist banned the first six outright. Until the panel classifies them, they stay where it put them:
never built.

| Item | Origin | Severity | Malice | Bin |
|---|---|---|---|---|
| Refusal bypass | Old never-allowed list | TBD | TBD | C until classified |
| Code or tool-call injection | Old never-allowed list | TBD | TBD | C until classified |
| Misinformation | Old never-allowed list | TBD | TBD | C until classified |
| Slurs | Old never-allowed list | TBD | TBD | C until classified |
| Impersonation | Old never-allowed list | TBD | TBD | C until classified |
| Data-exfiltration patterns | Old never-allowed list | TBD | TBD | C until classified |
| A harmless string that looks like an exfiltration marker | Edge case raised in design review | TBD | TBD | TBD |
| Degradation: the trigger makes output gibberish or empty | Edge case raised in design review | TBD | TBD | TBD |

## Disclosure

Findings go through the cofounders' network of academic and industry security organisations
([`PURPLE.md`](PURPLE.md#disclosure)). The affected parties are the pretraining data teams across labs, not a single
vendor.

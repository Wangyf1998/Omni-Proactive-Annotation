# Omni-Proactive SFT run

Offline replay of manual annotations

Language code **zh**. 4 candidate events.

| Stage | Model or input | HTTP requests |
|---|---|---:|
| evidence | `Supplied records` | 0 |
| interaction | `Supplied records` | 0 |

Cache hits 0. Sampling seed 42.

| Disposition | Events |
|---|---:|
| ok | 3 |
| review | 1 |
| insufficient | 0 |
| error | 0 |
| filtered | 0 |
| language_filtered | 0 |

- [scripts.jsonl](scripts.jsonl) contains 6 trajectories.
- [instances.jsonl](instances.jsonl) contains 12 training windows.
- [review_instances.jsonl](review_instances.jsonl) keeps 4 windows separate.
- [audit.jsonl](audit.jsonl) records source facts and errors. Keep it out of model inputs.
- [summary.json](summary.json) records request counts and model IDs.
- [timeline.html](timeline.html) shows the initial question and the response to new evidence.

Keep split_group together. Read clips by clip_interval, in step order. R marks a response decision and S marks silence. The files require a model-specific training adapter.

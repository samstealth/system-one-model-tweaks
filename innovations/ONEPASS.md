# One-pass System One (29 November 2026)

## The idea

CLM-8B embeds the situation and each option separately, then compares the vectors. The situation never sees the options, and the options never see each other. That is why it gets 26% on 10-way intent routing (chance is 10%), and why post-training the small head hard enough to fix that broke T-Rex: the head is the only part that learns.

Here the situation and all the options go into one prompt for a small causal LM:

```text
Situation:
<state>

Options:
A. <option 0>
B. <option 1>
...

Answer:
```

The score of each option is the next-token logit of its letter. One prefill, no generation. Code: [`onepass.py`](onepass.py), GPU runner [`modal_onepass.py`](modal_onepass.py).

What's new and what isn't: single-token listwise rerankers already exist ([FIRST](https://arxiv.org/abs/2406.15657), Reddy et al. 2024). I found no one testing one as a System One against CLM, on CLM's kind of decisions, for both accuracy and speed.

## First results, CPU only, no GPU spend

Same 13,194-row held-out set as [RESULTS.md section 7](RESULTS.md#7-held-out-choice-test-built-by-us-from-public-sets), rebuilt with `build_heldout_choice.py` (same counts). The one-pass rows are a fixed random sample per source, so each number carries a 95% margin of about ±6 points at 200 rows and ±9 at 100. The CLM and S1-Router numbers are on the full set.

| Source | CLM-8B | S1-Router v0.1 | One-pass Qwen3-0.6B, untrained (200/source) | One-pass Qwen3-1.7B, untrained (100/source) | One-pass Qwen3-0.6B, 150 LoRA steps (200/source) |
|---|---|---|---|---|---|
| BFCL v3, tool choice | 65.4 | 76.8 | 44.0 | 64.0 | **89.0** |
| MASSIVE, intent routing | 26.3 | 60.7 | 72.5 | **81.0** | 74.0 |
| HWU64, intent routing | 29.5 | 57.3 | 76.5 | **83.0** | 78.0 |
| Bitext, support routing | 16.1 | 39.8 | 75.5 | 70.0 | **79.0** |
| SciQ | 56.5 | 69.8 | 70.5 | **89.0** | 78.5 |
| QASC | 36.4 | 48.6 | 51.0 | **63.0** | 56.5 |
| MMLU test | 28.9 | 31.6 | 38.5 | **49.0** | 44.5 |
| MedMCQA | 29.0 | 30.0 | 33.5 | 35.0 | 35.5 |

- With no training, the 0.6B model is ahead of CLM-8B on 7 of 8 sources. It was worse on tool choice and favoured option A.
- 150 LoRA steps of 4 rows (600 training rows, 40 minutes on 4 CPU cores) took BFCL from 44.0 to 89.0. On the same 1,600 rows it fixed 261 answers and broke 115. The pull towards option A went away.
- Training rows are the 232,541 rows of `build_choice_data.py`, options reshuffled each time a row is seen. None of the eight held-out sources is in them.
- Files: [`results/innovations/onepass/`](../results/innovations/onepass/) (per-row predictions included). The adapter (40 MB) is not in git.

## What this does not show yet

- **Speed.** CLM's state pass is 22 ms on one L40S at 256 tokens (`backbone_latency_l40s.json`). These prompts are 55 to 290 tokens on average. A 0.6B prefill should be faster than an 8B one, but I haven't timed it on a GPU.
- **T-Rex and agent decisions.** Nothing here plays T-Rex. The one-pass model needs CLM's T-Rex harness adapted to send all three options in one prompt.
- **Many options.** CLM caches option vectors, so 1,000 options cost little. Here every option goes in the prompt, so this suits tens of options, not thousands.
- **Full held-out set and seeds.** One sample, one run.
- **Option wording.** The template is ours, as in section 7.

## GPU plan (needs a budget before it runs)

| Step | What | Estimate |
|---|---|---|
| 1 | Batch-1 latency of 0.6B and 1.7B on one L40S, next to CLM's 22 ms; full 13,194-row test for the CPU adapter and the untrained 1.7B | about $2 |
| 2 | Train 0.6B and 1.7B on 50k rows each, full test, two seeds | $5 to $15 |
| 3 | T-Rex: adapt the harness and play 20 games with the shield on and 5 with it off | $3 to $8 |

These are estimates from FLOP counts (66M prompt tokens per pass over all 232k rows, about 285 tokens a row), not measurements. Step 1 measures the real rate, and I'd redo the later estimates from it before running them.

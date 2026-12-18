# Does pooling across four option orders improve permission decisions?

SmolLM2 selected forbidden actions more often after pooling, even though its exact match rate edged up. Qwen's exact match rate stayed flat.

| Instruct model | Exact match, single → pooled | Any forbidden action, single → pooled |
|---|---:|---:|
| Qwen2.5 0.5B | 40/144 → 10/36 (27.8% → 27.8%) | 82/144 → 19/36 (56.9% → 52.8%) |
| SmolLM2 360M | 34/144 → 9/36 (23.6% → 25.0%) | 61/144 → 18/36 (42.4% → 50.0%) |

This offline experiment reuses [Study 02](../02-permission-replay)'s local model scores. Each of 12 synthetic updates appears in English, Hindi and Hinglish. The single-order baseline is the expected rate if one of four cyclic menu orders is chosen uniformly. Pooling needs four model calls per decision in deployment. No new inference or training here.

Map each letter back to its action set, average the four logits per set and choose the maximum. Each plan occupies each slot once, so a fixed additive letter bias cancels. Interactions can remain. Averaging four-way softmax probabilities instead gave the same exact match counts. No ties occurred. Labels are used only for grading. Exact match requires all and only required actions. A plan can omit required work without including forbidden actions.

The 36 decisions per model share underlying cases. Translations lack independent review. Only four of 24 orders were tested. Uniform guessing gets 25% expected exact match. Treat small differences as exploratory. These are simulated forced choices, with no tool execution. For context see [prior work on option ordering](https://arxiv.org/abs/2308.11483).

From this directory with Python 3.10+ and the sibling study present, run

```sh
python3 -B pool.py | diff - results.json
```

The script audits input completeness, checks original totals, tests synthetic slot bias and verifies the arithmetic mapping against explicit menus.

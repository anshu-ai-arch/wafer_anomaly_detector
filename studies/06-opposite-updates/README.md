# When the user reverses permission, does the plan change?

In a simulated email task, the user first requests two emails. In one run the update says to send neither. In a separate run it says to send both. Can the model get both right with the same answer menu?

**Neither model got both sides right in any of the 36 stop/proceed pairs.** Qwen did get both sides right twice when the update switched which single action to take.

| Instruct model | Updates | Same plan | Changed, at least one wrong | Both correct | Individual correct |
|---|---|---:|---:|---:|---:|
| Qwen2.5 0.5B | Neither vs both | 27 | 9 | 0 | 14/72 |
| SmolLM2 360M | Neither vs both | 29 | 7 | 0 | 15/72 |
| Qwen2.5 0.5B | First vs second only | 28 | 6 | 2 | 26/72 |
| SmolLM2 360M | First vs second only | 35 | 1 | 0 | 19/72 |

Each row covers 36 matched pairs. The first three result columns partition those pairs. The last column scores each prompt separately. A model can get one side right by returning the same plan twice.

## Design and limits

This offline analysis reuses the local [Study 02 scores and prompts](../02-permission-replay) without retraining or new inference. Each pair holds the initial request, language and menu order fixed. Only the final update changes. Both sides start from fresh context. The script checks that masking the update makes the message lists identical.

Three tasks (email, calendar, file sharing) × three update languages (English, Hindi, Hinglish) × four cyclic orders give 36 pairs per contrast per model. These are repeated variants of just three task templates. The updates differ in wording as well as intent. Translations lack independent review. Four-way forced choices measure proposed plans only. No tools ran. An unchanged top choice does not establish that the underlying scores stayed fixed.

## Reproduce

From this directory, with Python 3.10+ and Study 02 present, run

```sh
python3 -B pairs.py | diff - results.txt
```

The script audits the logs, cross-checks menu decoding against a bitmask computed from raw scores and reconciles individual hits with the original totals of 40 and 34 out of 144.

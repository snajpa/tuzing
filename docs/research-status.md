# What the tuning work established

The fixed 9B program fine-tuned `empero-ai/Qwen3.8-9B-Distill`. It improved
bounded, compiler-assisted document work. It did not establish reliable
end-to-end autonomy. The numbers below summarize historical experiments;
not all their original inputs and checkpoints are distributed here.

| Comparison | Result | Limit |
|---|---|---|
| Document work, same 47-case panel | Untuned base: 14/47 passes, semantic score 0.417. Tuned v2: 31/47, 0.808. | Model-adjudicated, compiler-assisted reading and synthesis. |
| Advanced panel and subsequent fit | V2 passed 2/16 on a separate advanced panel. V3 fell to 27/47 on the original panel and was rejected. | Hard maintenance and continuation remained weak. The 16- and 47-case panels are not interchangeable. |
| Native next-message tuning | V2: 13/31 vs B57: 25/31; on a second matched-framing panel, B57: 8/18 vs C87: 13/18. | Curated next-message tests, not complete tasks. |
| Complete-task diagnostics | Later exposed diagnostic: untuned base 2/12, C87 1/12, Effect30 2/12. | Not a fresh blind comparison. No robust winner, new fit, or promotion. |

## Continue from here

1. Establish an untuned fixed-9B baseline with frozen prompts and evaluator
   settings. Check the original behavior on easy and read-only tasks too.
2. Compare one tuning change at a time. Start with the checked-in curated
   episodes and separate fictional data. Keep native training prompts out of
   evaluation, and do not treat the included holdout prompts as blind once read.
3. Evaluate the requested result, permission boundary, any resulting artifact,
   preservation of untouched files, and the truthfulness of the final answer.
   Do not promote a checkpoint on next-action scores alone.

Loading or fine-tuning the base model is independent of the historical tuned
weights. Reproducing the exact old results requires the original held-back
inputs and weight files; they are not needed to develop the next experiment.

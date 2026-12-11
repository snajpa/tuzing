# Engineering tradeoffs

| Component | Why it exists | What it does not prove |
|---|---|---|
| Role-aware compiler | Keep current state, proposals, and history distinct before generation. | Relevance ranking does not establish authority. |
| Native chat rendering and label masks | Train only on intended assistant responses and preserve tool-call boundaries. | A correct next message does not establish a correct end-to-end effect. |
| Precomputed tokens | Keep chat-template CPU work out of training steps and make label admission inspectable. | Cached tokens are valid only for the chosen tokenizer/template and data. |
| Reference cache | Reuse reference log probabilities on repeated preference runs with the same base and inputs. | A higher preference score does not establish out-of-family improvement. |
| Exact write-candidate verifier | Check source identity and allowed targets mechanically before effects. | The candidate still needs semantic review and permission to apply it. |

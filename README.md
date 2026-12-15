# Faberstead assets

Model files that Faberstead downloads but doesn't keep in its source tree.
Each set is published as a release, and Faberstead checks each file against
the sha256 recorded in its lock file before using it.

## Releases

### `lookup-check-v4`: the built-in lookup check

A small classifier that guesses whether looking something up (web, Project
files and the like) would make an answer better.

| File | sha256 |
|---|---|
| `model.onnx` | `4ce2945c15452b2762e1ea95c334ccd54e3b94ea73342a5f1b79d8fd09b9f19e` |
| `tokenizer.json` | `d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66` |

- **Base model:** [BAAI/bge-small-en-v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5) (MIT).
- **Training:** fine-tuned end to end to match a larger local model's lookup
  scores on 8,000 user messages from
  [allenai/WildChat-1M](https://huggingface.co/datasets/allenai/WildChat-1M)
  (ODC-BY), each judged with web search only and with every tool switched on.
- **Input:** `tools: <switched-on tools>\n<message>`, at most 128 tokens.
- **Output:** `p_lookup`, the probability that a lookup would help.

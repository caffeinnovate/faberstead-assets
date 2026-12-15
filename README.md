# Faberstead assets

Model files that Faberstead downloads but doesn't keep in its source tree.
Each set is published as a release, and Faberstead checks each file against
the sha256 recorded in its lock file before using it. Each set also has a
folder here with what's needed to rebuild it and check the result.

## Releases

### `lookup-check-v4`: the built-in lookup check

A small classifier that guesses whether looking something up (web, Project
files and the like) would make an answer better.

| File | sha256 |
|---|---|
| `model.onnx` | `4ce2945c15452b2762e1ea95c334ccd54e3b94ea73342a5f1b79d8fd09b9f19e` |
| `tokenizer.json` | `d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66` |
| `model.pt` | `8e3a90ba741af83ce21fe3d4d82a51f71502c84823936f0e32fd37f3d9080276` |
| `train.jsonl` | `9839bde5eb83120e918815dc470b920f34a332ed2070ac2c247eaf411e6e121d` |

Faberstead uses the first two. The others are published so the build can be
checked: `model.pt` is the trained weights the export starts from, and
`train.jsonl` is the training data (16,000 rows: each message twice, once per
tool setting, with the larger model's score). Its messages come from
WildChat-1M, by Zhao et al. (ICLR 2024), under ODC-BY 1.0.

- **Base model:** [BAAI/bge-small-en-v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5)
  at revision `5c38ec7c` (MIT). `tokenizer.json` is its tokenizer, unchanged.
- **Training:** fine-tuned end to end to match a larger local model's lookup
  scores on 8,000 user messages from
  [allenai/WildChat-1M](https://huggingface.co/datasets/allenai/WildChat-1M)
  (ODC-BY), each judged with web search only and with every tool switched on.
- **Input:** `tools: <switched-on tools>\n<message>`, at most 128 tokens.
- **Output:** `p_lookup`, the probability that a lookup would help.
- **Provenance:** [`lookup-check-v4/provenance.json`](lookup-check-v4/provenance.json)
  records every input with its sha256 and source, the package versions, the
  hardware, and the commands.

## Rebuilding and verifying

A set is built in two steps:

1. **Training** turns the base model and the training data into `model.pt`
   ([`train_mac.py`](lookup-check-v4/train_mac.py), on an Apple GPU).
2. **Export** turns `model.pt` into the published files
   ([`export.py`](lookup-check-v4/export.py), on Linux).

The export is byte-for-byte reproducible. Training is not. Rerunning it with
the same script, data, seed, machine and packages gives a slightly different
`model.pt`, because GPU arithmetic isn't repeatable to the last bit. The
difference is far too small to change an answer, and the check below measures
it.

To rebuild a set and compare it with its release, you need Docker (linux/amd64)
and Python 3:

```bash
python3 verify.py lookup-check-v4
```

This downloads each input in `provenance.json` from its recorded URL and stops
if any sha256 differs. `--inputs DIR` uses local copies from DIR instead, where
it has them. It
builds `lookup-check-v4/Dockerfile`, whose base image is pinned by digest and
whose packages are installed from `requirements.txt` with `--require-hashes`,
and it runs the export there with no network. It then compares each output with
the sha256 in `provenance.json` and with the digest GitHub reports for the
release asset. It exits non-zero on any difference, and it removes its image
afterwards unless you pass `--keep-image`.

Public inputs are fetched from their source at a pinned revision rather than
copied here. `model.pt` is attached to the set's release.

To check a retrained `model.pt`:

```bash
python3 verify.py lookup-check-v4 --retrained <new model.pt>
```

This downloads `train.jsonl` from the release (or uses `--train-data FILE`) and
scores its first 2,000 messages with both weight files. It
passes when no `p_lookup` moves by more than 1e-4 and none crosses the 3% bar
Faberstead uses. A rerun of v4's training moved answers by at most 3.7e-6.

To update a set's export packages, edit `requirements.in`, then run
`python3 lock.py <set>` to rewrite `requirements.txt` with each wheel's sha256.

## Licence

This repository's code and the fine-tuned weights it publishes (`model.onnx`,
`model.pt`) are under the MIT licence in [`LICENSE`](LICENSE). They contain
BAAI/bge-small-en-v1.5 (MIT), and `train.jsonl`'s messages come from WildChat-1M
(ODC-BY 1.0). Their notices are in
[`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).

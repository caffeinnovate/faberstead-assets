# Third-party notices

The released model files contain work by others, under these terms.

## BAAI/bge-small-en-v1.5

- **In:** `model.onnx` and `model.pt` (fine-tuned from its weights), and
  `tokenizer.json` (its file, unchanged).
- **Source:** <https://huggingface.co/BAAI/bge-small-en-v1.5>, revision
  `5c38ec7c405ec4b44b94cc5a9bb96e735b38267a`.
- **Licence:** MIT. The model card names the licence and refers to
  FlagEmbedding's; the model repository has no licence file of its own. The text
  below is FlagEmbedding's `LICENSE` at commit
  `897baa67c0ffddbfccf4e6776ff55310d67809d4`
  (<https://github.com/FlagOpen/FlagEmbedding/blob/897baa67c0ffddbfccf4e6776ff55310d67809d4/LICENSE>,
  sha256 `587a673933425dbc36ec61268d3b954051b2d3ef3c9b322ede357976055ffdd5`).

```text
MIT License

Copyright (c) 2022 staoxiao

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## allenai/WildChat-1M

- **In:** `train.jsonl`, whose messages are first user turns from the dataset.
- **Source:** <https://huggingface.co/datasets/allenai/WildChat-1M>, shards
  `train-00011` to `train-00013` of 14.
- **Licence:** Open Data Commons Attribution License v1.0 (ODC-BY 1.0),
  <https://opendatacommons.org/licenses/by/1-0/>.
- **Attribution:** `train.jsonl` contains information from WildChat-1M, which is
  made available under the ODC Attribution License. Wenting Zhao, Xiang Ren,
  Jack Hessel, Claire Cardie, Yejin Choi and Yuntian Deng, "WildChat: 1M ChatGPT
  Interaction Logs in the Wild", ICLR 2024.

"""Check that a retrained model.pt behaves like the published one.

Usage: python equivalence.py <inputs> <retrained model.pt> <train.jsonl> [rows]

Training on Apple's GPU isn't bit-for-bit repeatable, so a retrain gives a different model.pt.
This scores the first [rows] (default 2000) messages of train.jsonl with both weight files and
passes when no answer moves by more than 1e-4 and none crosses the 3% bar Faberstead uses.
<inputs> is the same directory export.py reads (published model.pt and the base model's files).
"""
import json
import os
import sys

import torch
from torch import nn
from transformers import AutoConfig, AutoModel, AutoTokenizer

TOLERANCE, BAR = 1e-4, 0.03
inputs, retrained, data = sys.argv[1:4]
rows = int(sys.argv[4]) if len(sys.argv) > 4 else 2000
config = AutoConfig.from_pretrained(inputs)
tok = AutoTokenizer.from_pretrained(inputs)


class Head(nn.Module):
    def __init__(self, enc):
        super().__init__()
        self.enc = enc
        self.out = nn.Linear(enc.config.hidden_size, 1)

    def forward(self, input_ids, attention_mask):
        return self.out(self.enc(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state[:, 0]).squeeze(-1)


def load(path):
    model = Head(AutoModel.from_config(config))
    model.load_state_dict(torch.load(path, map_location='cpu', weights_only=True), strict=True)
    return model.eval()


published, candidate = load(os.path.join(inputs, 'model.pt')), load(retrained)
texts = [json.loads(line)['text'] for line, _ in zip(open(data), range(rows))]
worst, crossed = 0.0, 0
with torch.no_grad():
    for i in range(0, len(texts), 32):
        x = tok(texts[i:i + 32], truncation=True, max_length=128, padding=True, return_tensors='pt')
        a = torch.sigmoid(published(x['input_ids'], x['attention_mask']))
        b = torch.sigmoid(candidate(x['input_ids'], x['attention_mask']))
        worst = max(worst, (a - b).abs().max().item())
        crossed += int(((a >= BAR) != (b >= BAR)).sum())
ok = worst <= TOLERANCE and crossed == 0
print(f'{len(texts)} messages: largest change in p_lookup {worst:.2e} (tolerance {TOLERANCE:g}), '
      f'{crossed} crossed the {BAR:.0%} bar: {"equivalent" if ok else "NOT equivalent"}')
sys.exit(0 if ok else 1)

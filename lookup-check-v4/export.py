"""Export the trained lookup check (model.pt) to the published model.onnx and tokenizer.json.

Usage: python export.py <inputs> <out>

<inputs> holds model.pt from the training run, and config.json, tokenizer.json and
tokenizer_config.json from BAAI/bge-small-en-v1.5 at the revision in provenance.json.
The base model's weights aren't needed: model.pt replaces every one of them.
Runs offline. In this directory's Dockerfile the output is byte-identical to the release.
"""
import os
import sys

import torch
from torch import nn
from transformers import AutoConfig, AutoModel, AutoTokenizer

inputs, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
config = AutoConfig.from_pretrained(inputs)
tok = AutoTokenizer.from_pretrained(inputs)


class Head(nn.Module):
    """train_mac.py's model (CLS pooling, one linear output) plus a sigmoid, so the file returns p_lookup."""

    def __init__(self, enc):
        super().__init__()
        self.enc = enc
        self.out = nn.Linear(enc.config.hidden_size, 1)

    def forward(self, input_ids, attention_mask, token_type_ids):
        h = self.enc(input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids).last_hidden_state[:, 0]
        return torch.sigmoid(self.out(h).squeeze(-1))


model = Head(AutoModel.from_config(config))
model.load_state_dict(torch.load(os.path.join(inputs, 'model.pt'), map_location='cpu', weights_only=True), strict=True)
model.eval()

x = tok(['what is 2+2'], return_tensors='pt')
axes = {k: {0: 'batch', 1: 'tokens'} for k in ('input_ids', 'attention_mask', 'token_type_ids')}
torch.onnx.export(
    model, (x['input_ids'], x['attention_mask'], x['token_type_ids']), os.path.join(out, 'model.onnx'),
    input_names=['input_ids', 'attention_mask', 'token_type_ids'], output_names=['p_lookup'],
    dynamic_axes=axes | {'p_lookup': {0: 'batch'}}, opset_version=17, dynamo=False)
tok.backend_tokenizer.save(os.path.join(out, 'tokenizer.json'))

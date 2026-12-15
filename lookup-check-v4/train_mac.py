"""Retrain the built-in lookup check on the Mac's GPU (MPS); development set only.
Usage: python train_mac.py <variant>   (variants below). Writes out/<variant>/{model.pt, tokenizer files}
and out/dev-builtin-<variant>-{web,all}.json in probs.py's format."""
import json, math, os, random, sys, time
import torch
from torch import nn
from transformers import AutoModel, AutoTokenizer

VARIANTS = {
    'small-bce':     ('BAAI/bge-small-en-v1.5', 'cls', 'bce', 5e-5, 3),
    'small-logit':   ('BAAI/bge-small-en-v1.5', 'cls', 'logit', 5e-5, 3),
    'me5small-logit': ('intfloat/multilingual-e5-small', 'mean', 'logit', 5e-5, 3),
    'base-logit':    ('BAAI/bge-base-en-v1.5', 'cls', 'logit', 3e-5, 3),
    'me5base-logit': ('intfloat/multilingual-e5-base', 'mean', 'logit', 3e-5, 3),
}
name = sys.argv[1]
base, pooling, loss_kind, lr, epochs = VARIANTS[name]
here = os.path.dirname(os.path.abspath(__file__))
out = os.path.join(here, 'out', name); os.makedirs(out, exist_ok=True)
dev = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
torch.manual_seed(0); random.seed(0)

class Head(nn.Module):
    def __init__(self, enc, pooling):
        super().__init__(); self.enc = enc; self.pooling = pooling
        self.out = nn.Linear(enc.config.hidden_size, 1)
    def forward(self, input_ids, attention_mask, token_type_ids=None):
        h = self.enc(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        if self.pooling == 'cls':
            v = h[:, 0]
        else:
            m = attention_mask.unsqueeze(-1).to(h.dtype); v = (h * m).sum(1) / m.sum(1).clamp(min=1)
        return self.out(v).squeeze(-1)

tok = AutoTokenizer.from_pretrained(base)
model = Head(AutoModel.from_pretrained(base), pooling).to(dev)
data = [json.loads(l) for l in open(os.path.join(here, 'train.jsonl'))]
def target(y):
    if loss_kind == 'bce': return y
    y = min(max(y, 1e-4), 1 - 1e-4); return math.log(y / (1 - y))
batch = 32
steps = epochs * math.ceil(len(data) / batch)
opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.1)
loss_fn = nn.BCEWithLogitsLoss() if loss_kind == 'bce' else nn.MSELoss()
start = time.time(); step = 0
for epoch in range(epochs):
    random.shuffle(data); model.train()
    for i in range(0, len(data), batch):
        part = data[i:i + batch]
        x = tok([p['text'] for p in part], truncation=True, max_length=128, padding=True, return_tensors='pt').to(dev)
        y = torch.tensor([target(p['y']) for p in part], dtype=torch.float32, device=dev)
        loss = loss_fn(model(x['input_ids'], x['attention_mask']), y)
        loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step(); opt.zero_grad(); step += 1
        if step % 100 == 0: print(f'{name} epoch {epoch} step {step}/{steps} loss {loss.item():.4f} {time.time()-start:.0f}s', flush=True)
model.eval().cpu()
torch.save(model.state_dict(), os.path.join(out, 'model.pt')); tok.save_pretrained(out)
json.dump({'base': base, 'pooling': pooling, 'loss': loss_kind, 'lr': lr, 'epochs': epochs, 'seconds': time.time() - start},
          open(os.path.join(out, 'variant.json'), 'w'))
results = {'web': [], 'all': []}
with torch.no_grad():
    for r in map(json.loads, open(os.path.join(here, 'dev.jsonl'))):
        if 'text' not in r:
            results[r['cond']].append({'id': r['id'], 'structural': r['structural'], 'needed': r['needed']}); continue
        x = tok([r['text']], truncation=True, max_length=128, return_tensors='pt')
        results[r['cond']].append({'id': r['id'], 'p': torch.sigmoid(model(x['input_ids'], x['attention_mask'])).item()})
for cond, rows in results.items():
    json.dump(rows, open(os.path.join(here, 'out', f'dev-builtin-{name}-{cond}.json'), 'w'))
print(name, 'done', round(time.time() - start), 's', flush=True)

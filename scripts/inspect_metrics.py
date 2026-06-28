from __future__ import annotations
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
metrics = json.loads((ROOT / 'results' / 'metrics.json').read_text())
print('Configuration:', metrics.get('_config', {}))
for model, splits in metrics.items():
    if model.startswith('_'):
        continue
    print(f'\n{model.upper()}')
    for split in ['train', 'valid', 'test']:
        row = splits[split]
        print(f"  {split:5s}  AUC-PR={row['auc_pr']:.3f}  Acc={row['accuracy']:.3f}  Consistency={row['consistency']:.3f}  Loss={row['loss']:.3f}")

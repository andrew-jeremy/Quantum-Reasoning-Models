from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch
torch.set_num_threads(1)
from qcrm.data import generate_countries_dataset
from qcrm.train import run_all, save_metrics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--epochs', type=int, default=120)
    ap.add_argument('--noise', type=float, default=0.10)
    ap.add_argument('--seed', type=int, default=7)
    args = ap.parse_args()

    data_dir = ROOT / 'data'
    results_dir = ROOT / 'results'
    data_dir.mkdir(exist_ok=True)
    results_dir.mkdir(exist_ok=True)

    dataset = generate_countries_dataset(seed=args.seed, noise=args.noise)
    dataset.to_json(data_dir / 'countries_tiny.json')
    metrics = run_all(dataset, epochs=args.epochs, seed=args.seed)
    metrics['_config'] = {'epochs': args.epochs, 'noise': args.noise, 'seed': args.seed, 'benchmark': 'Countries-style S3 transitivity'}
    save_metrics(metrics, results_dir / 'metrics.json')
    print('Saved results/metrics.json')
    for model in ['distmult','gcn','qdkg']:
        print(model, metrics[model]['test'])

if __name__ == '__main__':
    main()

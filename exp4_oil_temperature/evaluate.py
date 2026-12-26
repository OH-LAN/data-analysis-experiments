"""Recompute the recorded held-out MAE before all-data fine-tuning."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from predict import BASE, load_models, predict_one_model


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir', type=Path, default=BASE / 'data')
    args = p.parse_args()
    torch.set_num_threads(2)
    x = np.load(args.data_dir / 'train_x.npy')
    y = np.load(args.data_dir / 'train_y.npy')
    va = np.random.default_rng(2026).permutation(len(x))[:2000]
    models = load_models(BASE / 'checkpoints/validation', validation=True)
    predictions = {}
    for kind, chunks in [('tcn', 16), ('ssm', 12)]:
        predictions[kind] = np.concatenate([
            predict_one_model(kind, *models[kind], x[ix])
            for ix in np.array_split(va, chunks)
        ])
    # The original grid-search calculation promoted weights to float64.
    mixed = np.float64(0.8)*predictions['tcn'] + np.float64(0.2)*predictions['ssm']
    result = {
        'validation_seed': 2026,
        'validation_samples': 2000,
        'tcn_mae': float(np.abs(predictions['tcn']-y[va]).mean()),
        'ssm_mae': float(np.abs(predictions['ssm']-y[va]).mean()),
        'ensemble_mae': float(np.abs(mixed-y[va]).mean()),
        'meaning': 'Validation checkpoint MAE before all-data fine-tuning; not hidden-test MAE.'
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()

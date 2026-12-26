"""Regenerate the submitted CSV from the supplied final checkpoints."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from training.train_tcn import TCN, features as tcn_features
from training.ssm_train import SSM, features as ssm_features
from validate_submission import validate

BASE = Path(__file__).resolve().parent


def load_models(folder, validation=False):
    models = {}
    for kind in ['tcn', 'ssm']:
        name = f'{kind}_best.pt' if validation else f'{kind}_final.pt'
        c = torch.load(Path(folder) / name, map_location='cpu', weights_only=False)
        model = TCN(c['nc']) if kind == 'tcn' else SSM(c['nc'])
        model.load_state_dict(c['state'])
        models[kind] = (model.eval(), c)
    return models


def predict_one_model(kind, model, c, x):
    if kind == 'tcn':
        z = tcn_features(x)
    else:
        z = (ssm_features(x) - c['zm']) / c['zs']
    with torch.no_grad():
        return model(torch.from_numpy(z)).numpy() * c['sd'] + c['mu']


def ensemble(models, x, weights):
    # Keep the original arithmetic order and float32 dtype.
    return sum(weights[k] * predict_one_model(k, *models[k], x)
               for k in ['tcn', 'ssm'])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir', type=Path, default=BASE / 'data')
    p.add_argument('--model-dir', type=Path, default=BASE / 'checkpoints/final')
    p.add_argument('--output', type=Path, default=BASE / 'generated/submission.csv')
    p.add_argument('--verify-reference', action='store_true')
    args = p.parse_args()
    torch.set_num_threads(2)
    models = load_models(args.model_dir)
    config = json.loads((args.model_dir / 'final_run.json').read_text(encoding='utf-8'))
    weights = config['weights']
    if set(weights) != {'tcn', 'ssm'} or not np.isclose(sum(weights.values()), 1):
        raise ValueError('Invalid ensemble weights in final_run.json.')
    template = args.data_dir / 'sample_submission.csv'
    with template.open(encoding='utf-8-sig', newline='') as f:
        reader = csv.reader(f)
        header = next(reader)
        ids = [row[0] for row in reader]
    test = np.load(args.data_dir / 'test_x.npy', mmap_mode='r')
    if test.shape != (3389, 168, 6) or len(ids) != 3389:
        raise ValueError('Expected 3389 independent test samples of shape (168, 6).')
    a = ensemble(models, np.asarray(test[:1]), weights)
    b = ensemble(models, np.asarray(test[:8]), weights)[:1]
    if not np.allclose(a, b, rtol=1e-5, atol=1e-5):
        raise RuntimeError('Prediction unexpectedly depends on batching.')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('w', encoding='utf-8', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(header)
        for offset in range(0, len(test), 128):
            pred = ensemble(models, np.asarray(test[offset:offset+128]), weights)
            if pred.shape != (min(128, len(test)-offset), 96) or not np.isfinite(pred).all():
                raise RuntimeError('Prediction has an invalid shape or non-finite values.')
            for j, row in enumerate(pred):
                writer.writerow([ids[offset+j]] + [format(float(v), '.6f') for v in row])
    result = validate(args.output, template)
    if args.verify_reference:
        reference = BASE / 'reference/submission.csv'
        same = args.output.read_bytes() == reference.read_bytes()
        result['identical_to_reference'] = same
        if not same:
            # Allow a reader to distinguish numerical portability from file identity.
            generated = np.loadtxt(args.output, delimiter=',', skiprows=1)[:, 1:]
            original = np.loadtxt(reference, delimiter=',', skiprows=1)[:, 1:]
            result['max_abs_difference_from_reference'] = float(np.abs(generated-original).max())
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()

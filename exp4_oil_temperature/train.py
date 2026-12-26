"""Run the original four training stages in an isolated run directory."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

BASE = Path(__file__).resolve().parent


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir', type=Path, default=BASE / 'data')
    p.add_argument('--run-dir', type=Path, default=BASE / 'runs/from_scratch')
    args = p.parse_args()
    data_dir, run_dir = args.data_dir.resolve(), args.run_dir.resolve()
    for name in ['train_x.npy', 'train_y.npy', 'test_x.npy', 'sample_submission.csv']:
        if not (data_dir/name).is_file():
            p.error(f'Missing data file: {data_dir/name}')
    if run_dir.exists():
        p.error('Run directory already exists; choose a new --run-dir.')
    (run_dir/'work').mkdir(parents=True)
    (run_dir/'outputs').mkdir()
    env = os.environ.copy()
    env['OILTEMP_DATA_DIR'] = str(data_dir)
    for stage in ['train_tcn.py', 'continue_tcn.py', 'ssm_train.py', 'finalize_submission.py']:
        print(f'Running {stage}', flush=True)
        with (run_dir/f'{Path(stage).stem}.log').open('w', encoding='utf-8') as log:
            process = subprocess.Popen(
                [sys.executable, '-u', str(BASE/'training'/stage)],
                cwd=run_dir, env=env, stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT, text=True, encoding='utf-8')
            for line in process.stdout:
                print(line, end='', flush=True)
                log.write(line)
                log.flush()
            code = process.wait()
            if code:
                raise SystemExit(f'{stage} failed with exit code {code}; see {log.name}')
    print(f'CSV: {run_dir / "outputs/submission.csv"}')
    print(f'Final models: {run_dir / "work"}')


if __name__ == '__main__':
    main()

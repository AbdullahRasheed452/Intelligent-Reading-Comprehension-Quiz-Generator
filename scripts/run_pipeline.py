from __future__ import annotations

import argparse
import subprocess
import sys


def run(cmd: list[str]) -> None:
    print('Running:', ' '.join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def main() -> None:
    p = argparse.ArgumentParser(description='End-to-end pipeline runner for Colab/local.')
    p.add_argument('--train-rows', type=int, default=4000)
    p.add_argument('--val-rows', type=int, default=1000)
    p.add_argument('--test-rows', type=int, default=1000)
    p.add_argument('--full-size', action='store_true')
    p.add_argument('--train-negatives-per-question', type=int, default=-1)
    p.add_argument('--vectorizer-max-features', type=int, default=12000)
    p.add_argument('--vectorizer-min-df', type=int, default=5)
    p.add_argument('--fit-text-sample-size', type=int, default=300000)
    p.add_argument('--python', type=str, default=sys.executable)
    p.add_argument('--use-gpu', action='store_true', help='Use GPU acceleration for supported training models when available.')
    p.add_argument('--prefer-gpu', action='store_true', help='Prefer GPU but automatically fall back to CPU when unavailable.')
    p.add_argument('--gpu-required', action='store_true', help='Fail pipeline if GPU acceleration is unavailable.')
    p.add_argument('--gpu-train-only', action='store_true', help='Use CPU preprocessing but require GPU for training/tuning.')
    args = p.parse_args()
    if args.prefer_gpu:
        args.use_gpu = True

    py = args.python
    if args.full_size:
        args.train_rows = -1
        args.val_rows = -1
        args.test_rows = -1
        args.vectorizer_max_features = 10000
        args.vectorizer_min_df = 8
        args.fit_text_sample_size = 400000
        args.train_negatives_per_question = -1

    run([py, 'scripts/make_eda_notebook.py'])
    run([py, 'scripts/run_eda.py'])
    preprocessing_cmd = [
        py,
        'src/preprocessing.py',
        '--max-train-rows', str(args.train_rows),
        '--max-val-rows', str(args.val_rows),
        '--max-test-rows', str(args.test_rows),
        '--train-negatives-per-question', str(args.train_negatives_per_question),
        '--vectorizer-max-features', str(args.vectorizer_max_features),
        '--vectorizer-min-df', str(args.vectorizer_min_df),
        '--fit-text-sample-size', str(args.fit_text_sample_size),
    ]
    if args.gpu_required and not args.gpu_train_only:
        preprocessing_cmd.append('--gpu-required')
    elif args.use_gpu and not args.gpu_train_only:
        preprocessing_cmd.append('--use-gpu')
    run(preprocessing_cmd)
    model_cmd = [py, 'src/model_a_train.py', '--processed-dir', 'data/processed', '--out-dir', 'models/model_a/traditional']
    if args.use_gpu:
        model_cmd.append('--use-gpu')
    if args.gpu_required or args.gpu_train_only:
        model_cmd.append('--gpu-required')
    run(model_cmd)
    if args.gpu_required or args.gpu_train_only:
        run([py, 'src/tune.py', '--gpu-required'])
    elif args.use_gpu:
        run([py, 'src/tune.py', '--use-gpu'])
    else:
        run([py, 'src/tune.py'])
    # Keep classifier diagnostics optional; rubric-aligned generation evaluation is in evaluate_generation.py.
    run([py, 'src/evaluate.py', '--processed-dir', 'data/processed', '--model-dir', 'models/model_a/traditional', '--output', 'reports/test_metrics.json'])
    run([py, 'src/evaluate_generation.py'])
    run([py, 'src/model_b_train.py'])
    run([py, 'src/model_b_evaluate.py'])
    if not (args.gpu_required or args.gpu_train_only):
        run([py, 'src/inference.py', '--processed-dir', 'data/processed', '--model-dir', 'models/model_a/traditional', '--output', 'reports/inference_demo.json'])
    else:
        print('Skipping inference demo in GPU-required mode (depends on CPU-only ensemble artifact).', flush=True)
    print('Pipeline complete.')


if __name__ == '__main__':
    main()

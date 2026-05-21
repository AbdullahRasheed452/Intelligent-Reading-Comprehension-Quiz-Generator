"""Compatibility entry point required by the project folder structure."""

from __future__ import annotations

try:
    from src.model_a import parse_args, run_all
except ModuleNotFoundError:
    from model_a import parse_args, run_all


if __name__ == "__main__":
    args = parse_args()
    run_all(
        args.processed_dir,
        args.out_dir,
        use_gpu=args.use_gpu or args.gpu_required,
        gpu_required=args.gpu_required,
    )

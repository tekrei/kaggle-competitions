import argparse
from pathlib import Path


def parse_script_args(description, default_folds=None, argv=None):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--output-dir", type=Path, default=Path("."))
    parser.add_argument("--seed", type=int, default=4242)
    if default_folds is not None:
        parser.add_argument("--folds", type=int, default=default_folds)

    args = parser.parse_args(argv)
    if default_folds is not None and args.folds < 2:
        parser.error("--folds must be at least 2")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    return args

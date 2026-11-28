import argparse

from .config import CONFIG
from .models import MODELS


def cmd_train(args):
    from .train import train

    kwargs = {}
    if args.epochs and args.model in ("distill", "lag-nn"):
        kwargs["epochs"] = args.epochs
    if args.n_estimators and args.model in ("gbdt", "lag-lgbm"):
        kwargs["n_estimators"] = args.n_estimators

    train(args.model, data_dir=args.data_dir, rows=args.rows, partitions=args.partitions,
          out=args.out, **kwargs)


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="js-forecast",
        description="Train and score models for Jane Street Real-Time Market Data Forecasting.")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("train", help="train on a sample, score on the last dates and save the model")
    p.add_argument("--model", required=True, choices=list(MODELS))
    p.add_argument("--data-dir", help=f"competition data folder (default: {CONFIG.data_dir})")
    p.add_argument("--rows", type=int, default=CONFIG.rows_per_partition,
                   help="rows sampled per partition, 0 for all of them")
    p.add_argument("--partitions", type=int, nargs="+", help="which of the 10 partitions to use (default: all)")
    p.add_argument("--epochs", type=int, help="epochs for the neural models")
    p.add_argument("--n-estimators", type=int, help="trees for the boosted models")
    p.add_argument("--out", default="models")
    p.set_defaults(func=cmd_train)

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()

"""Command-line interface; heavy dependencies load only for the selected command."""

import argparse


def main(argv=None):
    parser = argparse.ArgumentParser(description="Retinal image grading workflows")
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("train", help="Train and evaluate an image classifier")
    train.add_argument("--config", required=True)
    train.add_argument("--fast-dev-run", action="store_true", help="One batch per stage; no saved results")
    extract = commands.add_parser("extract", help="Extract deterministic image features")
    extract.add_argument("--config", required=True)
    extract.add_argument("--checkpoint", required=True)
    extract.add_argument("--output", default="outputs/features")
    ml = commands.add_parser("train-ml", help="Cross-validate a feature classifier")
    ml.add_argument("--features", required=True)
    ml.add_argument("--output", default="outputs/ml")
    ml.add_argument("--folds", type=int, default=5)
    ml.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    if args.command == "train":
        from .workflows import train_image
        train_image(args.config, fast_dev_run=args.fast_dev_run)
    elif args.command == "extract":
        from .workflows import extract_features
        extract_features(args.config, args.checkpoint, args.output)
    else:
        from .ml import train_feature_model
        train_feature_model(args.features, args.output, folds=args.folds, seed=args.seed)


if __name__ == "__main__":
    main()

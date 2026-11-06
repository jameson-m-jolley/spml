import argparse
import kagglehub
import pandas as pd

from poly import run as run_poly
from baze import run as run_baze


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run training, prediction, polynomial regression, or Bayesian demand forecasting."
    )

    group = parser.add_mutually_exclusive_group(required=True)

    group.add_argument(
        "--train",
        action="store_true",
        help="Run the training pipeline on the downloaded dataset."
    )

    group.add_argument(
        "--predict",
        action="store_true",
        help="Run the prediction pipeline."
    )

    group.add_argument(
        "--poly",
        action="store_true",
        help="Run polynomial regression demand forecast."
    )

    group.add_argument(
        "--baze",
        action="store_true",
        help="Run Bayesian ridge regression demand forecast."
    )

    parser.add_argument(
        "--degree",
        type=int,
        default=1,
        help="Polynomial degree for --poly (default: 1).",
    )

    parser.add_argument(
        "--target",
        type=str,
        default=None,
        help="Target column to forecast (for --poly / --baze).",
    )

    parser.add_argument(
        "--date",
        type=str,
        default=None,
        help="Date column (for --poly / --baze).",
    )

    parser.add_argument(
        "--test-size",
        type=float,
        default=0.2,
        help="Test fraction for --poly / --baze (default: 0.2).",
    )

    parser.add_argument(
        "--alpha-init",
        type=float,
        default=1.0,
        help="Initial alpha (weight precision) for --baze (default: 1.0).",
    )

    parser.add_argument(
        "--lambda-init",
        type=float,
        default=15.0,
        help="Initial lambda (noise precision for BayesianRidge / L2 alpha for Ridge) (default: 15.0).",
    )

    parser.add_argument(
        "--model",
        type=str,
        default="baze",
        choices=["baze", "ridge"],
        help="Model for --baze: baze (BayesianRidge) or ridge (Ridge regression).",
    )

    parser.add_argument(
        "--plot",
        action="store_true",
        help="Show and save forecast plots (for --poly / --baze).",
    )

    return parser.parse_args()


def main():
    args = parse_args()
    print(f"Arguments received: {args}")

    if args.train:
        print("Executing training pipeline...")
        path = kagglehub.dataset_download("hetulparmar/inventory-management-dataset")
        print("Path to dataset files:", path)

        file_path = path + "/ML-Dataset.csv"
        df = pd.read_csv(file_path)
        print("First 5 records:")
        print(df.head())

    elif args.predict:
        print("Executing prediction pipeline...")

    elif args.poly:
        run_poly(
            degree=args.degree,
            target_col=args.target,
            date_col=args.date,
            test_size=args.test_size,
            plot=args.plot,
        )

    elif args.baze:
        run_baze(
            target_col=args.target,
            date_col=args.date,
            test_size=args.test_size,
            alpha_init=args.alpha_init,
            lambda_init=args.lambda_init,
            model=args.model,
            plot=args.plot,
        )


if __name__ == "__main__":
    main()

import argparse
import kagglehub
import pandas as pd
from markov import markov

from poly import run as run_poly
from baze import run as run_baze
from lstm import run as run_lstm



DATE_COL = "Date"
TARGET_COL = "Units Ordered"


def load_and_clean(target_col=None, date_col=None, test_size=0.2):
    if target_col is None:
        target_col = TARGET_COL
    if date_col is None:
        date_col = DATE_COL

    path = kagglehub.dataset_download("anirudhchauhan/retail-store-inventory-forecasting-dataset")
    file_path = path + "/retail_store_inventory.csv"
    df = pd.read_csv(file_path)

    # Parse dates
    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
    df = df.dropna(subset=[date_col])

    # One hot encode Category and Region
    df = pd.get_dummies(df, columns=["Category", "Region"], prefix=["cat", "reg"])

    # Split into subsets based on Product ID (preserve per-product time order)
    products = {}
    for pid, grp in df.groupby("Product ID"):
        grp = grp.sort_values(date_col).reset_index(drop=True)
        n = len(grp)
        split_idx = max(1, int(n * (1 - test_size)))
        train = grp.iloc[:split_idx].copy()
        test = grp.iloc[split_idx:].copy()
        # Drop identifiers and non-feature string columns from each split
        drop_cols = ["Store ID", "Product ID", "Weather Condition", "Seasonality", "Demand Forecast", date_col]
        train = train.drop(columns=[c for c in drop_cols if c in train.columns])
        test = test.drop(columns=[c for c in drop_cols if c in test.columns])
        products[pid] = [("train", train), ("test", test)]

    return products



  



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
        "--markov",
        action="store_true",
        help="Run polynomial regression demand forecast."
    )

    group.add_argument(
        "--baze",
        action="store_true",
        help="Bayesian ridge regression demand forecast."
    )

    group.add_argument(
        "--lstm",
        action="store_true",
        help="Small LSTM units ordered forecast."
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
        "--lookback",
        type=int,
        default=7,
        help="LSTM lookback window in days (default: 7).",
    )

    parser.add_argument(
        "--hidden",
        type=int,
        default=32,
        help="LSTM hidden size (default: 32).",
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=50,
        help="LSTM training epochs (default: 50).",
    )

    parser.add_argument(
        "--lr",
        type=float,
        default=1e-3,
        help="LSTM learning rate (default: 1e-3).",
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=64,
        help="LSTM batch size (default: 64).",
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
        path = kagglehub.dataset_download("anirudhchauhan/retail-store-inventory-forecasting-dataset")
        print("Path to dataset files:", path)

        file_path = path + "/retail_store_inventory.csv"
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
    elif args.markov:
        m = markov()
        m.load_and_clean_data()
        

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
    elif args.lstm:
        run_lstm(
            lookback=args.lookback,
            hidden=args.hidden,
            epochs=args.epochs,
            lr=args.lr,
            batch_size=args.batch_size,
            plot=args.plot,
        )


if __name__ == "__main__":
    main()

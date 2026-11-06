import argparse
import kagglehub
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import BayesianRidge, Ridge
from sklearn.metrics import mean_squared_error, r2_score


DATE_COL = "OrderDate"
TARGET_COL = "OrderItemQuantity"


def load_dataset(target_col=None, date_col=None):
    if target_col is None:
        target_col = TARGET_COL
    if date_col is None:
        date_col = DATE_COL

    path = kagglehub.dataset_download("hetulparmar/inventory-management-dataset")
    file_path = path + "/ML-Dataset.csv"
    df = pd.read_csv(file_path)

    # Parse dates
    df[date_col] = pd.to_datetime(df[date_col], format="%d-%b-%y", errors="coerce")
    df = df.dropna(subset=[date_col])

    # Only shipped orders represent real fulfilled customer demand
    if "Status" in df.columns:
        df = df[df["Status"] == "Shipped"].copy()

    # Aggregate to daily total demand
    daily = (
        df.groupby(date_col)
        .agg(
            daily_demand=(target_col, "sum"),
            order_count=(target_col, "count"),
            avg_unit_price=("PerUnitPrice", "mean"),
            avg_list_price=("ProductListPrice", "mean"),
            avg_standard_cost=("ProductStandardCost", "mean"),
            total_profit=("Profit", "sum"),
        )
        .reset_index()
        .sort_values(date_col)
        .reset_index(drop=True)
    )

    # Calendar features
    daily["month"] = daily[date_col].dt.month
    daily["day_of_week"] = daily[date_col].dt.day_of_week
    daily["day_of_month"] = daily[date_col].dt.day
    daily["quarter"] = daily[date_col].dt.quarter
    daily["is_weekend"] = (daily[date_col].dt.day_of_week >= 5).astype(int)
    daily["day_index"] = np.arange(len(daily))

    # Lag features
    daily["lag_1"] = daily["daily_demand"].shift(1)
    daily["lag_7"] = daily["daily_demand"].shift(7)

    # Rolling features
    daily["roll_7_mean"] = daily["daily_demand"].rolling(window=7, min_periods=1).mean()
    daily["roll_7_std"] = daily["daily_demand"].rolling(window=7, min_periods=1).std()

    feature_cols = [
        "day_index", "month", "day_of_week", "day_of_month", "quarter", "is_weekend",
        "order_count", "avg_unit_price", "avg_list_price", "avg_standard_cost",
        "total_profit", "lag_1", "lag_7", "roll_7_mean", "roll_7_std",
    ]

    model_df = daily[feature_cols + ["daily_demand"]].dropna().reset_index(drop=True)

    X = model_df[feature_cols].to_numpy(dtype=float)
    y = model_df["daily_demand"].to_numpy(dtype=float)

    return X, y, target_col, date_col, daily, model_df, feature_cols


def run(target_col=TARGET_COL, date_col=DATE_COL, test_size=0.2, alpha_init=1.0, lambda_init=15.0, model="baze", plot=False):
    X, y, target_col, date_col, daily, model_df, feature_cols = load_dataset(
        target_col=target_col, date_col=date_col
    )

    n = len(X)
    split_idx = int(n * (1 - test_size))
    X_train, X_test = X[:split_idx], X[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]

    if model == "ridge":
        mdl = Ridge(alpha=lambda_init)
        mdl.fit(X_train, y_train)
        y_pred = mdl.predict(X_test)
        y_std = None
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        r2 = r2_score(y_test, y_pred)

        print(f"Target column: {target_col} (daily shipped demand)")
        print(f"Date column: {date_col}")
        print(f"Model: Ridge (L2 alpha={lambda_init})")
        print(f"Features: {len(feature_cols)}")
        print(f"Train samples: {len(X_train)}, Test samples: {len(X_test)}")
        print(f"Test RMSE: {rmse:.4f}")
        print(f"Test R^2:  {r2:.4f}")

        n_forecast = 10
        last_row = model_df.iloc[-1][feature_cols].copy()
        future_rows = []
        last_date = daily[date_col].iloc[-1]

        current_y = y[-1]
        for i in range(1, n_forecast + 1):
            next_date = last_date + pd.Timedelta(days=i)
            feat = last_row.copy()
            feat["day_index"] = model_df["day_index"].iloc[-1] + i
            feat["month"] = next_date.month
            feat["day_of_week"] = next_date.day_of_week
            feat["day_of_month"] = next_date.day
            feat["quarter"] = next_date.quarter
            feat["is_weekend"] = int(next_date.day_of_week >= 5)
            feat["lag_1"] = current_y
            feat["lag_7"] = y[-7] if len(y) >= 7 else current_y
            feat["roll_7_mean"] = y[-7:].mean() if len(y) >= 7 else current_y
            feat["roll_7_std"] = y[-7:].std() if len(y) >= 7 else 0.0
            future_rows.append(feat)
            current_y = float(mdl.predict(feat.to_numpy(dtype=float).reshape(1, -1))[0])

        X_future = np.array([r.to_numpy(dtype=float) for r in future_rows])
        y_future = mdl.predict(X_future)
        y_future_std = None

        print("\nNext 10 forecasted demand values:")
        for i, v in enumerate(y_future, 1):
            print(f"  day+{i}: {v:.2f}")

        if plot:
            plt.figure(figsize=(14, 6))

            plt.plot(range(len(daily)), daily["daily_demand"], label="Actual demand", color="steelblue", alpha=0.7)

            y_train_pred = mdl.predict(X_train)
            plt.plot(range(len(X_train)), y_train_pred, label="Train fit", color="green", alpha=0.7)

            test_start = len(X_train)
            plt.plot(range(test_start, test_start + len(X_test)), y_pred, label="Test fit", color="orange", alpha=0.8)

            future_start = len(daily)
            plt.plot(range(future_start, future_start + n_forecast), y_future, label="Forecast", color="red", linestyle="--", marker="o")

            plt.axvline(x=test_start, color="gray", linestyle=":", alpha=0.5, label="Train/Test split")
            plt.xlabel("Day")
            plt.ylabel("Daily Shipped Demand")
            plt.title(f"Ridge Regression Demand Forecast (alpha={lambda_init})")
            plt.legend()
            plt.grid(True, alpha=0.3)
            plt.tight_layout()
            plt.savefig("baze_forecast.png", dpi=150)
            print("Saved plot to baze_forecast.png")

    else:
        mdl = BayesianRidge(alpha_init=alpha_init, lambda_init=lambda_init)
        mdl.fit(X_train, y_train)

        y_pred, y_std = mdl.predict(X_test, return_std=True)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        r2 = r2_score(y_test, y_pred)

        print(f"Target column: {target_col} (daily shipped demand)")
        print(f"Date column: {date_col}")
        print(f"Model: BayesianRidge (alpha_init={alpha_init}, lambda_init={lambda_init})")
        print(f"Features: {len(feature_cols)}")
        print(f"Train samples: {len(X_train)}, Test samples: {len(X_test)}")
        print(f"Test RMSE: {rmse:.4f}")
        print(f"Test R^2:  {r2:.4f}")
        print(f"Learned alpha (weight precision): {mdl.alpha_:.4f}")
        print(f"Learned lambda (noise precision): {mdl.lambda_:.4f}")

        n_forecast = 10
        last_row = model_df.iloc[-1][feature_cols].copy()
        future_rows = []
        last_date = daily[date_col].iloc[-1]

        current_y = y[-1]
        for i in range(1, n_forecast + 1):
            next_date = last_date + pd.Timedelta(days=i)
            feat = last_row.copy()
            feat["day_index"] = model_df["day_index"].iloc[-1] + i
            feat["month"] = next_date.month
            feat["day_of_week"] = next_date.day_of_week
            feat["day_of_month"] = next_date.day
            feat["quarter"] = next_date.quarter
            feat["is_weekend"] = int(next_date.day_of_week >= 5)
            feat["lag_1"] = current_y
            feat["lag_7"] = y[-7] if len(y) >= 7 else current_y
            feat["roll_7_mean"] = y[-7:].mean() if len(y) >= 7 else current_y
            feat["roll_7_std"] = y[-7:].std() if len(y) >= 7 else 0.0
            future_rows.append(feat)
            current_y, _ = mdl.predict(feat.to_numpy(dtype=float).reshape(1, -1), return_std=True)
            current_y = float(current_y[0])

        X_future = np.array([r.to_numpy(dtype=float) for r in future_rows])
        y_future, y_future_std = mdl.predict(X_future, return_std=True)

        print("\nNext 10 forecasted demand values (± std):")
        for i, (v, s) in enumerate(zip(y_future, y_future_std), 1):
            print(f"  day+{i}: {v:.2f} ± {s:.2f}")

        if plot:
            plt.figure(figsize=(14, 6))

            plt.plot(range(len(daily)), daily["daily_demand"], label="Actual demand", color="steelblue", alpha=0.7)

            y_train_pred, y_train_std = mdl.predict(X_train, return_std=True)
            plt.plot(range(len(X_train)), y_train_pred, label="Train fit", color="green", alpha=0.7)
            plt.fill_between(
                range(len(X_train)),
                y_train_pred - y_train_std,
                y_train_pred + y_train_std,
                color="green", alpha=0.2, label="Train ±1 std"
            )

            test_start = len(X_train)
            plt.plot(range(test_start, test_start + len(X_test)), y_pred, label="Test fit", color="orange", alpha=0.8)
            plt.fill_between(
                range(test_start, test_start + len(X_test)),
                y_pred - y_std,
                y_pred + y_std,
                color="orange", alpha=0.3, label="Test ±1 std"
            )

            future_start = len(daily)
            plt.plot(range(future_start, future_start + n_forecast), y_future, label="Forecast", color="red", linestyle="--", marker="o")
            plt.fill_between(
                range(future_start, future_start + n_forecast),
                y_future - y_future_std,
                y_future + y_future_std,
                color="red", alpha=0.3, label="Forecast ±1 std"
            )

            plt.axvline(x=test_start, color="gray", linestyle=":", alpha=0.5, label="Train/Test split")
            plt.xlabel("Day")
            plt.ylabel("Daily Shipped Demand")
            plt.title(f"Bayesian Ridge Demand Forecast (lambda_init={lambda_init})")
            plt.legend()
            plt.grid(True, alpha=0.3)
            plt.tight_layout()
            plt.savefig("baze_forecast.png", dpi=150)
            print("Saved plot to baze_forecast.png")


def main():
    parser = argparse.ArgumentParser(
        description="Bayesian ridge / Ridge regression demand forecast on the inventory dataset."
    )
    parser.add_argument("--target", type=str, default=TARGET_COL, help=f"Target column (default: {TARGET_COL}).")
    parser.add_argument("--date", type=str, default=DATE_COL, help=f"Date column (default: {DATE_COL}).")
    parser.add_argument("--test-size", type=float, default=0.2, help="Test fraction (default: 0.2).")
    parser.add_argument("--alpha-init", type=float, default=1.0, help="Initial alpha (weight precision) for BayesianRidge.")
    parser.add_argument("--lambda-init", type=float, default=15.0, help="Initial lambda (noise precision for BayesianRidge / L2 alpha for Ridge).")
    parser.add_argument("--model", type=str, default="baze", choices=["baze", "ridge"], help="Model to use: baze (BayesianRidge) or ridge (Ridge).")
    parser.add_argument("--plot", action="store_true", help="Show and save a forecast plot.")
    args = parser.parse_args()
    run(target_col=args.target, date_col=args.date, test_size=args.test_size,
        alpha_init=args.alpha_init, lambda_init=args.lambda_init, model=args.model, plot=args.plot)


if __name__ == "__main__":
    main()

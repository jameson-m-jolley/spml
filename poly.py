import argparse
import kagglehub
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.pipeline import Pipeline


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
        "day_index", "month", "day_of_week", "lag_1", "roll_7_mean",
    ]

    model_df = daily[feature_cols + ["daily_demand"]].dropna().reset_index(drop=True)

    X = model_df[feature_cols].to_numpy(dtype=float)
    y = model_df["daily_demand"].to_numpy(dtype=float)

    return X, y, target_col, date_col, daily, model_df, feature_cols


def run(degree=1, target_col=TARGET_COL, date_col=DATE_COL, test_size=0.2, plot=False):
    X, y, target_col, date_col, daily, model_df, feature_cols = load_dataset(
        target_col=target_col, date_col=date_col
    )

    n = len(X)
    split_idx = int(n * (1 - test_size))
    X_train, X_test = X[:split_idx], X[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]

    # Scale features before polynomial expansion to avoid overflow
    # Ridge regularization prevents overfitting on small sample size
    model = Pipeline([
        ("scaler", StandardScaler()),
        ("poly", PolynomialFeatures(degree=degree)),
        ("regressor", Ridge(alpha=10.0)),
    ])
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)

    print(f"Target column: {target_col} (daily shipped demand)")
    print(f"Date column: {date_col}")
    print(f"Polynomial degree: {degree}")
    print(f"Features: {len(feature_cols)}")
    print(f"Train samples: {len(X_train)}, Test samples: {len(X_test)}")
    print(f"Test RMSE: {rmse:.4f}")
    print(f"Test R^2:  {r2:.4f}")

    # Forecast next n days beyond observed range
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
        feat["lag_1"] = current_y
        feat["roll_7_mean"] = y[-5:].mean() if len(y) >= 5 else current_y
        future_rows.append(feat)
        current_y = model.predict(feat.to_numpy(dtype=float).reshape(1, -1))[0]

    X_future = np.array([r.to_numpy(dtype=float) for r in future_rows])
    y_future = model.predict(X_future)

    print("\nNext 10 forecasted demand values:")
    for i, v in enumerate(y_future, 1):
        print(f"  day+{i}: {v:.2f}")

    if plot:
        plt.figure(figsize=(14, 6))

        plt.plot(range(len(daily)), daily["daily_demand"], label="Actual demand", color="steelblue", alpha=0.7)

        y_train_pred = model.predict(X_train)
        plt.plot(range(len(X_train)), y_train_pred, label="Train fit", color="green", alpha=0.7)

        test_start = len(X_train)
        plt.plot(range(test_start, test_start + len(X_test)), y_pred, label="Test fit", color="orange", alpha=0.8)

        future_start = len(daily)
        plt.plot(range(future_start, future_start + n_forecast), y_future, label="Forecast", color="red", linestyle="--", marker="o")

        plt.axvline(x=test_start, color="gray", linestyle=":", alpha=0.5, label="Train/Test split")
        plt.xlabel("Day")
        plt.ylabel("Daily Shipped Demand")
        plt.title(f"Polynomial Regression Demand Forecast (degree={degree})")
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig("poly_forecast.png", dpi=150)
        print("Saved plot to poly_forecast.png")


def main():
    parser = argparse.ArgumentParser(
        description="Polynomial regression demand forecast on the inventory dataset."
    )
    parser.add_argument("--degree", type=int, default=3, help="Polynomial degree (default: 3).")
    parser.add_argument("--target", type=str, default=TARGET_COL, help=f"Target column (default: {TARGET_COL}).")
    parser.add_argument("--date", type=str, default=DATE_COL, help=f"Date column (default: {DATE_COL}).")
    parser.add_argument("--test-size", type=float, default=0.2, help="Test fraction (default: 0.2).")
    parser.add_argument("--plot", action="store_true", help="Show and save a forecast plot.")
    args = parser.parse_args()
    run(degree=args.degree, target_col=args.target, date_col=args.date, test_size=args.test_size, plot=args.plot)


if __name__ == "__main__":
    main()

import argparse
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import BayesianRidge, Ridge
from sklearn.metrics import mean_squared_error, r2_score

TARGET_COL = "Units Ordered"


def _build_xy(grp, target_col, base_feature_cols):
    """Build X/y for a single product's time-ordered frame, computing lags within that product only."""
    grp = grp.copy()
    grp["lag_1"] = grp[target_col].shift(1)
    grp["lag_7"] = grp[target_col].shift(7)
    grp["roll_7_mean"] = grp[target_col].rolling(window=7, min_periods=1).mean()
    grp["roll_7_std"] = grp[target_col].rolling(window=7, min_periods=1).std()
    grp = grp.dropna()
    cols = base_feature_cols + ["lag_1", "lag_7", "roll_7_mean", "roll_7_std"]
    X = grp[cols].to_numpy(dtype=float)
    y = grp[target_col].to_numpy(dtype=float)
    return X, y


def run(target_col=None, date_col=None, test_size=0.2, alpha_init=1.0, lambda_init=15.0, model="baze", plot=False):
    from main import load_and_clean

    if target_col is None:
        target_col = TARGET_COL
    if date_col is None:
        date_col = "Date"

    products = load_and_clean(target_col=target_col, date_col=date_col, test_size=test_size)

    sample_train = products[next(iter(products))][0][1]
    base_feature_cols = [c for c in sample_train.columns if c not in (target_col, "Demand Forecast")]

    X_train_parts, y_train_parts = [], []
    X_test_parts, y_test_parts = [], []
    last_train_rows = {}
    for pid, splits in products.items():
        train_grp = splits[0][1]
        test_grp = splits[1][1]
        X_tr, y_tr = _build_xy(train_grp, target_col, base_feature_cols)
        X_te, y_te = _build_xy(test_grp, target_col, base_feature_cols)
        if len(X_tr) == 0 or len(X_te) == 0:
            continue
        X_train_parts.append(X_tr)
        y_train_parts.append(y_tr)
        X_test_parts.append(X_te)
        y_test_parts.append(y_te)
        last_train_rows[pid] = train_grp.iloc[-1]

    if not X_train_parts:
        raise ValueError("No training data available after per-product split.")

    X_train = np.vstack(X_train_parts)
    y_train = np.concatenate(y_train_parts)
    X_test = np.vstack(X_test_parts)
    y_test = np.concatenate(y_test_parts)

    if model == "ridge":
        mdl = Ridge(alpha=lambda_init)
        mdl.fit(X_train, y_train)
        y_pred = mdl.predict(X_test)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        r2 = r2_score(y_test, y_pred)

        print(f"Target column: {target_col} (per-product daily units ordered)")
        print(f"Date column: {date_col}")
        print(f"Model: Ridge (L2 alpha={lambda_init})")
        print(f"Features: {len(base_feature_cols) + 4} ({len(base_feature_cols)} base + 4 lags/rolling)")
        print(f"Products: {len(X_train_parts)}")
        print(f"Train samples: {len(X_train)}, Test samples: {len(X_test)}")
        print(f"Test RMSE: {rmse:.4f}")
        print(f"Test R^2:  {r2:.4f}")

        forecasts = []
        for pid, row in last_train_rows.items():
            r = row.copy()
            r["lag_1"] = r[target_col]
            r["lag_7"] = r[target_col]
            r["roll_7_mean"] = r[target_col]
            r["roll_7_std"] = 0.0
            X_next = r[base_feature_cols + ["lag_1", "lag_7", "roll_7_mean", "roll_7_std"]].to_numpy(dtype=float).reshape(1, -1)
            forecasts.append(float(mdl.predict(X_next)[0]))
        if forecasts:
            print(f"\nNext-step units ordered forecast (mean across {len(forecasts)} products): {np.mean(forecasts):.2f}")

        if plot:
            plt.figure(figsize=(14, 6))
            plt.plot(range(len(y_test)), y_test, label="Actual units ordered", color="steelblue", alpha=0.7)
            plt.plot(range(len(y_pred)), y_pred, label="Predicted units ordered", color="orange", alpha=0.8)
            plt.xlabel("Test sample")
            plt.ylabel("Daily Units Ordered")
            plt.title(f"Ridge Regression Units Ordered Forecast (alpha={lambda_init}, per-product)")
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

        print(f"Target column: {target_col} (per-product daily units ordered)")
        print(f"Date column: {date_col}")
        print(f"Model: BayesianRidge (alpha_init={alpha_init}, lambda_init={lambda_init})")
        print(f"Features: {len(base_feature_cols) + 4} ({len(base_feature_cols)} base + 4 lags/rolling)")
        print(f"Products: {len(X_train_parts)}")
        print(f"Train samples: {len(X_train)}, Test samples: {len(X_test)}")
        print(f"Test RMSE: {rmse:.4f}")
        print(f"Test R^2:  {r2:.4f}")
        print(f"Learned alpha (weight precision): {mdl.alpha_:.4f}")
        print(f"Learned lambda (noise precision): {mdl.lambda_:.4f}")

        forecasts = []
        for pid, row in last_train_rows.items():
            r = row.copy()
            r["lag_1"] = r[target_col]
            r["lag_7"] = r[target_col]
            r["roll_7_mean"] = r[target_col]
            r["roll_7_std"] = 0.0
            X_next = r[base_feature_cols + ["lag_1", "lag_7", "roll_7_mean", "roll_7_std"]].to_numpy(dtype=float).reshape(1, -1)
            forecasts.append(float(mdl.predict(X_next)[0]))
        if forecasts:
            print(f"\nNext-step units ordered forecast (mean across {len(forecasts)} products): {np.mean(forecasts):.2f}")

        if plot:
            plt.figure(figsize=(14, 6))
            plt.plot(range(len(y_test)), y_test, label="Actual units ordered", color="steelblue", alpha=0.7)
            plt.plot(range(len(y_pred)), y_pred, label="Predicted units ordered", color="orange", alpha=0.8)
            plt.fill_between(range(len(y_pred)), y_pred - y_std, y_pred + y_std, color="orange", alpha=0.3, label="Test ±1 std")
            plt.xlabel("Test sample")
            plt.ylabel("Daily Units Ordered")
            plt.title(f"Bayesian Ridge Units Ordered Forecast (lambda_init={lambda_init}, per-product)")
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
    parser.add_argument("--date", type=str, default="Date", help="Date column (default: Date).")
    parser.add_argument("--test-size", type=float, default=0.2, help="Test fraction (default: 0.2).")
    parser.add_argument("--alpha-init", type=float, default=1.0, help="Initial alpha (weight precision) for BayesianRidge.")
    parser.add_argument("--lambda-init", type=float, default=15.0, help="Initial lambda (noise precision for BayesianRidge / L2 alpha for Ridge).")
    parser.add_argument("--model", type=str, default="baze", choices=["baze", "ridge"], help="Model to use: baze (BayesianRidge) or ridge.")
    parser.add_argument("--plot", action="store_true", help="Show and save a forecast plot.")
    args = parser.parse_args()
    run(target_col=args.target, date_col=args.date, test_size=args.test_size,
        alpha_init=args.alpha_init, lambda_init=args.lambda_init, model=args.model, plot=args.plot)


if __name__ == "__main__":
    main()

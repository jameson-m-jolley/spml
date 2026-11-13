import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score


class SmallLSTM(nn.Module):
    def __init__(self, input_size, hidden=32):
        super().__init__()
        self.lstm = nn.LSTM(input_size=input_size, hidden_size=hidden, num_layers=1, batch_first=True)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        last = out[:, -1, :]
        return self.head(last).squeeze(-1)


def make_sequences(df, target_col, lookback=7):
    feats = [c for c in df.columns if c != target_col]
    X, y = [], []
    vals = df[feats].values.astype(np.float32)
    tgt = df[target_col].values.astype(np.float32)
    for i in range(len(df) - lookback):
        X.append(vals[i:i + lookback])
        y.append(tgt[i + lookback])
    if not X:
        return np.zeros((0, lookback, len(feats)), dtype=np.float32), np.zeros((0,), dtype=np.float32)
    return np.stack(X), np.array(y, dtype=np.float32)


def run(lookback=7, hidden=32, epochs=50, lr=1e-3, batch_size=64, plot=False):
    from main import load_and_clean

    products = load_and_clean()
    sample_train = products[next(iter(products))][0][1]
    feat_cols = [c for c in sample_train.columns if c not in ("Units Ordered", "Demand Forecast")]

    X_train_parts, y_train_parts = [], []
    X_test_parts, y_test_parts = [], []
    y_test_raw_parts = []
    last_train_rows = {}
    scalers = {}
    target_scalers = {}
    valid_pids = []

    for pid, splits in products.items():
        train_grp = splits[0][1]
        test_grp = splits[1][1]
        scaler = StandardScaler()
        train_scaled = train_grp.copy()
        test_scaled = test_grp.copy()
        train_scaled[feat_cols] = scaler.fit_transform(train_grp[feat_cols])
        test_scaled[feat_cols] = scaler.transform(test_grp[feat_cols])
        scalers[pid] = scaler

        X_tr, y_tr = make_sequences(train_scaled, "Units Ordered", lookback)
        X_te, y_te = make_sequences(test_scaled, "Units Ordered", lookback)
        if len(X_tr) == 0 or len(X_te) == 0:
            continue

        # Scale target per-product so the LSTM predicts in normalized space
        target_scaler = StandardScaler()
        y_tr_scaled = target_scaler.fit_transform(y_tr.reshape(-1, 1)).flatten()
        y_te_scaled = target_scaler.transform(y_te.reshape(-1, 1)).flatten()
        target_scalers[pid] = target_scaler

        X_train_parts.append(X_tr)
        y_train_parts.append(y_tr_scaled)
        X_test_parts.append(X_te)
        y_test_parts.append(y_te_scaled)
        y_test_raw_parts.append(y_te)
        last_train_rows[pid] = train_scaled.iloc[-lookback:][feat_cols].values.astype(np.float32)
        valid_pids.append(pid)

    if not X_train_parts:
        raise ValueError("No training data available after per-product split.")

    X_train = np.concatenate(X_train_parts, axis=0)
    y_train = np.concatenate(y_train_parts, axis=0)
    X_test = np.concatenate(X_test_parts, axis=0)
    y_test = np.concatenate(y_test_parts, axis=0)
    y_test_raw = np.concatenate(y_test_raw_parts, axis=0)

    model = SmallLSTM(input_size=X_train.shape[2], hidden=hidden)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()

    X_train_t = torch.tensor(X_train)
    y_train_t = torch.tensor(y_train)

    model.train()
    for epoch in range(epochs):
        perm = torch.randperm(len(X_train_t))
        epoch_loss = 0.0
        for i in range(0, len(perm), batch_size):
            idx = perm[i:i + batch_size]
            xb = X_train_t[idx]
            yb = y_train_t[idx]
            optimizer.zero_grad()
            pred = model(xb)
            loss = loss_fn(pred, yb)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item() * len(idx)
        if (epoch + 1) % 10 == 0 or epoch == 0:
            print(f"epoch {epoch + 1}/{epochs} loss={epoch_loss / len(X_train_t):.4f}")

    model.eval()
    with torch.no_grad():
        # Predict in scaled space, then inverse-transform per-product to raw units
        y_pred_scaled = model(torch.tensor(X_test)).numpy()

        y_pred_parts = []
        offset = 0
        for i, pid in enumerate(valid_pids):
            n = len(X_test_parts[i])
            y_pred_p_scaled = y_pred_scaled[offset:offset + n]
            y_pred_p_raw = target_scalers[pid].inverse_transform(
                y_pred_p_scaled.reshape(-1, 1)
            ).flatten()
            y_pred_parts.append(y_pred_p_raw)
            offset += n

        y_pred = np.concatenate(y_pred_parts)

    rmse = np.sqrt(mean_squared_error(y_test_raw, y_pred))
    r2 = r2_score(y_test_raw, y_pred)

    # Per-product evaluation
    print(f"\nTarget column: Units Ordered (per-product daily units ordered)")
    print(f"Model: SmallLSTM (hidden={hidden}, lookback={lookback})")
    print(f"Products: {len(X_train_parts)}")
    print(f"Train samples: {len(X_train)}, Test samples: {len(X_test)}")
    print(f"Test RMSE: {rmse:.4f}")
    print(f"Test R^2:  {r2:.4f}")

    # Next-step forecast per product
    forecasts = []
    for pid, last_seq in last_train_rows.items():
        xb = torch.tensor(last_seq).unsqueeze(0)
        pred_scaled = float(model(xb).item())
        pred_raw = float(target_scalers[pid].inverse_transform(np.array([[pred_scaled]]))[0][0])
        forecasts.append(pred_raw)
    if forecasts:
        print(f"\nNext-step units ordered forecast (mean across {len(forecasts)} products): {np.mean(forecasts):.2f}")

    # Save artifacts for future API endpoint
    torch.save(model.state_dict(), "lstm_model.pt")
    import joblib
    joblib.dump(scalers, "lstm_scalers.pkl")
    joblib.dump(target_scalers, "lstm_target_scalers.pkl")
    joblib.dump(feat_cols, "lstm_features.pkl")
    print("Saved model to lstm_model.pt")

    if plot:
        plt.figure(figsize=(14, 6))
        plt.plot(range(len(y_test_raw)), y_test_raw, label="Actual units ordered", color="steelblue", alpha=0.7)
        plt.plot(range(len(y_pred)), y_pred, label="Predicted units ordered", color="orange", alpha=0.8)
        plt.xlabel("Test sample")
        plt.ylabel("Daily Units Ordered")
        plt.title(f"LSTM Units Ordered Forecast (hidden={hidden}, lookback={lookback}, per-product)")
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig("lstm_forecast.png", dpi=150)
        print("Saved plot to lstm_forecast.png")


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Small LSTM units ordered forecast.")
    parser.add_argument("--lookback", type=int, default=7, help="Lookback window (default: 7).")
    parser.add_argument("--hidden", type=int, default=32, help="LSTM hidden size (default: 32).")
    parser.add_argument("--epochs", type=int, default=50, help="Training epochs (default: 50).")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate (default: 1e-3).")
    parser.add_argument("--batch-size", type=int, default=64, help="Batch size (default: 64).")
    parser.add_argument("--plot", action="store_true", help="Show and save a forecast plot.")
    args = parser.parse_args()
    run(lookback=args.lookback, hidden=args.hidden, epochs=args.epochs,
        lr=args.lr, batch_size=args.batch_size, plot=args.plot)


if __name__ == "__main__":
    main()

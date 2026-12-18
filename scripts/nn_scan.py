"""Overnight scan of neural-network sizes for the e_f12 residual (Δ-learning).

Same data preparation as notebooks/02_nn.ipynb:
linear model on all 16 features (fit set), then a network learns its residual
from the features per electron (standardized). Trains one network per entry in
CONFIGS, keeps the weights with the best validation MAE (early stopping by
selection) and writes after every run

    data/processed/nn_scan/results.json     summary + validation curves
    data/processed/nn_scan/<name>.pt        best weights per run

The test set is not touched.

Run from the project root (keeps running after closing the terminal):

    nohup .venv/bin/python scripts/nn_scan.py > data/processed/nn_scan.log 2>&1 &

Progress:  tail data/processed/nn_scan.log
"""

import json
import sys
import time
from pathlib import Path

import torch
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from ml_f12.data import feature_columns, load_fermions_dir

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw" / "qm9"
OUT_DIR = ROOT / "data" / "processed" / "nn_scan"
HARTREE_TO_KCAL = 627.5

# Smallest first, so the cheap runs are finished even if the night is short.
CONFIGS = [
    {"name": "3x128", "hidden": [128, 128, 128], "epochs": 2000, "lr": 3e-3},
    {"name": "3x256", "hidden": [256, 256, 256], "epochs": 2000, "lr": 3e-3},
    {"name": "4x256", "hidden": [256, 256, 256, 256], "epochs": 2000, "lr": 3e-3},
    {"name": "4x512", "hidden": [512, 512, 512, 512], "epochs": 2000, "lr": 3e-3},
]
BATCH_SIZE = 256
EVAL_EVERY = 10  # epochs


def prepare_data():
    """Return tensors for fit/val and the scale of the residual (Hartree)."""
    df = load_fermions_dir(RAW_DIR)
    cols = feature_columns(df, ("mp2", "f12"))

    train_mols, _test_mols = train_test_split(
        df["molecule"].unique(), test_size=0.2, random_state=0
    )
    fit_mols, val_mols = train_test_split(train_mols, test_size=0.2, random_state=0)
    df_fit = df[df["molecule"].isin(fit_mols)]
    df_val = df[df["molecule"].isin(val_mols)]

    lin_fit = LinearRegression().fit(df_fit[cols], df_fit["e_f12"])
    resid_fit = df_fit["e_f12"] - lin_fit.predict(df_fit[cols])
    resid_val = df_val["e_f12"] - lin_fit.predict(df_val[cols])

    X_fit_int = df_fit[cols].div(df_fit["n_electrons"], axis=0)
    X_val_int = df_val[cols].div(df_val["n_electrons"], axis=0)
    scaler = StandardScaler().fit(X_fit_int)
    y_scale = float(resid_fit.std())

    def tensor(a):
        return torch.tensor(a, dtype=torch.float32)

    X_fit_t = tensor(scaler.transform(X_fit_int))
    X_val_t = tensor(scaler.transform(X_val_int))
    y_fit_t = tensor(resid_fit.to_numpy() / y_scale).reshape(-1, 1)
    y_val_t = tensor(resid_val.to_numpy() / y_scale).reshape(-1, 1)
    lin_val_mae = float(resid_val.abs().mean()) * HARTREE_TO_KCAL
    print(
        f"fit {len(df_fit)}, val {len(df_val)}, linear val MAE {lin_val_mae:.4f} kcal/mol"
    )
    return X_fit_t, y_fit_t, X_val_t, y_val_t, y_scale


def make_net(n_in, hidden):
    layers = []
    for width in hidden:
        layers += [nn.Linear(n_in, width), nn.SiLU()]
        n_in = width
    layers.append(nn.Linear(n_in, 1))
    return nn.Sequential(*layers)


def mae_kcal(net, X, y, y_scale):
    with torch.no_grad():
        return (net(X) - y).abs().mean().item() * y_scale * HARTREE_TO_KCAL


def train(config, X_fit_t, y_fit_t, X_val_t, y_val_t, y_scale):
    torch.manual_seed(0)
    net = make_net(X_fit_t.shape[1], config["hidden"])
    loss_fn = nn.MSELoss()
    optimizer = torch.optim.Adam(net.parameters(), lr=config["lr"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=config["epochs"]
    )
    loader = DataLoader(
        TensorDataset(X_fit_t, y_fit_t), batch_size=BATCH_SIZE, shuffle=True
    )

    best = {"val_mae": float("inf"), "epoch": 0}
    curve = []
    t0 = time.time()
    for epoch in range(1, config["epochs"] + 1):
        for X_batch, y_batch in loader:
            optimizer.zero_grad()
            loss = loss_fn(net(X_batch), y_batch)
            loss.backward()
            optimizer.step()
        scheduler.step()

        if epoch % EVAL_EVERY == 0:
            val_mae = mae_kcal(net, X_val_t, y_val_t, y_scale)
            curve.append([epoch, round(val_mae, 5)])
            if val_mae < best["val_mae"]:
                best = {"val_mae": val_mae, "epoch": epoch}
                torch.save(net.state_dict(), OUT_DIR / f"{config['name']}.pt")
            print(
                f"{config['name']} epoch {epoch} val {val_mae:.4f} "
                f"best {best['val_mae']:.4f} @ {best['epoch']}  {time.time() - t0:.0f} s",
                flush=True,
            )

    # Train MAE of the best network, to see whether it underfits or overfits.
    net.load_state_dict(torch.load(OUT_DIR / f"{config['name']}.pt"))
    fit_mae = mae_kcal(net, X_fit_t, y_fit_t, y_scale)
    n_params = sum(p.numel() for p in net.parameters())
    return {
        **config,
        "batch_size": BATCH_SIZE,
        "n_params": n_params,
        "best_val_mae": round(best["val_mae"], 5),
        "best_epoch": best["epoch"],
        "fit_mae_at_best": round(fit_mae, 5),
        "seconds": round(time.time() - t0),
        "val_curve": curve,
    }


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    data = prepare_data()
    results = []
    for config in CONFIGS:
        result = train(config, *data)
        results.append(result)
        (OUT_DIR / "results.json").write_text(json.dumps(results, indent=1))
        print(
            f"DONE {result['name']}: val {result['best_val_mae']:.4f} @ {result['best_epoch']}, "
            f"fit {result['fit_mae_at_best']:.4f}, {result['seconds']} s",
            flush=True,
        )
    print("all runs finished")
    return 0


if __name__ == "__main__":
    sys.exit(main())

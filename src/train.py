"""Step 3, LOOK AHEAD (1): train a Temporal Fusion Transformer and check it day by day.

Validation: the last 60 days, one day ahead at a time, each day using only the days before it.
Run:  python src/train.py
"""
from pathlib import Path
import json, logging, sys, time, warnings

import lightning.pytorch as pl
import pandas as pd
import torch
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint
from pytorch_forecasting import TemporalFusionTransformer, TimeSeriesDataSet
from pytorch_forecasting.metrics import QuantileLoss

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.features import load, make_dataset

warnings.filterwarnings("ignore")
logging.getLogger("lightning.pytorch").setLevel(logging.ERROR)
VALID_DAYS = 60
MODELS = ROOT / "models"
QUANTILES = [0.02, 0.1, 0.25, 0.5, 0.75, 0.9, 0.98]


def train(df, valid_days=VALID_DAYS, max_epochs=30, seed=42):
    cut = df.time_idx.max() - valid_days
    train_ds = make_dataset(df[df.time_idx <= cut])
    valid_ds = TimeSeriesDataSet.from_dataset(train_ds, df, min_prediction_idx=cut + 1, stop_randomization=True)
    pl.seed_everything(seed, verbose=False)
    model = TemporalFusionTransformer.from_dataset(
        train_ds, learning_rate=0.03, hidden_size=16, attention_head_size=1, dropout=0.1,
        hidden_continuous_size=8, loss=QuantileLoss(QUANTILES))
    MODELS.mkdir(exist_ok=True)
    best = ModelCheckpoint(dirpath=MODELS, filename="tft", monitor="val_loss", enable_version_counter=False)
    trainer = pl.Trainer(max_epochs=max_epochs, accelerator="cpu", gradient_clip_val=0.1, logger=False,
                         callbacks=[EarlyStopping("val_loss", patience=5), best],
                         enable_progress_bar=False, enable_model_summary=False)
    trainer.fit(model, train_ds.to_dataloader(train=True, batch_size=64, num_workers=0),
                valid_ds.to_dataloader(train=False, batch_size=64, num_workers=0))
    torch.save(train_ds.get_parameters(), MODELS / "dataset_params.pt")
    model = TemporalFusionTransformer.load_from_checkpoint(best.best_model_path)
    return model, valid_ds, trainer.current_epoch


def backtest(model, valid_ds, df):
    q = model.predict(valid_ds.to_dataloader(train=False, batch_size=64, num_workers=0), mode="quantiles",
                      return_index=True, trainer_kwargs=dict(logger=False, enable_progress_bar=False))
    idx = q.index.time_idx.to_numpy()
    out = df.set_index("time_idx").loc[idx, ["date", "bowls", "bowls_last_week"]].reset_index()
    qs = q.output[:, 0, :].numpy()
    out["p10"], out["p50"], out["p90"] = qs[:, 1], qs[:, 3], qs[:, 5]
    return out


def plot(bt, mae, path):
    from src.style import plt, BLUE, ORANGE, note, date_axis
    fig, ax = plt.subplots()
    ax.fill_between(bt.date, bt.p10, bt.p90, color=BLUE, alpha=0.15, lw=0, label="Model range (P10 to P90)")
    ax.plot(bt.date, bt.p50, color=BLUE, label="Model forecast (P50)")
    ax.plot(bt.date, bt.bowls, color=ORANGE, marker="o", markersize=4, lw=1.5, label="Actual")
    ax.set_title(f"Forecast one day ahead, last {len(bt)} days: off by {mae:.1f} bowls on average")
    date_axis(ax, 14)
    ax.set_ylabel("Bowls per day")
    ax.legend(loc="upper left", ncol=3)
    ax.set_ylim(bt[["bowls", "p10"]].min().min() - 10, bt[["bowls", "p90"]].max().max() + 35)
    note(ax)
    fig.savefig(path)


def main(df=None):
    """Train, check the last 60 days, save the model, chart and numbers. Returns the numbers."""
    df = load() if df is None else df
    t0 = time.time()
    model, valid_ds, epochs = train(df)
    secs = time.time() - t0
    bt = backtest(model, valid_ds, df)
    mae = (bt.p50 - bt.bowls).abs().mean()
    naive = (bt.bowls_last_week - bt.bowls).abs().mean()
    inside = ((bt.bowls >= bt.p10) & (bt.bowls <= bt.p90)).mean()
    (ROOT / "outputs").mkdir(exist_ok=True)
    bt.to_csv(ROOT / "outputs" / "backtest.csv", index=False)
    plot(bt, mae, ROOT / "outputs" / "3_backtest.png")
    metrics = dict(valid_days=len(bt), mae=round(mae, 1), naive_last_week_mae=round(naive, 1),
                   inside_p10_p90=round(inside, 2), epochs=epochs, train_seconds=round(secs),
                   parameters=int(sum(p.numel() for p in model.parameters())))
    (ROOT / "outputs" / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))
    print("saved models/tft.ckpt, outputs/backtest.csv, outputs/3_backtest.png")
    return metrics


if __name__ == "__main__":
    main()

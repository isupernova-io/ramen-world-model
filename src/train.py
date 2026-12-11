"""Step 3a, Look ahead: train a Temporal Fusion Transformer (TFT) on CPU.

- Quantile loss, so the model gives a range (2%, 10%, 25%, 50%, 75%, 90%, 98%), not one number.
- Trained on every day before the last 60; validated on the last 60 days, one day ahead at a time:
  each validation day is forecast from the 28 days before it.
- Compared with the simple rule "same as last week".
- Steady training for rare snow and closure days: learning rate 0.01, a full 25 epochs,
  no early stopping, fixed seed.

Run:  .venv\\Scripts\\python.exe src\\train.py

Saves to outputs/:
  tft.ckpt                     the trained model (with its dataset settings)
  tft_dataset_params.pt        the dataset settings, to build forecast inputs later
  validation.csv               60 one-day-ahead forecasts vs. actual
  metrics.json                 errors (the nightly drift alarm reads val_mae)
  forecast_vs_actual.png       the chart
"""

from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import lightning.pytorch as pl  # noqa: E402
from pytorch_forecasting import GroupNormalizer, TemporalFusionTransformer, TimeSeriesDataSet  # noqa: E402
from pytorch_forecasting.metrics import QuantileLoss  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from features import (  # noqa: E402
    GROUP_ID,
    KNOWN_AHEAD_CATEGORICALS,
    KNOWN_AHEAD_REALS,
    SCENARIO_INPUTS,
    TARGET,
    TIME_IDX,
    build_features,
    load_sales,
)

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs"
MODEL_PATH = OUT / "tft.ckpt"
PARAMS_PATH = OUT / "tft_dataset_params.pt"

SEED = 42
VAL_DAYS = 60
ENCODER_DAYS = 28
LEARNING_RATE = 0.01
EPOCHS = 25
BATCH_SIZE = 64
QUANTILES = [0.02, 0.1, 0.25, 0.5, 0.75, 0.9, 0.98]

warnings.filterwarnings("ignore", ".*does not have many workers.*")
warnings.filterwarnings("ignore", ".*is an instance of `nn.Module`.*")


def make_training_dataset(feats: pd.DataFrame, last_train_idx: int) -> TimeSeriesDataSet:
    """The dataset definition. Scenario inputs are 'known' to the model's decoder:
    real values in training, simulated values at forecast time."""
    return TimeSeriesDataSet(
        feats[feats[TIME_IDX] <= last_train_idx],
        time_idx=TIME_IDX,
        target=TARGET,
        group_ids=[GROUP_ID],
        max_encoder_length=ENCODER_DAYS,
        min_encoder_length=ENCODER_DAYS,
        max_prediction_length=1,
        time_varying_known_categoricals=KNOWN_AHEAD_CATEGORICALS,
        time_varying_known_reals=KNOWN_AHEAD_REALS + SCENARIO_INPUTS,
        time_varying_unknown_reals=[TARGET],
        target_normalizer=GroupNormalizer(groups=[GROUP_ID]),
        add_relative_time_idx=True,
    )


def make_model(dataset: TimeSeriesDataSet) -> TemporalFusionTransformer:
    return TemporalFusionTransformer.from_dataset(
        dataset,
        learning_rate=LEARNING_RATE,
        hidden_size=32,
        attention_head_size=2,
        dropout=0.1,
        hidden_continuous_size=16,
        loss=QuantileLoss(quantiles=QUANTILES),
        log_interval=-1,
        reduce_on_plateau_patience=1000,  # keep the learning rate steady at 0.01
    )


def load_model(path: Path = MODEL_PATH) -> TemporalFusionTransformer:
    model = TemporalFusionTransformer.load_from_checkpoint(path, map_location="cpu")
    model.eval()
    return model


def load_dataset_params(path: Path = PARAMS_PATH) -> dict:
    return torch.load(path, weights_only=False)


def predict_quantiles(model: TemporalFusionTransformer, dataset: TimeSeriesDataSet) -> tuple[np.ndarray, pd.DataFrame]:
    """Quantile forecasts for every sample in `dataset`: (n, len(QUANTILES)), plus the index (time_idx)."""
    pred = model.predict(
        dataset.to_dataloader(train=False, batch_size=512, num_workers=0),
        mode="quantiles",
        return_index=True,
        trainer_kwargs=dict(accelerator="cpu", logger=False, enable_progress_bar=False),
    )
    return pred.output[:, 0, :].cpu().numpy(), pred.index


def plot_validation(val: pd.DataFrame, mae: float, mae_base: float, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.fill_between(val.date, val.q10, val.q90, color="#9ecae1", alpha=0.5, lw=0, label="Model range (10-90%)")
    ax.plot(val.date, val.actual, color="#222", marker="o", ms=4, lw=1.5, label="Actual")
    ax.plot(val.date, val.forecast, color="#2171b5", lw=2, label=f"Model forecast (median), MAE {mae:.1f}")
    ax.plot(val.date, val.baseline, color="#999", ls="--", lw=1.2, label=f"Same as last week, MAE {mae_base:.1f}")
    snow = val[(val.snow == 1) & (val.road_closed == 0)]
    closed = val[val.road_closed == 1]
    ax.scatter(snow.date, snow.actual, marker="*", s=160, color="#6baed6", edgecolor="#08519c", zorder=5,
               label="Snow, road open")
    ax.scatter(closed.date, closed.actual, marker="X", s=130, color="#d62728", zorder=5, label="Road closed")
    ax.set_title(f"Last {len(val)} days: one-day-ahead forecast vs. actual")
    ax.set_ylabel("Bowls")
    ax.grid(alpha=0.3)
    fig.autofmt_xdate()
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3, fontsize=9, frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def train_and_validate(sales: pd.DataFrame | None = None, out_dir: Path = OUT, progress: bool = True) -> dict:
    """Train on everything but the last 60 days, validate one day ahead on them, save model + files to out_dir."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pl.seed_everything(SEED, workers=True)

    feats = build_features(load_sales() if sales is None else sales)
    last_idx = int(feats[TIME_IDX].max())
    val_start = last_idx - VAL_DAYS + 1

    training = make_training_dataset(feats, last_train_idx=val_start - 1)
    # Every one-day-ahead window whose forecast day is in the last 60 days
    validation = TimeSeriesDataSet.from_dataset(training, feats, min_prediction_idx=val_start, stop_randomization=True)
    if progress:
        print(f"Training windows: {len(training):,}   validation days: {len(validation)}")

    model = make_model(training)
    trainer = pl.Trainer(
        max_epochs=EPOCHS,
        accelerator="cpu",
        devices=1,
        gradient_clip_val=0.1,
        deterministic=True,
        logger=False,
        enable_checkpointing=False,
        enable_model_summary=False,
        enable_progress_bar=progress,
    )
    t0 = time.time()
    trainer.fit(
        model,
        train_dataloaders=training.to_dataloader(train=True, batch_size=BATCH_SIZE, num_workers=0),
        val_dataloaders=validation.to_dataloader(train=False, batch_size=512, num_workers=0),
    )
    minutes = (time.time() - t0) / 60

    trainer.save_checkpoint(out_dir / MODEL_PATH.name)
    torch.save(training.get_parameters(), out_dir / PARAMS_PATH.name)

    # --- Validation: 60 one-day-ahead forecasts ---------------------------------------------
    q, index = predict_quantiles(model, validation)
    val = index[[TIME_IDX]].merge(feats, on=TIME_IDX, how="left")
    val = val.rename(columns={TARGET: "actual", "bowls_last_week": "baseline"})
    for i, qq in enumerate(QUANTILES):
        val[f"q{round(qq * 100):02d}"] = q[:, i]
    val["forecast"] = val["q50"]
    val = val.sort_values("date").reset_index(drop=True)

    err = val.forecast - val.actual
    mae = float(err.abs().mean())
    mae_base = float((val.baseline - val.actual).abs().mean())
    coverage = float(((val.actual >= val.q10) & (val.actual <= val.q90)).mean())
    weather = (val.snow == 1)
    metrics = {
        "val_days": int(len(val)),
        "val_start": val.date.min().date().isoformat(),
        "val_end": val.date.max().date().isoformat(),
        "val_mae": round(mae, 2),
        "val_rmse": round(float(np.sqrt((err ** 2).mean())), 2),
        "val_bias": round(float(err.mean()), 2),
        "baseline_mae": round(mae_base, 2),
        "improvement_vs_baseline": round(1 - mae / mae_base, 3),
        "coverage_10_90": round(coverage, 3),
        "val_snow_days": int(weather.sum()),
        "val_mae_snow_days": round(float(err[weather].abs().mean()), 2) if weather.any() else None,
        "epochs": EPOCHS,
        "learning_rate": LEARNING_RATE,
        "seed": SEED,
        "train_minutes": round(minutes, 1),
        "trained_through": feats["date"].max().date().isoformat(),
    }
    val.to_csv(out_dir / "validation.csv", index=False)
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    plot_validation(val, mae, mae_base, out_dir / "forecast_vs_actual.png")
    return metrics


def main() -> None:
    metrics = train_and_validate()
    mae, mae_base, minutes = metrics["val_mae"], metrics["baseline_mae"], metrics["train_minutes"]
    coverage = metrics["coverage_10_90"]
    print()
    print(f"Trained {EPOCHS} epochs in {minutes:.1f} min (CPU, seed {SEED}, lr {LEARNING_RATE})")
    print(f"Validation, last {metrics['val_days']} days ({metrics['val_start']} to {metrics['val_end']}), one day ahead:")
    print(f"  Model average error (MAE):          {mae:5.1f} bowls")
    print(f"  'Same as last week' average error:  {mae_base:5.1f} bowls")
    print(f"  Model is {metrics['improvement_vs_baseline']:.0%} better than last week's sales")
    print(f"  Bias (forecast - actual):           {metrics['val_bias']:+5.1f} bowls")
    print(f"  Actual inside the 10-90% range:     {coverage:.0%} of days (ideal ~80%)")
    if metrics["val_snow_days"]:
        print(f"  Snow days in the window: {metrics['val_snow_days']}, model MAE on them {metrics['val_mae_snow_days']:.1f}")
    print(f"Saved model to {MODEL_PATH.relative_to(ROOT)} and chart to outputs/forecast_vs_actual.png")


if __name__ == "__main__":
    main()

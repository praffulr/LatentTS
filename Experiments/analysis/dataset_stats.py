#!/usr/bin/env python
"""[OUR CODE] Characterise the benchmark datasets exactly as the LatentTSF loaders see them.

For each dataset: size, splits (upstream border logic), train-fitted z-scoring,
distribution shift between splits, periodicity, autocorrelation, cross-channel
correlation, stationarity, and two training-free baselines (repeat-last and
seasonal-naive) scored with the paper's protocol (lookback 720, all four
horizons, MSE/MAE on the normalised scale), both with stride 1 and with the
authors' stride 60 for Electricity/Traffic.

  python Experiments/analysis/dataset_stats.py      # -> Experiments/results/dataset_stats.{csv,md}
"""
from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import adfuller

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "results"
L, HORIZONS = 720, (96, 192, 336, 720)
RNG = np.random.default_rng(0)

# name, file, loader kind, steps per day, authors' window stride
DATASETS = [
    ("ETTh1", "ETT-small/ETTh1.csv", "ett_h", 24, 1),
    ("ETTh2", "ETT-small/ETTh2.csv", "ett_h", 24, 1),
    ("ETTm1", "ETT-small/ETTm1.csv", "ett_m", 96, 1),
    ("ETTm2", "ETT-small/ETTm2.csv", "ett_m", 96, 1),
    ("Electricity", "electricity/electricity.csv", "custom", 24, 60),
    ("Traffic", "traffic/traffic.csv", "custom", 24, 60),
    ("Weather", "weather/weather.csv", "custom", 144, 1),
    ("Exchange-rate", "exchange_rate/exchange_rate.csv", "custom", 1, 1),
]


def borders(kind: str, n: int) -> list[tuple[int, int]]:
    """(start, end) of train / val / test *target* regions, as in data_loader.py."""
    if kind == "ett_h":
        a, b = 12 * 30 * 24, 4 * 30 * 24
        return [(0, a), (a, a + b), (a + b, a + 2 * b)]
    if kind == "ett_m":
        a, b = 12 * 30 * 24 * 4, 4 * 30 * 24 * 4
        return [(0, a), (a, a + b), (a + b, a + 2 * b)]
    tr, te = int(n * 0.7), int(n * 0.2)
    return [(0, tr), (tr, n - te), (n - te, n)]


def acf_mean(x: np.ndarray, max_lag: int) -> np.ndarray:
    """Mean autocorrelation over channels (FFT), lags 0..max_lag."""
    x = x - x.mean(0)
    n = x.shape[0]
    f = np.fft.rfft(x, n=2 * n, axis=0)
    ac = np.fft.irfft(f * np.conj(f), axis=0)[: max_lag + 1]
    ac = ac / np.maximum(ac[0], 1e-12)
    return np.nanmean(ac, axis=1)


def naive_scores(z: np.ndarray, start: int, per_day: int, step: int) -> dict:
    """Repeat-last, daily- and weekly-seasonal-naive MSE/MAE on test windows."""
    seg = z[start - L:]
    periods = {"day": per_day if per_day > 1 else 0, "week": 7 * per_day if 1 < 7 * per_day <= L and per_day > 1 else 0}
    out = {}
    for T in HORIZONS:
        nw = (len(seg) - L - T) // step + 1
        idx = np.arange(nw) * step
        last = seg[idx + L - 1]
        acc = {k: [0.0, 0.0] for k in ("last", "day", "week")}
        for h in range(1, T + 1):
            y = seg[idx + L - 1 + h]
            preds = {"last": last}
            for k, P in periods.items():
                if P:
                    preds[k] = seg[idx + L - P + ((h - 1) % P)]
            for k, pr in preds.items():
                d = y - pr
                acc[k][0] += np.square(d).sum(); acc[k][1] += np.abs(d).sum()
        cnt = nw * T * z.shape[1]
        rec = {"windows": nw}
        for k, (se, ae) in acc.items():
            ok = k == "last" or periods[k]
            rec[f"{k}_mse"] = se / cnt if ok else np.nan
            rec[f"{k}_mae"] = ae / cnt if ok else np.nan
        out[T] = rec
    return out


def main() -> None:
    warnings.filterwarnings("ignore")
    OUT.mkdir(parents=True, exist_ok=True)
    rows, naive_rows = [], []
    for name, rel, kind, per_day, astep in DATASETS:
        df = pd.read_csv(DATA / rel)
        x = df.drop(columns=["date"]).to_numpy(dtype=np.float64)
        n, C = x.shape
        (a0, a1), (v0, v1), (t0, t1) = borders(kind, n)
        tr = x[a0:a1]
        mu, sd = tr.mean(0), tr.std(0)
        const = int((sd < 1e-8).sum())
        sd = np.where(sd < 1e-8, 1.0, sd)
        z = (x - mu) / sd
        te = z[t0:t1]

        # channels subsampled for the costlier statistics
        ch = np.sort(RNG.choice(C, size=min(C, 64), replace=False))
        ztr = z[a0:a1][:, ch]
        max_lag = min(len(ztr) // 3, 30 * per_day if per_day > 1 else 60)
        ac = acf_mean(ztr, max_lag)
        lo = max(2, per_day // 2) if per_day > 1 else 2
        peak = lo + int(np.argmax(ac[lo:])) if len(ac) > lo else np.nan
        corr = np.corrcoef(ztr.T)
        off = np.abs(corr[~np.eye(len(ch), dtype=bool)]) if len(ch) > 1 else np.array([np.nan])
        spec = np.abs(np.fft.rfft(ztr - ztr.mean(0), axis=0)) ** 2
        top5 = np.sort(spec[1:], axis=0)[-5:].sum(0) / spec[1:].sum(0)
        adf_ch = ch[:16]
        nonstat = np.mean([adfuller(z[a0:a1][-5000:, c], maxlag=2 * per_day if per_day > 1 else 10,
                                    autolag=None)[1] > 0.05 for c in adf_ch])
        rows.append({
            "dataset": name, "rows": n, "channels": C, "steps_per_day": per_day,
            "train/val/test points": f"{a1 - a0}/{v1 - v0}/{t1 - t0}",
            "unused_rows": n - t1, "nan_values": int(np.isnan(x).sum()), "constant_train_channels": const,
            "test_mean_shift_sd": float(np.mean(np.abs(te.mean(0)))),
            "test_sd_ratio": float(np.median(te.std(0))),
            "acf_lag1": float(ac[1]), "dominant_period": peak,
            "acf_at_period": float(ac[peak]) if peak == peak else np.nan,
            "acf_at_1day": float(ac[per_day]) if per_day > 1 and per_day < len(ac) else np.nan,
            "mean_abs_cross_corr": float(np.nanmean(off)),
            "top5_freq_power_share": float(np.mean(top5)),
            "share_nonstationary_ADF": float(nonstat),
        })
        for stride in sorted({1, astep}):
            sc = naive_scores(z, t0, per_day, stride)
            for T, s in sc.items():
                naive_rows.append({"dataset": name, "stride": stride, "T": T, **s})
        print(f"done {name}", flush=True)

    stats = pd.DataFrame(rows)
    naive = pd.DataFrame(naive_rows)
    stats.to_csv(OUT / "dataset_stats.csv", index=False)
    naive.to_csv(OUT / "naive_baselines.csv", index=False)
    avg = naive.groupby(["dataset", "stride"], sort=False)[["last_mse", "last_mae", "day_mse", "day_mae", "week_mse", "week_mae"]].mean()
    with (OUT / "dataset_stats.md").open("w") as f:
        f.write("# Dataset statistics (train-fitted z-scores, upstream splits)\n\n")
        f.write(stats.round(3).to_markdown(index=False))
        f.write("\n\n# Training-free baselines, MSE/MAE averaged over T in {96,192,336,720} (L = 720)\n\n")
        f.write(avg.round(3).to_markdown())
        f.write("\n")
    print(stats.round(3).to_string(index=False))
    print(avg.round(3).to_string())


if __name__ == "__main__":
    main()

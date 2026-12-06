# addon_dilated_ae on ETTh1: Original vs frozen AE vs dilated AE

Seed 42, paper protocol (Tables 5-6, authors' split, alpha = 10, beta = 15). Regenerate: `python Experiments/addon_dilated_ae/summarize.py --dataset ETTh1`.
Raw outputs live in the git-ignored `Experiments/runs/` and `Experiments/results/`.

## Stage 1 encoders: test reconstruction

| encoder             | params   | test_mae   | test_mse   | test_nll   | active_units   | epochs_trained   |
|:--------------------|:---------|:-----------|:-----------|:-----------|:---------------|:-----------------|
| Frozen AE (shipped) | 5,159    | 0.0039     | 5.86e-05   | -2.344     | 29 / 32        |                  |
| Dilated AE          | 5,271    | 0.0035     | 3.11e-05   | -2.254     | 32 / 32        | 93               |

NLL: Gaussian, one variance per channel fitted on the validation reconstructions, nats per value on the normalised data (lower is better; can be negative).

## Stage 2: MSE (lower is better)

| model        | T   | Original   | Frozen AE   | Dilated AE   |
|:-------------|:----|:-----------|:------------|:-------------|
| DLinear      | 96  | 0.375      | 0.364       | 0.364        |
| DLinear      | 192 | 0.412      | 0.403       | 0.403        |
| DLinear      | 336 | 0.440      | 0.433       | 0.431        |
| DLinear      | 720 | 0.483      | 0.437       | 0.431        |
| DLinear      | avg | 0.428      | 0.409       | 0.407        |
| iTransformer | 96  | 0.396      | 0.395       | 0.390        |
| iTransformer | 192 | 0.438      | 0.430       | 0.430        |
| iTransformer | 336 | 0.503      | 0.452       | 0.483        |
| iTransformer | 720 | 0.602      | 0.507       | 0.529        |
| iTransformer | avg | 0.485      | 0.446       | 0.458        |

## Stage 2: MAE (lower is better)

| model        | T   | Original   | Frozen AE   | Dilated AE   |
|:-------------|:----|:-----------|:------------|:-------------|
| DLinear      | 96  | 0.402      | 0.391       | 0.390        |
| DLinear      | 192 | 0.425      | 0.414       | 0.415        |
| DLinear      | 336 | 0.450      | 0.434       | 0.432        |
| DLinear      | 720 | 0.502      | 0.467       | 0.464        |
| DLinear      | avg | 0.445      | 0.427       | 0.425        |
| iTransformer | 96  | 0.429      | 0.422       | 0.419        |
| iTransformer | 192 | 0.456      | 0.445       | 0.447        |
| iTransformer | 336 | 0.493      | 0.463       | 0.477        |
| iTransformer | 720 | 0.566      | 0.513       | 0.522        |
| iTransformer | avg | 0.486      | 0.461       | 0.466        |

Empty cells: variant not run for that backbone and horizon. `avg` = mean over the horizons, left empty for a variant that misses a horizon.

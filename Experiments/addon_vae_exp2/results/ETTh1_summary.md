# addon_vae_exp2 on ETTh1: Original vs frozen AE vs VAE exp1 vs VAE exp2

Seed 42, beta_kl = 0.01, paper protocol (Tables 5-6, authors' split). Regenerate: `python Experiments/addon_vae_exp2/summarize.py --dataset ETTh1`.
Raw outputs live in the git-ignored `Experiments/runs/` and `Experiments/results/`.

## Stage 1 encoders: test reconstruction

| encoder                    | test_mae   | test_mse   | test_nll   | active_units   | epochs_trained   |
|:---------------------------|:-----------|:-----------|:-----------|:---------------|:-----------------|
| Frozen AE (shipped)        | 0.0039     | 5.86e-05   | -2.344     | 29 / 32        |                  |
| VAE exp1 (encode = mean)   | 0.0092     | 4.78e-04   | -1.710     | 20 / 32        | 136              |
| VAE exp2 (encode = sample) | 0.0044     | 4.86e-05   | -2.738     | 20 / 32        | 154              |

NLL: Gaussian, one variance per channel fitted on the validation reconstructions, nats per value on the normalised data (lower is better; can be negative). VAEs reconstruct from the posterior mean.

## Stage 2: MSE (lower is better)

| model        | T   | Original   | Frozen AE   | VAE exp1   | VAE exp2   |
|:-------------|:----|:-----------|:------------|:-----------|:-----------|
| DLinear      | 96  | 0.375      | 0.364       | 0.368      | 0.374      |
| DLinear      | 192 | 0.412      | 0.403       | 0.407      | 0.409      |
| DLinear      | 336 | 0.440      | 0.433       | 0.432      | 0.433      |
| DLinear      | 720 | 0.483      | 0.437       | 0.435      | 0.461      |
| DLinear      | avg | 0.428      | 0.409       | 0.410      | 0.419      |
| iTransformer | 96  | 0.396      | 0.395       |            | 0.388      |
| iTransformer | 192 | 0.438      | 0.430       |            | 0.433      |
| iTransformer | 336 | 0.503      | 0.452       |            | 0.507      |
| iTransformer | 720 | 0.602      | 0.507       |            | 0.519      |
| iTransformer | avg | 0.485      | 0.446       |            | 0.462      |

## Stage 2: MAE (lower is better)

| model        | T   | Original   | Frozen AE   | VAE exp1   | VAE exp2   |
|:-------------|:----|:-----------|:------------|:-----------|:-----------|
| DLinear      | 96  | 0.402      | 0.391       | 0.388      | 0.403      |
| DLinear      | 192 | 0.425      | 0.414       | 0.415      | 0.424      |
| DLinear      | 336 | 0.450      | 0.434       | 0.430      | 0.445      |
| DLinear      | 720 | 0.502      | 0.467       | 0.466      | 0.490      |
| DLinear      | avg | 0.445      | 0.427       | 0.425      | 0.440      |
| iTransformer | 96  | 0.429      | 0.422       |            | 0.415      |
| iTransformer | 192 | 0.456      | 0.445       |            | 0.441      |
| iTransformer | 336 | 0.493      | 0.463       |            | 0.485      |
| iTransformer | 720 | 0.566      | 0.513       |            | 0.512      |
| iTransformer | avg | 0.486      | 0.461       |            | 0.463      |

Empty cells: variant not run for that backbone and horizon. `avg` = mean over the horizons, left empty for a variant that misses a horizon.

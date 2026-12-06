# addon_vae_exp2 on electricity: Original vs frozen AE vs VAE exp1 vs VAE exp2

Seed 42, beta_kl = 0.01, paper protocol (Tables 5-6, authors' split). Regenerate: `python Experiments/addon_vae_exp2/summarize.py --dataset electricity`.
Raw outputs live in the git-ignored `Experiments/runs/` and `Experiments/results/`.

## Stage 1 encoders: test reconstruction

| encoder                    | test_mae   | test_mse   | test_nll   | active_units   | epochs_trained   |
|:---------------------------|:-----------|:-----------|:-----------|:---------------|:-----------------|
| Frozen AE (shipped)        | 0.0883     | 1.70e-02   | -0.602     | 450 / 512      |                  |
| VAE exp2 (encode = sample) | 0.0592     | 9.71e-03   | -0.945     | 512 / 512      | 127              |

NLL: Gaussian, one variance per channel fitted on the validation reconstructions, nats per value on the normalised data (lower is better; can be negative). VAEs reconstruct from the posterior mean.

## Stage 2: MSE (lower is better)

| model        | T   | Original   | Frozen AE   | VAE exp1   | VAE exp2   |
|:-------------|:----|:-----------|:------------|:-----------|:-----------|
| DLinear      | 96  | 0.149      | 0.158       |            | 0.157      |
| DLinear      | 192 | 0.168      | 0.172       |            | 0.174      |
| DLinear      | 336 | 0.182      | 0.197       |            | 0.195      |
| DLinear      | 720 | 0.214      | 0.239       |            | 0.230      |
| DLinear      | avg | 0.178      | 0.191       |            | 0.189      |
| iTransformer | 96  | 0.174      | 0.157       |            | 0.149      |
| iTransformer | 192 | 0.232      | 0.180       |            | 0.164      |
| iTransformer | 336 | 0.235      | 0.202       |            | 0.183      |
| iTransformer | 720 | 0.329      | 0.248       |            | 0.223      |
| iTransformer | avg | 0.243      | 0.197       |            | 0.180      |

## Stage 2: MAE (lower is better)

| model        | T   | Original   | Frozen AE   | VAE exp1   | VAE exp2   |
|:-------------|:----|:-----------|:------------|:-----------|:-----------|
| DLinear      | 96  | 0.255      | 0.268       |            | 0.265      |
| DLinear      | 192 | 0.274      | 0.279       |            | 0.281      |
| DLinear      | 336 | 0.286      | 0.306       |            | 0.303      |
| DLinear      | 720 | 0.317      | 0.344       |            | 0.332      |
| DLinear      | avg | 0.283      | 0.299       |            | 0.295      |
| iTransformer | 96  | 0.287      | 0.266       |            | 0.254      |
| iTransformer | 192 | 0.343      | 0.290       |            | 0.266      |
| iTransformer | 336 | 0.347      | 0.312       |            | 0.285      |
| iTransformer | 720 | 0.422      | 0.355       |            | 0.318      |
| iTransformer | avg | 0.350      | 0.306       |            | 0.281      |

Empty cells: variant not run for that backbone and horizon. `avg` = mean over the horizons, left empty for a variant that misses a horizon.

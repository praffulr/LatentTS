# addon_dilated_ae on electricity: Original vs frozen AE vs dilated AE

Seed 42, paper protocol (Tables 5-6, authors' split, alpha = 10, beta = 15). Regenerate: `python Experiments/addon_dilated_ae/summarize.py --dataset electricity`.
Raw outputs live in the git-ignored `Experiments/runs/` and `Experiments/results/`.

## Stage 1 encoders: test reconstruction

| encoder             | params    | test_mae   | test_mse   | test_nll   | active_units   | epochs_trained   |
|:--------------------|:----------|:-----------|:-----------|:-----------|:---------------|:-----------------|
| Frozen AE (shipped) | 1,708,865 | 0.0883     | 1.70e-02   | -0.602     | 450 / 512      |                  |
| Dilated AE          | 1,714,001 | 0.0431     | 6.57e-03   | -0.945     | 512 / 512      | 71               |

NLL: Gaussian, one variance per channel fitted on the validation reconstructions, nats per value on the normalised data (lower is better; can be negative).

## Stage 2: MSE (lower is better)

| model        | T   | Original   | Frozen AE   | Dilated AE   |
|:-------------|:----|:-----------|:------------|:-------------|
| DLinear      | 96  | 0.149      | 0.158       | 0.151        |
| DLinear      | 192 | 0.168      | 0.172       | 0.161        |
| DLinear      | 336 | 0.182      | 0.197       | 0.181        |
| DLinear      | 720 | 0.214      | 0.239       | 0.218        |
| DLinear      | avg | 0.178      | 0.191       | 0.178        |
| iTransformer | 96  | 0.174      | 0.157       | 0.150        |
| iTransformer | 192 | 0.232      | 0.180       | 0.172        |
| iTransformer | 336 | 0.235      | 0.202       | 0.197        |
| iTransformer | 720 | 0.329      | 0.248       | 0.256        |
| iTransformer | avg | 0.243      | 0.197       | 0.194        |

## Stage 2: MAE (lower is better)

| model        | T   | Original   | Frozen AE   | Dilated AE   |
|:-------------|:----|:-----------|:------------|:-------------|
| DLinear      | 96  | 0.255      | 0.268       | 0.256        |
| DLinear      | 192 | 0.274      | 0.279       | 0.262        |
| DLinear      | 336 | 0.286      | 0.306       | 0.284        |
| DLinear      | 720 | 0.317      | 0.344       | 0.317        |
| DLinear      | avg | 0.283      | 0.299       | 0.280        |
| iTransformer | 96  | 0.287      | 0.266       | 0.256        |
| iTransformer | 192 | 0.343      | 0.290       | 0.278        |
| iTransformer | 336 | 0.347      | 0.312       | 0.302        |
| iTransformer | 720 | 0.422      | 0.355       | 0.355        |
| iTransformer | avg | 0.350      | 0.306       | 0.298        |

Empty cells: variant not run for that backbone and horizon. `avg` = mean over the horizons, left empty for a variant that misses a horizon.

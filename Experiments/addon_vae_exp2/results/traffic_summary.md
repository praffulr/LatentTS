# addon_vae_exp2 on traffic: Original vs frozen AE vs VAE exp1 vs VAE exp2

Seed 42, beta_kl = 0.01, paper protocol (Tables 5-6, authors' split). Regenerate: `python Experiments/addon_vae_exp2/summarize.py --dataset traffic`.
Raw outputs live in the git-ignored `Experiments/runs/` and `Experiments/results/`.

## Stage 1 encoders: test reconstruction

| encoder                    | test_mae   | test_mse   | test_nll   | active_units   | epochs_trained   |
|:---------------------------|:-----------|:-----------|:-----------|:---------------|:-----------------|
| Frozen AE (shipped)        | 0.2341     | 3.40e-01   | 0.799      | 416 / 512      |                  |
| VAE exp1 (encode = mean)   | 0.2336     | 3.68e-01   | 0.847      | 478 / 512      | 25               |
| VAE exp2 (encode = sample) | 0.2243     | 3.24e-01   | 0.830      | 512 / 512      | 25               |

NLL: Gaussian, one variance per channel fitted on the validation reconstructions, nats per value on the normalised data (lower is better; can be negative). VAEs reconstruct from the posterior mean.

## Stage 2: MSE (lower is better)

| model        | T   | Original   | Frozen AE   | VAE exp1   | VAE exp2   |
|:-------------|:----|:-----------|:------------|:-----------|:-----------|
| DLinear      | 96  | 0.531      | 0.653       | 0.622      | 0.623      |
| DLinear      | 720 | 0.602      | 0.700       | 0.673      | 0.682      |
| DLinear      | avg | 0.566      | 0.677       | 0.647      | 0.653      |
| iTransformer | 96  | 0.736      | 0.723       | 0.713      | 0.597      |
| iTransformer | 720 | 0.993      | 0.806       | 0.744      | 0.712      |
| iTransformer | avg | 0.864      | 0.765       | 0.729      | 0.655      |

## Stage 2: MAE (lower is better)

| model        | T   | Original   | Frozen AE   | VAE exp1   | VAE exp2   |
|:-------------|:----|:-----------|:------------|:-----------|:-----------|
| DLinear      | 96  | 0.380      | 0.399       | 0.367      | 0.385      |
| DLinear      | 720 | 0.408      | 0.413       | 0.387      | 0.409      |
| DLinear      | avg | 0.394      | 0.406       | 0.377      | 0.397      |
| iTransformer | 96  | 0.517      | 0.469       | 0.442      | 0.366      |
| iTransformer | 720 | 0.626      | 0.491       | 0.444      | 0.416      |
| iTransformer | avg | 0.572      | 0.480       | 0.443      | 0.391      |

Empty cells: variant not run for that backbone and horizon. `avg` = mean over the horizons, left empty for a variant that misses a horizon.

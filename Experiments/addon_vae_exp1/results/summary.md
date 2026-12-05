# addon_vae_exp1: frozen AE vs drop-in VAE on ETTh1

Regenerate: `python Experiments/addon_vae_exp1/summarize.py`. Raw outputs live in the git-ignored `Experiments/runs/` and `Experiments/results/results.csv`.

## Stage 1 encoders

Shipped AE: test recon L1 0.0039, active units 29/32.

|   beta_kl |   seeds |   recon_l1 |     kl |   active_min |   active_max |   epochs_min |   epochs_max |
|----------:|--------:|-----------:|-------:|-------------:|-------------:|-------------:|-------------:|
|     0     |       3 |     0.0096 | 9.0004 |           30 |           31 |          141 |          202 |
|     0.001 |       3 |     0.0098 | 5.6306 |           30 |           31 |          143 |          297 |
|     0.01  |       3 |     0.0123 | 2.5756 |           20 |           22 |          102 |          237 |
|     0.1   |       3 |     0.0303 | 0.8669 |            7 |           11 |           49 |          205 |

## Stage 2 (paper protocol, MSE/MAE on ETTh1)

| variant              | model        |   T |   mse_mean |   mse_std |   mae_mean |   mae_std |   n_seeds | seeds    |   epochs_median |
|:---------------------|:-------------|----:|-----------:|----------:|-----------:|----------:|----------:|:---------|----------------:|
| AE (shipped, frozen) | CMoS         |  96 |     0.3752 |  nan      |     0.3913 |  nan      |         1 | 42       |              92 |
| Original             | CMoS         |  96 |     0.3689 |  nan      |     0.3946 |  nan      |         1 | 42       |              91 |
| AE (shipped, frozen) | CMoS         | 192 |     0.4136 |  nan      |     0.4129 |  nan      |         1 | 42       |              44 |
| Original             | CMoS         | 192 |     0.4213 |  nan      |     0.4279 |  nan      |         1 | 42       |              20 |
| AE (shipped, frozen) | CMoS         | 336 |     0.442  |  nan      |     0.4297 |  nan      |         1 | 42       |              40 |
| Original             | CMoS         | 336 |     0.4371 |  nan      |     0.4361 |  nan      |         1 | 42       |              19 |
| AE (shipped, frozen) | CMoS         | 720 |     0.4332 |  nan      |     0.4526 |  nan      |         1 | 42       |              37 |
| Original             | CMoS         | 720 |     0.4627 |  nan      |     0.471  |  nan      |         1 | 42       |              35 |
| AE (shipped, frozen) | DLinear      |  96 |     0.364  |  nan      |     0.3909 |  nan      |         1 | 42       |              20 |
| Original             | DLinear      |  96 |     0.3754 |  nan      |     0.4022 |  nan      |         1 | 42       |              19 |
| VAE beta_kl=0.01     | DLinear      |  96 |     0.3672 |    0.0004 |     0.3895 |    0.0013 |         3 | 42 43 44 |              26 |
| AE (shipped, frozen) | DLinear      | 192 |     0.4031 |  nan      |     0.4144 |  nan      |         1 | 42       |              25 |
| Original             | DLinear      | 192 |     0.4117 |  nan      |     0.425  |  nan      |         1 | 42       |              16 |
| VAE beta_kl=0.01     | DLinear      | 192 |     0.4058 |    0.0014 |     0.4136 |    0.0016 |         3 | 42 43 44 |              14 |
| AE (shipped, frozen) | DLinear      | 336 |     0.4326 |  nan      |     0.4342 |  nan      |         1 | 42       |              24 |
| Original             | DLinear      | 336 |     0.4399 |  nan      |     0.4498 |  nan      |         1 | 42       |               9 |
| VAE beta_kl=0.01     | DLinear      | 336 |     0.4337 |    0.0015 |     0.4326 |    0.0021 |         3 | 42 43 44 |              15 |
| AE (shipped, frozen) | DLinear      | 720 |     0.4368 |  nan      |     0.4674 |  nan      |         1 | 42       |              12 |
| Original             | DLinear      | 720 |     0.4831 |  nan      |     0.5018 |  nan      |         1 | 42       |              14 |
| VAE beta_kl=0.01     | DLinear      | 720 |     0.4352 |    0.0002 |     0.466  |    0.0004 |         2 | 42 43    |              10 |
| AE (shipped, frozen) | PatchTST     |  96 |     0.3687 |  nan      |     0.4015 |  nan      |         1 | 42       |              31 |
| Original             | PatchTST     |  96 |     0.3717 |  nan      |     0.4084 |  nan      |         1 | 42       |              15 |
| VAE beta_kl=0.01     | PatchTST     |  96 |     0.3685 |    0.003  |     0.3967 |    0.0016 |         3 | 42 43 44 |              28 |
| AE (shipped, frozen) | PatchTST     | 192 |     0.4005 |  nan      |     0.4233 |  nan      |         1 | 42       |              19 |
| Original             | PatchTST     | 192 |     0.4353 |  nan      |     0.45   |  nan      |         1 | 42       |               8 |
| VAE beta_kl=0.01     | PatchTST     | 192 |     0.405  |    0.0022 |     0.4233 |    0.0016 |         3 | 42 43 44 |              19 |
| AE (shipped, frozen) | PatchTST     | 336 |     0.4204 |  nan      |     0.4409 |  nan      |         1 | 42       |              22 |
| Original             | PatchTST     | 336 |     0.4561 |  nan      |     0.4661 |  nan      |         1 | 42       |               8 |
| VAE beta_kl=0.01     | PatchTST     | 336 |     0.427  |  nan      |     0.4415 |  nan      |         1 | 42       |              20 |
| AE (shipped, frozen) | PatchTST     | 720 |     0.4451 |  nan      |     0.4754 |  nan      |         1 | 42       |              14 |
| Original             | PatchTST     | 720 |     0.4832 |  nan      |     0.4979 |  nan      |         1 | 42       |               8 |
| AE (shipped, frozen) | TimeBase     |  96 |     0.3631 |  nan      |     0.3844 |  nan      |         1 | 42       |              79 |
| Original             | TimeBase     |  96 |     0.3674 |  nan      |     0.3869 |  nan      |         1 | 42       |              66 |
| AE (shipped, frozen) | TimeBase     | 192 |     0.4091 |  nan      |     0.4105 |  nan      |         1 | 42       |              45 |
| Original             | TimeBase     | 192 |     0.4137 |  nan      |     0.4132 |  nan      |         1 | 42       |              44 |
| AE (shipped, frozen) | TimeBase     | 336 |     0.4371 |  nan      |     0.4245 |  nan      |         1 | 42       |              67 |
| Original             | TimeBase     | 336 |     0.4474 |  nan      |     0.4311 |  nan      |         1 | 42       |              97 |
| AE (shipped, frozen) | TimeBase     | 720 |     0.4268 |  nan      |     0.4444 |  nan      |         1 | 42       |              49 |
| Original             | TimeBase     | 720 |     0.4512 |  nan      |     0.46   |  nan      |         1 | 42       |              38 |
| AE (shipped, frozen) | TimeXer      |  96 |     0.3915 |  nan      |     0.4196 |  nan      |         1 | 42       |              16 |
| Original             | TimeXer      |  96 |     0.416  |  nan      |     0.4436 |  nan      |         1 | 42       |              13 |
| AE (shipped, frozen) | TimeXer      | 192 |     0.4263 |  nan      |     0.444  |  nan      |         1 | 42       |              12 |
| Original             | TimeXer      | 192 |     0.4466 |  nan      |     0.4634 |  nan      |         1 | 42       |              12 |
| AE (shipped, frozen) | TimeXer      | 336 |     0.4498 |  nan      |     0.4617 |  nan      |         1 | 42       |              11 |
| Original             | TimeXer      | 336 |     0.5072 |  nan      |     0.5009 |  nan      |         1 | 42       |               8 |
| AE (shipped, frozen) | TimeXer      | 720 |     0.4816 |  nan      |     0.5029 |  nan      |         1 | 42       |              15 |
| Original             | TimeXer      | 720 |     0.6136 |  nan      |     0.5663 |  nan      |         1 | 42       |              11 |
| AE (shipped, frozen) | iTransformer |  96 |     0.3946 |  nan      |     0.4217 |  nan      |         1 | 42       |              22 |
| Original             | iTransformer |  96 |     0.3962 |  nan      |     0.4285 |  nan      |         1 | 42       |              20 |
| AE (shipped, frozen) | iTransformer | 192 |     0.4297 |  nan      |     0.4454 |  nan      |         1 | 42       |              16 |
| Original             | iTransformer | 192 |     0.4384 |  nan      |     0.4563 |  nan      |         1 | 42       |              17 |
| AE (shipped, frozen) | iTransformer | 336 |     0.4523 |  nan      |     0.4633 |  nan      |         1 | 42       |              18 |
| Original             | iTransformer | 336 |     0.5032 |  nan      |     0.4933 |  nan      |         1 | 42       |              13 |
| AE (shipped, frozen) | iTransformer | 720 |     0.5069 |  nan      |     0.5129 |  nan      |         1 | 42       |              17 |
| Original             | iTransformer | 720 |     0.6017 |  nan      |     0.5658 |  nan      |         1 | 42       |              13 |

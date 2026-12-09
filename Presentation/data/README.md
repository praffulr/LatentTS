# Data used by the slide scripts

`ETTh1.csv`: unchanged copy of the ETTh1 file of the Electricity Transformer Dataset
(Zhou et al., *Informer*, AAAI 2021; https://github.com/zhouhaoyi/ETDataset, licence CC BY-ND 4.0).
Same file as `Experiments/data/ETT-small/ETTh1.csv` (downloaded by `Experiments/tools/setup.sh`).

Used only by `scripts/motivation_1_system_view.py` and `scripts/motivation_2_optimisation_view.py`:
z-scored with training-split statistics as in the authors' data loader
(train = first 12 x 30 x 24 hours, test starts after 16 months).

`addon1_new_backbones_T720.txt`: our own Add-on 1 runs, copied unchanged from the run log (`Source/addonResults_v1.txt`):
SegRNN, TSMixer and TimeFilter, each original and with LatentTSF (AE_MAE encoder, L_Pred weight 10, L_Align weight 15),
on ETTh1, ETTh2, ETTm1, ETTm2, Electricity, Traffic; lookback 720, horizon 720, one seed (Exp_0). Metrics on z-scored data.
Used by `scripts/addon_0_new_backbones_mse.py`.

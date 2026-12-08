# Data used by the slide scripts

`ETTh1.csv`: unchanged copy of the ETTh1 file of the Electricity Transformer Dataset
(Zhou et al., *Informer*, AAAI 2021; https://github.com/zhouhaoyi/ETDataset, licence CC BY-ND 4.0).
Same file as `Experiments/data/ETT-small/ETTh1.csv` (downloaded by `Experiments/tools/setup.sh`).

Used only by `scripts/make_motivation_figures.py` for the two "Why Latent Chaos?" charts:
z-scored with training-split statistics as in the authors' data loader
(train = first 12 x 30 x 24 hours, test starts after 16 months).

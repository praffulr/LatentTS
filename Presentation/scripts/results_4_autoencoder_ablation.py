"""Slide "A frozen, pre-trained AutoEncoder is essential" (sections/04_results.tex).

Sources (MSE averaged over the 4 horizons):
  no AE                  Tab. 1 'Original' (plain backbone, observation space)
  frozen pre-trained AE  Tab. 1 'w/ LatentTSF' (the default)
  fine-tuned AE + L_Perc Tab. 2 / 8 / 9 / 10, top half: pre-trained AE trained further together with L_Perc;
                         best cell of the 5 x 5 learning-rate grid (AE Dec LR x Enc LR) with at least one
                         LR > 0 (Dec = Enc = 0 is a frozen AE + L_Perc, not a fine-tuned one)
  untrained AE + L_Perc  same tables, bottom half: randomly initialised AE, best cell of the grid
  ** on both: the grid runs also change the loss weights (Sec. 5.4: "all loss weights set to 10"), i.e.
     L_Pred 10, L_Align 10, L_Perc 10, vs. the default alpha = 10, beta = 15 without L_Perc
Cells used for 'fine-tuned' (MSE / MAE):
  Tab. 2  iTransformer Electricity  Dec 1e-5, Enc 5e-5  0.297 / 0.397
  Tab. 8  iTransformer ETTh1        Dec 0,    Enc 1e-5  0.660 / 0.580  (Dec 0, Enc 0 ties)
  Tab. 9  DLinear Electricity       Dec 5e-5, Enc 5e-5  0.265 / 0.365  (Enc 1e-4 ties)
  Tab. 10 DLinear ETTh1             Dec 0,    Enc 1e-5  0.624 / 0.596  (Dec 0, Enc 0: 0.623)
Output: figures/generated/results_4_autoencoder_ablation.pdf
"""
import matplotlib.pyplot as plt
import numpy as np

from _style import FOURTH, FULL_H, FULL_W, LATENT, OBS, THIRD, ds_label, legend_above, save

SETTINGS = [f"{b}\n{ds_label(d)}" for b, d in
            [("iTransformer", "Electricity"), ("iTransformer", "ETTh1"), ("DLinear", "Electricity"), ("DLinear", "ETTh1")]]
SERIES = [  # (MSE per setting, colour, legend label), left to right
    ([.268, .485, .201, .428], OBS, "no AE"),
    ([.194, .441, .182, .411], LATENT, "frozen pre-trained AE"),
    ([.297, .660, .265, .624], THIRD, "fine-tuned AE$^{\\ast\\ast}$ + $\\mathcal{L}_{Perc}^{\\ast}$"),
    ([.351, .832, .325, .700], FOURTH, "untrained AE$^{\\ast\\ast}$ + $\\mathcal{L}_{Perc}^{\\ast}$"),
]


def main() -> None:
    x, w = np.arange(len(SETTINGS)), 0.2
    fig, ax = plt.subplots(figsize=(FULL_W, FULL_H))
    for k, (vals, colour, label) in enumerate(SERIES):
        ax.bar(x + (k - 1.5) * w, vals, w, color=colour, label=label, edgecolor="white", linewidth=0.8)
    ax.set_xticks(x, SETTINGS)
    ax.tick_params(axis="x", length=0)
    ax.set(ylabel="MSE (avg. over T)", xlabel="backbone / dataset (channels)", ylim=(0, 0.9))
    fig.tight_layout()
    legend_above(fig, *ax.get_legend_handles_labels(), handlelength=1.0, columnspacing=1.2)
    save(fig)


if __name__ == "__main__":
    main()

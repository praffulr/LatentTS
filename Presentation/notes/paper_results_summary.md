# LatentTSF paper: every reported result, item by item

Source: Yang et al., *From Observations to States: Latent Time Series Forecasting*, ICML 2026
(arXiv 2602.00297v2), 24 pages, 15 tables, 8 figures. Lower MSE/MAE is better everywhere.
"Δ" = relative change of LatentTSF vs. the same backbone trained in observation space.
Derived numbers (Δ %, counts, medians) are computed by us from the paper's tables.
**⚠** marks numbers that disagree with another place in the paper.

Contents
1. Figures with numbers (Fig. 1, 5, 6, 7, 8; Fig. 3/4 qualitative)
2. Setup tables (Tab. 4, 5, 6)
3. Main accuracy (Tab. 1 = averages of Tab. 7)
4. AutoEncoder analysis (Tab. 2, 8, 9, 10)
5. Latent structure (Tab. 3 = Tab. 11)
6. Decoupling ablation (Tab. 12)
7. Encoder pre-training budget (Tab. 13)
8. Robustness (Tab. 14)
9. Latent dimension (Tab. 15)
10. Cross-table inconsistencies

---

## 1. Figures that report numbers

### Latent Chaos visualisations (Fig. 1 main text; Fig. 6–8 App. B)
Metric: mean normalised Euclidean distance between adjacent time steps (green boxes; lower =
smoother trajectory) and forecasting MAE (brown boxes). Raw data → standard training (100 %) →
LatentTSF training (100 %).

| Figure | Dataset | Backbone | Adj. distance raw → standard → LatentTSF | MAE standard → LatentTSF |
|---|---|---|---|---|
| Fig. 1 | Electricity | iTransformer | 12.94 → 94.03 → 9.25 | 0.375 → 0.299 |
| Fig. 6 | Electricity | TimeBase (panel (c) mislabelled "iTransformer") | 12.94 → 80.70 → 13.89 | 0.322 → 0.295 |
| Fig. 7 | ETTh1 | iTransformer | 10.98 → 46.33 → 5.41 | 0.486 → 0.459 |
| Fig. 8 | ETTh1 | TimeBase | 10.98 → 88.91 → 9.34 | 0.423 → 0.416 |

* Standard training inflates the adjacent distance 4.2–8.1× over the raw data; LatentTSF brings it
  back to ≈ raw level (0.5–1.1×).
* The MAE values match Tab. 7 Avg. for those backbone/dataset pairs.
* ⚠ Fig. 6: LatentTSF distance (13.89) is *above* the raw data (12.94), the only case where it is.
* ⚠ Fig. 6 panel (c) says "iTransformer (LatentTSF)", but its MAE 0.295 is TimeBase's (Tab. 7).
* No numbers are given for the 0 % / 50 % training snapshots; the spectra (bottom rows) are qualitative.

### Fig. 5 (Electricity, TimeBase)
t-SNE and Fourier spectra, standard vs. LatentTSF. Qualitative only; the A2 backup slide uses this figure.

### Fig. 3: loss-weight sensitivity (qualitative, MAE curves)
ETTh1, ETTm1, Electricity × iTransformer, CMoS, DLinear; sweeps the weights of L_Perc, L_Pred, L_Align.
* L_Pred 0 → 5: "substantial" MAE drop everywhere; 5 → 10 marginal.
* L_Align 0 → 5: sharp drop; plateau beyond 5–10.
* L_Perc: non-monotonic, dataset-dependent; small weights sometimes help, large ones hurt →
  switched off in the final recipe.

### Fig. 4: L_Pred × L_Align MAE heatmaps (qualitative)
3 datasets × 3 backbones. Best regions need both losses; broad plateau, no sharp optimum. Chosen
defaults: Pred weight α = 10, Align weight β = 15. Linear / low-capacity backbones are more sensitive.

---

## 2. Setup tables

### Tab. 4: datasets
| Dataset | Channels | Horizons | Split sizes (train, val, test) | Frequency |
|---|---|---|---|---|
| ETTm1 / ETTm2 | 7 | 96/192/336/720 | 34465 / 11521 / 11521 | 15 min |
| ETTh1 / ETTh2 | 7 | 96/192/336/720 | 8545 / 2881 / 2881 | 1 h |
| Electricity | 321 | 96/192/336/720 | 18317 / 2633 / 5261 | 1 h |
| Traffic | 862 | 96/192/336/720 | 12185 / 1757 / 3509 | 1 h |
| Weather | 21 | 96/192/336/720 | 36792 / 5271 / 10540 | 10 min |

⚠ Weather is listed but **no result anywhere** in the paper.

### Tab. 5: common hyperparameters
Lookback L = 720; horizons {96, 192, 336, 720}; 100 epochs, patience 5, cosine LR schedule;
2 encoder / 1 decoder layers, 4 heads, dropout 0.1. AutoEncoder: MLP, AE sequence length 24,
MAE reconstruction loss, frozen. Loss weights: "MSE weight" α = 10, Align weight β = 15.
Hardware (App. D.4): one RTX 4090 (24 GB); Adam; batch size 32 (Electricity, Traffic), 256 (others).

### Tab. 6: per-dataset hyperparameters
| Dataset | d_model | d_ff | Batch | LR |
|---|---|---|---|---|
| ETTh1, ETTm1 | 32 | 64 | 256 | 3e-4 |
| ETTh2, ETTm2 | 64 | 128 | 256 | 3e-4 |
| Electricity, Traffic | 512 | 1024 | 32 | 1e-3 |

⚠ App. D.4 says the learning rate is "selected from {1e-2, 1e-3}", but Tab. 6 uses 3e-4 for all ETT sets.

---

## 3. Main accuracy: Tab. 1 (averages) and Tab. 7 (per horizon)

6 datasets × 6 backbones (CMoS, DLinear, PatchTST, TimeBase, TimeXer, iTransformer) × 4 horizons ×
{MSE, MAE}, each original vs. w/LatentTSF. Tab. 1 = the "Avg." rows of Tab. 7.

### Tab. 1: average MSE / MAE (original → LatentTSF)
| Dataset | CMoS | DLinear | PatchTST | TimeBase | TimeXer | iTransformer |
|---|---|---|---|---|---|---|
| ETTm1 | .368/.389 → .354/.376 | .358/.383 → .349/.375 | .357/.386 → .355/.383 | .370/.388 → .364/.384 | .378/.401 → .361/.386 | .373/.406 → .365/.396 |
| ETTm2 | .275/.332 → .253/.314 | .266/.331 → .251/.316 | .261/.324 → .247/.310 | .264/.324 → .262/.321 | .277/.333 → .254/.317 | .273/.334 → .263/.322 |
| ETTh1 | .433/.441 → .421/.426 | .428/.445 → .411/.428 | .437/.456 → .409/.435 | .420/.423 → .410/.416 | .485/.489 → .432/.454 | .485/.486 → .441/.459 |
| ETTh2 | .367/.411 → .349/.391 | .500/.480 → .363/.407 | .361/.402 → .348/.387 | .389/.435 → .379/.416 | .370/.414 → .362/.400 | .406/.430 → .364/.403 |
| Traffic | .559/.365 → .510/.342 | .525/.373 → **.552/.376** | .982/.629 → .719/.486 | .591/.396 → .539/.356 | 1.270/.721 → .636/.438 | .798/.526 → .672/.464 |
| Electricity | .239/.318 → .187/.284 | .201/.313 → .182/.284 | .389/.456 → .207/.318 | .235/.322 → .203/.295 | .242/.352 → .203/.313 | .268/.375 → .194/.299 |

### Relative MSE change (Avg. rows), %
| Dataset | CMoS | DLinear | PatchTST | TimeBase | TimeXer | iTransformer | mean |
|---|---|---|---|---|---|---|---|
| ETTm1 | −3.8 | −2.5 | −0.6 | −1.6 | −4.5 | −2.1 | −2.5 |
| ETTm2 | −8.0 | −5.6 | −5.4 | −0.8 | −8.3 | −3.7 | −5.3 |
| ETTh1 | −2.8 | −4.0 | −6.4 | −2.4 | −10.9 | −9.1 | −5.9 |
| ETTh2 | −4.9 | −27.4 | −3.6 | −2.6 | −2.2 | −10.3 | −8.5 |
| Traffic | −8.8 | **+5.1** | −26.8 | −8.8 | −49.9 | −15.8 | −17.5 |
| Electricity | −21.8 | −9.5 | −46.8 | −13.6 | −16.1 | −27.6 | −22.6 |
| mean per backbone | −8.3 | −7.3 | −14.9 | −5.0 | −15.3 | −11.4 | **−10.4** (median −6.0) |

### Counts
* Averages: **35 / 36** pairs improve in MSE, 35 / 36 in MAE. Only exception: DLinear on Traffic
  (MSE 0.525 → 0.552, MAE 0.373 → 0.376).
* Per horizon: **135 / 144** cells improve in MSE, **140 / 144** in MAE (+1 tie).
  * MSE not improved: DLinear on Traffic at all 4 horizons; iTransformer ETTm1-96 (0.309 → 0.313);
    TimeBase ETTm2-720 (0.357 → 0.358); CMoS ETTh1-336 (0.437 → 0.438); TimeXer ETTh2-192
    (0.352 → 0.365) and -336 (0.381 → 0.388).
  * MAE not improved: DLinear Traffic-96/192/336; tie: TimeXer ETTh2-192 (0.396).

### Horizon effect (paper: "advantage generally grows with horizon, especially T = 720")
Mean / median relative MSE change over the 36 pairs, per horizon:
T = 96: −9.0 % / −5.3 % · 192: −8.7 % / −5.7 % · 336: −9.5 % / −6.7 % · 720: −11.7 % / −7.2 %.
Biggest T = 720 gains coincide with baseline blow-ups (DLinear ETTh2-720: 0.803 → 0.417;
TimeXer Traffic-720: 1.599 → 0.707; PatchTST Electricity-720: 0.644 → 0.268).

### Channel-count effect (paper: bigger gains on Electricity 321 / Traffic 862 than on ETT 7)
Mean Δ: Electricity −22.6 %, Traffic −17.5 %, vs. ETT −2.5 % … −8.5 %. Holds, but the largest
high-dim gains are on backbones with weak baselines (PatchTST, TimeXer, iTransformer).

### Best model per dataset (best original vs. best LatentTSF, avg. MSE), our view
| Dataset | best original | best LatentTSF | Δ |
|---|---|---|---|
| ETTm1 | 0.357 (PatchTST) | 0.349 (DLinear) | −2.2 % |
| ETTm2 | 0.261 (PatchTST) | 0.247 (PatchTST) | −5.4 % |
| ETTh1 | 0.420 (TimeBase) | 0.409 (PatchTST) | −2.6 % |
| ETTh2 | 0.361 (PatchTST) | 0.348 (PatchTST) | −3.6 % |
| Traffic | 0.525 (DLinear) | 0.510 (CMoS) | −2.9 % |
| Electricity | 0.201 (DLinear) | 0.182 (DLinear) | −9.5 % |

Against the strongest baseline per dataset, the gain is 2–10 %, much smaller than the −10.4 % mean.

---

## 4. AutoEncoder analysis: Tab. 2 (main), Tab. 8, 9, 10 (App. F)

Avg. MSE/MAE over 4 horizons on a 5 × 5 grid (encoder LR × decoder LR ∈ {0, 1e-5, 5e-5, 1e-4, 1e-3}).
All grid runs add L_Perc (MSE on decoded Ŷ), with L_Perc, L_Pred, L_Align weights = 10.
Top half: load pre-trained AE, fine-tune. Bottom half: no pre-training, random 2-layer MLPs.
Reference = default LatentTSF (frozen AE, no L_Perc).

| Table | Backbone / data | Default (frozen) | Load + fine-tune: best … worst MSE | Scratch MLP: best … worst MSE | Original backbone (Tab. 7) |
|---|---|---|---|---|---|
| Tab. 2 | iTransformer / Electricity | 0.194 / 0.299 | 0.297 … 0.457 | 0.351 … 0.452 | 0.268 / 0.375 |
| Tab. 8 | iTransformer / ETTh1 | 0.441 / 0.459 | 0.660 … 0.849 | 0.832 … 0.962 | 0.485 / 0.486 |
| Tab. 9 | DLinear / Electricity | 0.182 / 0.284 | 0.265 … 0.371 | 0.325 … 0.372 | 0.201 / 0.313 |
| Tab. 10 | DLinear / ETTh1 | 0.411 / 0.428 | 0.623 … 0.647 | 0.700 … 0.717 | 0.428 / 0.445 |

* Best fine-tuned cell is +46 % … +53 % MSE above the frozen default; best scratch cell +70 % … +89 %.
* Ranking everywhere: frozen default < load + fine-tune < scratch.
* Every one of the 100 grid cells is **worse than the plain observation-space backbone**.
* Cell "Enc LR 0, Dec LR 0" (AE still frozen, only L_Perc added) is already much worse than the
  default (e.g. 0.352 vs 0.194, Tab. 2), so the damage comes from L_Perc and/or the changed weights
  rather than from fine-tuning.

---

## 5. Latent-space structure: Tab. 3 (main) = Tab. 11 (App. G)

| Dataset | Space | CKA ↓ | Effective rank ↑ | TTC ↑ |
|---|---|---|---|---|
| ETTh1 | observation | – | 2.86 | 0.913 |
| ETTh1 | latent | 0.015 | 3.36 | 0.983 |
| Electricity | observation | – | 7.89 | 0.894 |
| Electricity | latent | 0.023 | 34.90 | 0.967 |

* CKA ≪ 1: latent space is not an identity copy of the observations.
* Effective rank: +17 % (ETTh1), 4.4× (Electricity).
* TTC (cosine of consecutive states): +7.7 % (ETTh1), +8.2 % (Electricity); paper says "~7 %".
* Which backbone produced the latents is not stated. Tab. 11 is captioned "across datasets" but is
  identical to Tab. 3 (same 2 datasets).

---

## 6. Decoupling ablation: Tab. 12 (summary in Sec. 5.5)

DLinear, avg. MSE over 4 horizons (4 decimals).

| Config | ETTh1 | ETTh2 | ETTm1 | ETTm2 | Electricity |
|---|---|---|---|---|---|
| (a) LatentTSF full | 0.4197 | 0.4225 | 0.3543 | 0.2582 | 0.1820 |
| (b) LatentTSF w/o L_Align | 0.4222 | 0.4311 | 0.3562 | 0.2634 | 0.1830 |
| (c) DLinear + L_Align on observations | 0.4274 | 0.5063 | 0.3548 | 0.2595 | 0.1960 |
| (d) DLinear baseline | 0.4275 | 0.5004 | 0.3578 | 0.2661 | 0.2006 |

* Paper: ranking (a) > (b) > (c) ≈ (d) on all five datasets; (b) vs (d) gives −8.8 % on Electricity.
* (a) vs (b), the L_Align contribution: −0.5 % … −2.0 % (largest on ETTh2 and ETTm2).
* (b) vs (d), the latent-space contribution: −0.4 % (ETTm1) … −13.8 % (ETTh2); Electricity −8.8 %.
* ⚠ ETTm1: (c) 0.3548 beats (b) 0.3562, so "(b) > (c)" fails on one of the five datasets.
* (c) vs (d): ETTh2 +1.2 % worse; Electricity −2.3 % better, ETTm2 −2.5 % better (not really "≈").
* Traffic is not included.

---

## 7. Encoder pre-training budget: Tab. 13 (App. I)

DLinear, avg. MSE.

| AE pre-training | ETTh1 | ETTh2 | Electricity |
|---|---|---|---|
| 10 % (50 ep) | 0.4157 | 0.3926 | 0.1914 |
| 30 % (150 ep) | 0.4193 | 0.3998 | 0.1954 |
| 60 % (300 ep) | 0.4204 | 0.4009 | **0.2071** |
| 100 % (500 ep) | 0.4216 | 0.3989 | 0.1951 |
| DLinear baseline | 0.4275 | 0.5004 | 0.2006 |

* Max spread across budgets: 1.4 % (ETTh1), 2.1 % (ETTh2), 8.2 % (Electricity), all as stated.
* The shortest pre-training (10 %) is best on all three datasets.
* ⚠ The caption says "every configuration outperforms the baseline", but Electricity at 60 % (0.2071)
  is **worse** than the baseline (0.2006).

---

## 8. Robustness: Tab. 14 (App. J, summary in Sec. 5.7)

ETTh1, avg. MSE; corruption applied to the inputs.

| Corruption | DLinear orig. | DLinear LatentTSF | Δ | PatchTST orig. | PatchTST LatentTSF | Δ |
|---|---|---|---|---|---|---|
| clean | 0.4275 | 0.4197 | −1.8 % | 0.4366 | 0.4174 | −4.4 % |
| noise σ = 0.1 | 0.4279 | 0.4202 | −1.8 % | 0.4374 | 0.4171 | −4.6 % |
| noise σ = 0.2 | 0.4291 | 0.4218 | −1.7 % | 0.4401 | 0.4170 | −5.2 % |
| noise σ = 0.5 | 0.4379 | 0.4323 | −1.3 % | 0.4624 | 0.4266 | −7.7 % |
| missing 10 % | 0.4453 | 0.4369 | −1.9 % | 0.4490 | 0.4261 | −5.1 % |
| missing 20 % | 0.4713 | 0.4635 | −1.7 % | 0.4698 | 0.4443 | −5.4 % |
| missing 30 % | 0.5125 | 0.5057 | −1.3 % | 0.5044 | 0.4761 | −5.6 % |

* LatentTSF is lower at all 14 corruption levels (paper's claim holds).
* PatchTST: the gap widens with corruption (−4.4 % → −7.7 % / −5.6 %). DLinear: it *shrinks*
  (−1.8 % → −1.3 %), so for DLinear the advantage is a constant offset, not "more graceful degradation".
* The paper highlights PatchTST 30 % missing (0.5044 → 0.4761, −5.6 %) as "most pronounced"; σ = 0.5
  is larger (−7.7 %).
* PatchTST + LatentTSF at σ = 0.1 / 0.2 is slightly better than clean (0.4171, 0.4170 vs 0.4174).
* Single dataset (ETTh1), no error bars.

---

## 9. Latent dimension: Tab. 15 (App. K)

Traffic (C = 862), PatchTST, avg. MSE.

| D | relation | LatentTSF | Baseline |
|---|---|---|---|
| 512 | compression | 0.786 | 0.982 |
| 862 | D = C | 1.084 | 1.297 |

* LatentTSF beats the baseline in both rows (−20 %, −16 %).
* D > 862 ran out of GPU memory.
* ⚠ Two different baselines (0.982 vs 1.297) for the same backbone/dataset.
* ⚠ D = 512 LatentTSF (0.786) ≠ Tab. 7 PatchTST Traffic LatentTSF (0.719).

---

## 10. Cross-table inconsistencies (input for the critical review)

| What | Value A | Value B |
|---|---|---|
| DLinear + LatentTSF, ETTh1 | Tab. 7: 0.411 | Tab. 12 (a) / 13 / 14: 0.4197 … 0.4216 |
| DLinear + LatentTSF, ETTh2 | Tab. 7: 0.363 | Tab. 12 (a): 0.4225; Tab. 13: 0.3926 … 0.4009 |
| DLinear + LatentTSF, ETTm1 | Tab. 7: 0.349 | Tab. 12 (a): 0.3543 |
| DLinear + LatentTSF, ETTm2 | Tab. 7: 0.251 | Tab. 12 (a): 0.2582 |
| DLinear + LatentTSF, Electricity | Tab. 7: 0.182 | Tab. 12 (a): 0.1820 ✓ |
| PatchTST + LatentTSF, ETTh1 clean | Tab. 7: 0.409 | Tab. 14: 0.4174 |
| PatchTST baseline, Traffic | Tab. 7 / 15: 0.982 | Tab. 15 (D = C row): 1.297 |
| PatchTST + LatentTSF, Traffic | Tab. 7: 0.719 | Tab. 15 (D = 512): 0.786 |
| Encoder budget claim | caption: all beat the baseline | Electricity 60 %: 0.2071 > 0.2006 |
| Decoupling ranking | caption: (a) > (b) > (c) on all 5 | ETTm1: (c) < (b) |
| Learning rate | App. D.4: {1e-2, 1e-3} | Tab. 6: 3e-4 (ETT), 1e-3 |
| Weather | Tab. 4 lists it | no results anywhere |
| Fig. 6 label | panel (c) "iTransformer" | numbers are TimeBase's |

Baselines that are consistent across tables: DLinear ETTh1 0.428 ≈ 0.4275; DLinear ETTh2 0.500 ≈
0.5004; DLinear Electricity 0.201 ≈ 0.2006; PatchTST ETTh1 0.437 ≈ 0.4366. The inconsistencies are
mostly on the **LatentTSF** side: Tab. 7 reports better LatentTSF numbers than the ablation tables do.

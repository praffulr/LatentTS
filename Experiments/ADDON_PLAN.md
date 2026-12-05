# Add-on plan: LatentTSF seminar (talk 17.12.2026, report due 24.12.2026)

The add-on answers the open questions from our critical review (slides,
section 05). It covers the directions in the top-level `README.md`:

| README item | Here |
|---|---|
| A.1 Verify the L2 adjacent-step distance / t-SNE of Fig. 1 on another domain (weather, finance) | **Part A** |
| B.2 Variational AutoEncoder | **Part B** (VAE vs. alignment loss) |
| B.1 Recurrent latent variable model (VRNN, Chung et al., 2015) | **Part C** |
| (review) baseline strength, stride, encoder control, seeds | **Part R** + control V5 in Part B |

Priority if time runs short: **R → A → B (V0, V2, V4, V5) → C**. Parts R and A
alone already make a complete add-on. B and C are what make it interesting.

---

## 0. Setup (done once)

```bash
conda env create -f environment.yml          # Linux or macOS
conda activate latentts_env
bash Experiments/tools/setup.sh                    # code at commit 7c8ae94 + datasets
python Experiments/tools/run_repro.py --dataset ETTh1 --model DLinear --mode latent --pred-lens 96 --epochs 1
```

The smoke test above was run on 28.11.2026 on an Apple M4 (MPS): both
`--mode latent` and `--mode original` complete and append a row to
`Experiments/results/results.csv`.

Shared protocol for every experiment below:
* official code and shipped AE checkpoints, paper hyperparameters (`DATASETS.md` §5)
* **3 seeds** (42, 43, 44); report mean ± std; same budget for baseline and LatentTSF
* MSE and MAE on the normalised scale, per horizon and averaged
* log every run to `Experiments/results/` (CSV is appended automatically)

---

## Part R: reproduce a slice of Tab. 1 (and test the stride hypothesis)

**Goal.** Show that our pipeline reproduces the paper before we change anything.
Then test whether the weak Electricity/Traffic baselines come from the
`--step 60` setting (Concern 1).

| Run | Datasets | Backbones | Modes | Horizons | Seeds | Runs |
|---|---|---|---|---|---|---|
| R1 | ETTh1 | DLinear, iTransformer | latent, original | 96, 192, 336, 720 | 3 | 48 |
| R2 (CUDA) | Electricity | DLinear, iTransformer | latent, original | 96, 192, 336, 720 | 3 | 48 |
| R3 (CUDA, optional) | Electricity | iTransformer | latent, original, **`--step 1`** | 96, 720 | 3 | 12 |

```bash
for m in latent original; do
  python Experiments/tools/run_repro.py --dataset ETTh1 --model DLinear --mode $m --seeds 42 43 44
done
python Experiments/tools/run_repro.py --dataset Electricity --model iTransformer --mode original --step 1 --pred-lens 96 720 --seeds 42 43 44
```

**Success criterion.** R1/R2 means within about one std (or ±0.01 MSE) of
Tab. 7. If not, report the gap; that is a result too. R3: if the stride-1
baseline closes most of the gap to LatentTSF, Concern 1 is confirmed.

---

## Part A: does latent chaos generalise? (README A.1)

**Question.** Is the "latent chaos" of Fig. 1 a property of observation-space
training, or an artefact of how the figure compares different spaces?
We test on **Weather** (meteorology, 21 ch., 10 min) and **Exchange-rate**
(finance, 8 ch., daily); shipped AEs exist for both.

**Backbones.** iTransformer and PatchTST. DLinear is purely linear and has no
hidden representation to analyse.

**What is a "point" in the t-SNE?** The paper never says. We define it as
**one test window**, coloured by its start index, matching the colour bars in
Fig. 1. The representation `r_i` is the input of the final output layer:
* Original: input of `model.projector` (iTransformer) / of the flatten head (PatchTST)
* LatentTSF: the predicted latent `Ẑ_Y` before the frozen decoder (the paper's "decoder-pre embedding")
* Raw-data reference: the flattened input window `x_{i:i+L}` and its encoding `E(x)`

Capture `r_i` with a PyTorch forward hook while running the test loader with
stride 1 (`--step 1`). Every panel must use **the same windows**.

**Metrics** (all scale-free, so different spaces are comparable):
1. Normalised adjacent distance
   `d̄ = mean_i ||r_{i+1} - r_i||₂ / mean_{i,j} ||r_i - r_j||₂`
   (denominator from 5,000 random pairs). This is what Fig. 1 should have
   reported; the paper's "normalised" distance is undefined.
2. TTC: mean cosine similarity of consecutive `r_i` (paper App. G).
3. Temporal kNN overlap: share of the 10 nearest neighbours of `r_i` within
   ±24 windows in time.
4. Spectrum: |FFT| of the first principal component of `r_i` over `i`.
5. t-SNE at perplexities 15 / 30 / 50 (qualitative only; t-SNE distances are
   not metric, Wattenberg et al., 2016).

**Controls.** Raw windows; `E(x)` alone (no training); a randomly initialised
backbone (0 % training); checkpoints at 50 % and 100 % training (as in Fig. 1).

**Output for the slides.** One table (rows: raw / E(x) / Original 0-50-100 % /
LatentTSF 0-50-100 %; columns: d̄, TTC, kNN overlap, MAE) per dataset, and one
t-SNE grid. Fill the `\pending{...}` box on slide "A · Does latent chaos appear
beyond electricity?".

Runs: 2 datasets × 2 backbones × 2 modes × 3 seeds at `T = 96` = **24 runs**,
plus the analysis script (CPU is fine).

---

## Part B: probabilistic states, VAE vs. alignment loss (README B.2)

**Question.** The cosine alignment term is only a heuristic surrogate (paper
App. L). If the latent states are *distributions*, can a proper likelihood
replace it? And does any gain come from non-linear "states" or simply from
mixing channels?

| Variant | Stage-1 encoder | Stage-2 loss | Tests |
|---|---|---|---|
| V0 | none (observation space) | MSE on `Ŷ` | baseline |
| V1 | shipped AE | `L_Pred` | what `L_Align` adds |
| V2 | shipped AE | `L_Pred + L_Align` (α=10, β=15) | reproduces paper |
| V3 | VAE, use μ as state | `L_Pred + L_Align` | does a smoother latent help? |
| V4 | VAE | `Σ_t KL( q(z_t∣y_t) ‖ N(μ̂_t, σ̂²_t) )` | principled loss instead of cosine |
| V5a | PCA, D = C, whitened, frozen | `L_Pred + L_Align` | linear channel-mixing control |
| V5b | random orthogonal C → D, frozen, decoder = pseudo-inverse | `L_Pred + L_Align` | "any mixing" control |

**VAE (Stage 1).** Same MLP shape as the shipped AE (`C → d_ff → (μ, log σ²) ∈ R^{2D}`),
same 24-step windows, L1 reconstruction. Loss:
`L = E_q||x − D(z)||₁ + β_KL · KL(q(z|x) || N(0, I))`, sweep
`β_KL ∈ {0.01, 0.1, 1}` on ETTh1 validation with linear KL warm-up over the
first 20 % of epochs (Bowman et al., 2016). Pick by validation reconstruction
plus active units, to avoid posterior collapse.

**V4 (Stage 2).** Set the backbone's `c_out = 2D`; split its output into
`(μ̂, log σ̂²)`, clamp `log σ̂²` to [-6, 6]. The KL between Gaussians is
closed-form. Decode with `D(μ̂)` at test time.

**Implementation.** Upstream `get_autoencoder` only loads its own AE class,
so V3-V5 need our own Stage-2 loop. Write it as its own experiment folder (`Experiments/addon_<name>/`, like `addon_vae_exp1/`)
that imports upstream `data_provider`, `model_dict` and `utils.metrics`
(add the upstream folder to `sys.path`). Reuse the forecasting loop of
`my_train.py`; only the encode/decode and loss functions change. Keep V2 in
the same script as a correctness check: it must match Part R.

**Runs.** ETTh1 + Weather × DLinear + iTransformer × 7 variants ×
T ∈ {96, 336, 720} × 3 seeds ≈ **252 runs** (small datasets; laptop-feasible).
If short on time, drop V1 and V3 first.

**Reading the outcome** (also on the slide):
* V4 ≈ V2: the cosine term is replaceable by a proper likelihood (supports the paper's intuition with a sounder loss).
* V5 ≈ V2: the gain comes from channel mixing, not from learned non-linear states (weakens claim C2).
* V3 > V2: a regularised (smoother) latent helps; connects to latent chaos (measure d̄ from Part A).

---

## Part C: temporal states with a VRNN (README B.1)

**Question.** LatentTSF's encoder is point-wise, so the state space itself has
no dynamics. Does a state space that carries temporal context help?

**Model** (Chung et al., NeurIPS 2015), per time step with a GRU:
* prior `p(z_t | h_{t-1}) = N(μ_{0,t}, diag σ²_{0,t})`
* posterior `q(z_t | x_t, h_{t-1}) = N(μ_{z,t}, diag σ²_{z,t})`
* decoder `p(x_t | z_t, h_{t-1})`, recurrence `h_t = GRU([φ_x(x_t), φ_z(z_t)], h_{t-1})`
* trained with the step-wise ELBO, KL warm-up; `dim(z) = D` (same as the AE), `dim(h) = 64`

**Use.**
1. Pre-train on the training split with 96-step windows; this replaces Stage 1.
2. States = posterior means `μ_{z,t}` (they now depend on the past through `h`).
3. Stage 2 is unchanged: backbone forecasts states, the VRNN decoder maps back.
4. Extra baseline: forecast by rolling out the VRNN prior alone.

**Runs.** ETTh1 + Weather × DLinear × {VRNN-states + Stage 2, VRNN rollout,
V2 reference} × T ∈ {96, 336, 720} × 3 seeds = **54 runs**.
Report MSE/MAE and the Part A metrics (d̄, TTC) on VRNN states.

---

## Statistics and reporting

* Per configuration: mean ± std over 3 seeds; per-horizon and averaged.
* Paired comparison across (dataset, horizon, seed): Wilcoxon signed-rank on
  MSE differences, plus the win count.
* Never put a number on a slide that did not come out of `results.csv`. The
  slides already contain dashed `\pending{}` placeholders for this.

## Timeline

| Dates | Work |
|---|---|
| 28.11 - 04.12 | Part R1 (ETTh1); start R2 on a CUDA machine; write the Part A hook + metric script |
| 05.12 - 10.12 | Part A runs + figures; meet supervisor (mandatory meet-up before the talk) |
| 08.12 - 13.12 | Part B: VAE Stage 1, `latent_variants.py`, V0/V2/V4/V5 first |
| 12.12 - 15.12 | Part C if time allows; fill the slide placeholders; rehearse (Omar: first and last minute 10×) |
| 17.12 | Talk (30 min + 15 min discussion) |
| 18.12 - 24.12 | 1-page add-on report + code to the supervisor |

## Compute notes

* Before scheduling a sweep, time a 1-epoch smoke run per dataset on your
  machine. The paper used one RTX 4090.
* ETTh1, Weather and Exchange-rate are laptop-sized (Apple MPS or CPU).
  Electricity and Traffic (D = 512, up to 862 channels) belong on a CUDA GPU,
  especially with `--step 1`.
* MPS: `run_repro.py` sets `PYTORCH_ENABLE_MPS_FALLBACK=1`, so missing kernels
  fall back to CPU instead of crashing.

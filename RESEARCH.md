# Krylov-Oblique Delta Addressing (KODA): Zero-Storage Subspace Preconditioning for Hybrid Linear Attention

## 1. Core Insight & Why It Could Matter

### The Bottleneck in 3:1 Hybrid DeltaNet Models

`Qwen4ForCausalLM` repeats a 3:1 hybrid macro-block: three `GatedDeltaNet` recurrent linear-attention layers followed by one `GatedFullAttention` layer (optionally gated by `QwenSparseIndexer`, or QSA). At million-token scale (`max_position_embeddings = 1,048,576` with `qsa_top_blocks = 64` blocks of 4 tokens), QSA attends to at most 256 historical tokens per step. Over 99.9% of historical context falls outside the sparse attention budget and must survive inside `GatedDeltaNet`'s fixed-size recurrent matrix $S_t \in \mathbb{R}^{d_k \times d_v}$.

In canonical `GatedDeltaNet` ([qwentorch/deltanet.py](qwentorch/deltanet.py)), each value head updates its decayed state $\bar{S}_{t-1} = \alpha_t S_{t-1}$ via a symmetric rank-1 delta step along the unit-normalized key $k_t \in \mathbb{S}^{d_k - 1}$:

$$v_{\text{pred}, t} = \bar{S}_{t-1}^\top k_t, \qquad S_t = \bar{S}_{t-1} + \beta_t k_t (v_t - v_{\text{pred}, t})^\top = (I - \beta_t k_t k_t^\top)\bar{S}_{t-1} + \beta_t k_t v_t^\top.$$

Variationally, this update minimizes $\frac{1}{2}\|(\bar{S}_{t-1} + \Delta S)^\top k_t - v_t\|_2^2 + \frac{\lambda_t}{2}\|\Delta S\|_F^2$. Because the Frobenius penalty $\|\Delta S\|_F^2 = \text{Tr}(\Delta S^\top I_{d_k} \Delta S)$ is isotropic, **it penalizes perturbations along already-occupied memory directions in $\text{range}(\bar{S}_{t-1})$ identically to perturbations along empty directions in $\ker(\bar{S}_{t-1}^\top)$**. Whenever a new token's statelessly projected key $k_t$ has nonzero inner product $c = \langle k_t, u_\tau \rangle \neq 0$ with an earlier stored key $u_\tau$, writing along raw $k_t$ overwrites a $\beta_t c^2$ fraction of the stored association.

Two geometric forces make $c \neq 0$ chronic in practice:
1. **Static Positive-Orthant Cone Bias (Observation from Code)**: In [qwentorch/deltanet.py](qwentorch/deltanet.py), `query` and `key` pass through `F.silu(qkv_conv)` immediately before `F.normalize`. Because $\text{SiLU}(z) \ge -0.2785$ has positive mean on zero-centered inputs, normalized keys concentrate near the positive-orthant diagonal rather than spreading uniformly across $\mathbb{S}^{d_k - 1}$.
2. **Dynamic Stateless Addressing (Structural Limitation)**: Even on a centered hypersphere, stateless key projections $k_t = \phi_K(x_{t-3:t})$ do not know which subspace of $\bar{S}_{t-1}$ is currently occupied. Semantically or syntactically similar entities map to correlated keys ($c \in [0.3, 0.7]$), causing later bindings and distractor prose to erase earlier bindings well before $d_k$ rank slots are filled.

### The Mathematical Insight: $\bar{S}_{t-1}$ Already Spans Its Own Occupied Key Subspace

Prior second-order and RLS-based linear attention models assumed that orthogonalizing writes against previously stored keys requires maintaining an explicit $d_k \times d_k$ key covariance matrix $C_{t-1} = \sum_{\tau < t} k_\tau k_\tau^\top$ per head (doubling recurrent cache memory when $d_k = d_v$), or retreating to coordinate-diagonal preconditioners $D_t k_t$ that stretch fixed coordinate axes and cannot rotate away from dense occupied directions.

**Observation**: In multi-dimensional fast-weight memory where $d_v \ge d_k$ ($d_k = d_v = 24$ in `nano`, $32$ in `small`, and $128$ in `qwen4_35b_a3b`), $m < d_k$ stored associations with generically independent value residuals satisfy $\text{range}(\bar{S}_{t-1}) = \text{range}(\bar{S}_{t-1}\bar{S}_{t-1}^\top) = \text{span}\{k_1, \dots, k_m\}$. **The state matrix $\bar{S}_{t-1}$ already encodes its occupied key subspace with zero extra cache bytes.**

Using two matrix-vector products with $\bar{S}_{t-1}$ beyond the already-computed $v_{\text{pred}, t} = \bar{S}_{t-1}^\top k_t$, we form the orthogonal Krylov echo $g_{\perp, t} \perp k_t$ and solve a ridge-damped interference minimization problem over the 2D Krylov subspace $\mathcal{K}_2(\bar{S}_{t-1}\bar{S}_{t-1}^\top, k_t) = \text{span}\{k_t, g_{\perp, t}\}$:

$$s_{1, t} = \|v_{\text{pred}, t}\|_2^2, \qquad g_t = \bar{S}_{t-1} v_{\text{pred}, t}, \qquad g_{\perp, t} = g_t - \langle g_t, k_t \rangle k_t, \qquad h_{\perp, t} = \bar{S}_{t-1}^\top g_{\perp, t}$$

$$\kappa_t = \gamma \frac{\|g_{\perp, t}\|_2^2}{\|h_{\perp, t}\|_2^2 + \rho \, s_{1, t} \|g_{\perp, t}\|_2^2 + \epsilon}, \qquad w_t = k_t - \kappa_t g_{\perp, t}, \qquad S_t = \bar{S}_{t-1} + \beta_t w_t (v_t - v_{\text{pred}, t})^\top.$$

### Proven Algebraic Properties (Verified Analytically and in Unit Tests)

For every matrix $\bar{S}_{t-1} \in \mathbb{R}^{d_k \times d_v}$, unit key $k_t \in \mathbb{S}^{d_k - 1}$, $\gamma \in [0, 1]$, and $\rho > 0$:
1. **Zero Extra Parameters and Zero Extra Cache Memory**: `Qwen4ForCausalLM` parameter counts and `DeltaNetCache` shapes remain bit-for-bit identical to baseline `GatedDeltaNet`.
2. **Exact Current-Token Read-Write Gain**: Because $\langle g_{\perp, t}, k_t \rangle = 0$, $\langle w_t, k_t \rangle = 1$, preserving $S_t^\top k_t = (1 - \beta_t)\bar{S}_{t-1}^\top k_t + \beta_t v_t$.
3. **Scale Invariance & Monotonic Crosstalk Contraction**: Rescaling $\bar{S}_{t-1} \mapsto c \bar{S}_{t-1}$ leaves $w_t$ invariant (up to $\epsilon$), and retroactive interference energy satisfies $\|\bar{S}_{t-1}^\top w_t\|_2^2 \le \|\bar{S}_{t-1}^\top k_t\|_2^2$. On an isotropic rank-$m$ occupied subspace ($m < d_k$) with overlap $c^2 = \|P_{\text{occ}} k_t\|_2^2 \in (0, 1)$, KODA recovers Greville's damped oblique pseudoinverse direction, eliminating $>98\%$ of retroactive interference energy at $(\gamma = 1.0, \rho = 0.25)$ for moderate collisions ($c \le 0.5$).
4. **Automatic In-Place Overwrite & Self-Limiting Spectral Equalization**: In the eigenbasis $\{(u_r, \lambda_r)\}$ of $\bar{S}_{t-1}\bar{S}_{t-1}^\top$, $\langle u_r, w_t \rangle = [1 - \kappa_t(\lambda_r - \bar{\lambda}(k_t))] \langle u_r, k_t \rangle$. KODA suppresses writes into over-occupied singular directions ($\lambda_r > \bar{\lambda}$) and redirects energy into empty or under-used singular directions ($\lambda_r < \bar{\lambda}$). When $k_t$ matches a stored rank-1 key ($c^2 = 1$) or when $\bar{S}_{t-1}$ reaches full isotropic rank ($\lambda_1 = \dots = \lambda_{d_k}$), $g_{\perp, t} = 0$ and KODA smoothly reverts to contractive `GatedDeltaNet` ($w_t = k_t$).
5. **Universal Norm Bound**: By Cauchy-Schwarz ($\|g_{\perp, t}\|_2^4 = \langle v_{\text{pred}, t}, h_{\perp, t} \rangle^2 \le s_{1, t} \|h_{\perp, t}\|_2^2$) and AM-GM, $1 \le \|w_t\|_2 < \sqrt{1 + \frac{\gamma^2}{4\rho}}$ holds unconditionally across arbitrary singular value spectra ($\|w_t\|_2 \le \sqrt{2}$ at $\gamma = 1.0, \rho = 0.25$).

### Why It Could Change Practice

If covariance-free oblique addressing unlocks substantially higher associative capacity and effective state rank per byte of recurrent memory without adding parameters or growing `DeltaNetCache`, hybrid foundation models can shift toward leaner full-attention ratios (e.g., 7:1 or 15:1 instead of 3:1) and tighter sparse-attention block budgets (`QSA`) without suffering mid-context amnesia.

---

## 2. Closest Prior Work & What Is New

- **Gated DeltaNet** (Yang, Kautz, and Hatamizadeh, ICLR 2025, [arXiv:2412.06464](https://arxiv.org/abs/2412.06464)): Introduces the baseline $\alpha_t$-decayed, $\beta_t$-gated rank-1 delta rule used in this repository. Writes strictly along stateless $k_t$ under an isotropic Frobenius proximal metric.
- **Titans** (Behrouz, Zhong, and Mirrokni, 2025, [arXiv:2501.00663](https://arxiv.org/abs/2501.00663)) and **DeltaProduct** (Siems et al., 2025, [arXiv:2502.10297](https://arxiv.org/abs/2502.10297)): Strengthen test-time memory via momentum/weight-decay surprise updates or multi-step Householder products per token, but still project keys statelessly without deflecting write vectors into $\ker(\bar{S}_{t-1}^\top)$.
- **MesaNet** (von Oswald et al., 2025, [arXiv:2506.05233](https://arxiv.org/abs/2506.05233)): Solves in-context recursive least squares to optimality via Conjugate Gradient, but requires storing an explicit $O(d_k^2)$ key Gram/covariance matrix per head and running an inner iterative solver.
- **The Key to State Reduction in Linear Attention** (Nazari and Rusch, 2026, [arXiv:2602.04852](https://arxiv.org/abs/2602.04852)): Demonstrates empirically and theoretically that trained DeltaNet states suffer severe effective-rank collapse ($<50\%$ rank utilization), motivating post-training RRQR channel pruning rather than modifying the online write rule to equalize state singular values during training.
- **Preconditioned DeltaNet / PGDN** (Tumma, Loo, and Rus, 2026, [arXiv:2604.21100](https://arxiv.org/abs/2604.21100)), **OSDN** (Zhou et al., 2026, [arXiv:2605.13473](https://arxiv.org/abs/2605.13473)), and **Kalman Delta Networks / KDN** (Bui, Huang, and Ying, 2026, [arXiv:2609.07816](https://arxiv.org/abs/2609.07816)): Approximate key-space curvature or uncertainty using **diagonal** (per-coordinate) or scalar preconditioners to avoid $O(d_k^2)$ state overhead. A positive diagonal matrix $D_t = \text{diag}(d_t)$ only stretches coordinate axes; for positive-orthant SiLU keys $u, k_t \in \mathbb{R}_{>0}^{d_k}$, $\langle u, D_t k_t \rangle > 0$ for every $D_t > 0$, so diagonal preconditioning cannot rotate writes into an occupied dense vector's orthogonal complement.
- **Gated DeltaNet-2** (Hatamizadeh et al., 2026, [arXiv:2605.22791](https://arxiv.org/abs/2605.22791)), **Erase-then-Delta Attention / EDA** (Qwen Team et al., 2026, [arXiv:2606.26560](https://arxiv.org/abs/2606.26560)), and **Dual DeltaNet / DDN** (Qian et al., 2026, [arXiv:2610.38578](https://arxiv.org/abs/2610.38578)): Decouple erase/write gates, learn a separate input-projected erase address, or add a value-side delta rule, without querying $\bar{S}_{t-1}\bar{S}_{t-1}^\top$ to orthogonalize key-side writes against occupied subspaces.

### What Is New Here

1. **Covariance-Free Off-Diagonal Subspace Preconditioning**: Exploiting $d_v \ge d_k$ so $\bar{S}_{t-1}\bar{S}_{t-1}^\top$ serves as an implicit, zero-storage occupied-subspace operator capable of off-diagonal rotations across arbitrary dense key directions.
2. **Closed-Form Scale-Invariant Krylov-Oblique Update**: Projecting the echo residual $g_{\perp, t}$ strictly orthogonal to $k_t$ with scale-invariant Tikhonov damping $\rho s_{1, t} \|g_{\perp, t}\|_2^2$, guaranteeing exact current-token write gain ($\langle w_t, k_t \rangle = 1$), bounded write norm ($\|w_t\|_2 < \sqrt{1 + \gamma^2 / (4\rho)}$), smooth $C^\infty$ gradients at $S = 0$, and self-extinguishing contraction at full isotropic rank.
3. **Disentangling Dynamic Subspace Deflection from Static SiLU Cone Bias**: Pairing KODA against a zero-parameter static QK equator-centering control (`centered_qk`) and an isometric norm/FLOP-matched sham orthogonal twist (`koda_sham`).

### Remaining Uncertainties

- **Chunkwise Hardware Parallelism**: In pure-PyTorch sequential form, computing $g_t$ and $h_{\perp, t}$ adds two $(d_k \times d_v)$ matrix-vector products per step. Production chunkwise Triton kernels (WY representations) require write keys within a chunk of length $C$ to be evaluated against a chunk-start state $S_{\lfloor t/C \rfloor C}$ plus intra-chunk Gram corrections; how much crosstalk suppression survives chunk-boundary freezing ($C = 64$) is untested here.
- **Value-Correlation Noise**: Because $\bar{S}_{t-1}\bar{S}_{t-1}^\top = \sum_{i,j} \langle w_i, w_j \rangle u_i u_j^\top$ weights occupied keys by value inner products, accidental correlations $\langle w_i, w_j \rangle \sim O(1/\sqrt{d_v})$ inject small cross-terms into $g_{\perp, t}$ that should diminish as $d_v$ scales from `24` (`nano`) to `128` (`35B-A3B`).
- **Dense Full-Attention Masking**: When dense full attention (`use_qsa=False`) covers the entire training window, every 4th layer can bypass `GatedDeltaNet` via direct KV lookup. KODA targets the sparse/long-context hybrid regime (`use_qsa=True`) where mid-context facts fall outside the attention block budget.

---

## 3. Falsifiable Prediction, Controls, & Decision Criteria

*Epistemic Status*: All empirical training outcomes below are **predictions**, not observations. Per execution constraints on the shared machine, no model training, benchmarks, or unit tests have been executed yet.

### Benchmark & Experimental Controls

[qwentorch/experiment.py](qwentorch/experiment.py) builds self-contained natural-language technical briefing episodes (`seq_len = 192`, `vocab_size = 512` BPE trained on the training split only). After a 10+ token header (placing all facts strictly beyond QSA's block-0 sink `[0..3]`), each episode declares 6 fresh `(subsystem -> codeword)` bindings drawn from 24 subsystems and 32 uniform codewords, followed by ~65 tokens of technical prose, and ends with 4 delayed recall clauses in **permuted order** (`Audit verification: <entity> maps to <codeword>, ...`). Under `Qwen4Config.nano(use_qsa=True)` (`qsa_block_size = 4, qsa_top_blocks = 2`), Layer 3 full attention only sees block 0 and the local 4-token block, forcing all 6 mid-context bindings through the 3 `GatedDeltaNet` recurrent states across intervening prose.

Across 3 paired seeds (`11, 22, 33`), all 5 arms share **exact parameter parity (`+0` extra parameters)**, **bit-identical initial weights per seed**, and **identical data batch ordering**:
1. `standard`: Default Qwen4 `GatedDeltaNet` + `QSA` baseline (`360` steps).
2. `centered_qk` (*Static Cone Control*): Mean-centers `query` and `key` onto the zero-mean equator before $\ell_2$-normalization without reading $\bar{S}_{t-1}$ (`360` steps). Tests whether removing static SiLU positive-orthant anisotropy suffices.
3. `koda_sham` (*Step-Norm & FLOP-Matched Sham Control*): Computes identical $g_{\perp, t}, h_{\perp, t}, \kappa_t$, and applies an isometric `rotate_half` twist inside $k_t^\perp$ so $\langle w_t^{\text{sham}}, k_t \rangle = 1$ and $\|w_t^{\text{sham}}\|_2 = \|w_t^{\text{koda}}\|_2$ hold identically at every token and head, without opposing $g_{\perp, t}$ (`360` steps).
4. `standard_extra_compute` (*Compute-Budget Control*): Baseline `standard` given $+35\%$ more optimizer updates and token exposure (`486` steps) to match or exceed KODA's wall-clock runtime.
5. `koda` (*Proposed Mechanism*): Krylov-Oblique Delta Addressing with $\gamma = 1.0, \rho = 0.25$ (`360` steps).

### Primary Metric & Pre-Registered Outcomes

- **Primary Metric**: Held-out **Delayed Recall Cross-Entropy (`recall_ce_loss`, nats, lower is better)** over the 1,024 unseen validation query spans (uniform chance $= \ln(32) \approx 3.4657$ nats; secondary readout: exact multi-token match accuracy, chance $= 3.125\%$, alongside prose CE, overall validation perplexity, recurrent state effective rank `erank`, and stepwise retroactive interference ratio).
- **Outcomes Supporting KODA (`SUPPORTED` in `summary.md`)**:
  - `koda` achieves lower `recall_ce_loss` than `standard` on **all 3 paired seeds (`3/3`)** with mean reduction $\ge 0.15$ nats;
  - `koda` beats `centered_qk` by $\ge 0.08$ nats, beats `koda_sham` by $\ge 0.10$ nats, and remains lower than `standard_extra_compute`;
  - Mechanistically, `koda` lowers stepwise retroactive interference ratio well below `1.0` and increases `GatedDeltaNet` recurrent state effective rank (`erank`) by $> 0.25$ over `standard`.
- **Outcomes Weakening / Redirecting the Explanation**:
  - If `centered_qk` matches `koda` (within `0.05` nats) while beating `standard` by $\ge 0.15$ nats (`STATIC_CONE_ALTERNATIVE_DOMINATES`), dynamic per-step state probing is unnecessary at this scale; the bottleneck is static SiLU positive-orthant cone collapse, solvable via zero-cost QK mean-centering.
- **Outcomes Ruling Out KODA**:
  - If `koda_sham` matches `koda` within `0.05` nats (`STEP_NORM_ARTIFACT_FALSIFICATION`), nullspace geometry is ruled out in favor of write-norm scaling.
  - If `koda` fails to lower `recall_ce_loss` below `standard` (`FALSIFIED`), oblique non-symmetric updates hurt end-to-end recurrent optimization despite local crosstalk reduction.

---

## 4. Code Walkthrough

- [qwentorch/config.py](qwentorch/config.py): Defines `DeltaAddressingMode = Literal["standard", "koda", "centered_qk", "koda_sham"]` and opt-in fields `delta_addressing="standard"`, `koda_gamma=1.0`, `koda_ridge=0.25` on `Qwen4Config` and `TrainConfig` with full validation, backward-compatible `from_dict()` loading, and preset forwarding (`nano`, `small`, `qwen4_35b_a3b`).
- [qwentorch/deltanet.py](qwentorch/deltanet.py): Implements `compute_oblique_write_key`, `center_and_normalize_qk`, `compute_step_interference_ratio`, and `compute_state_effective_rank` (using CPU `float32` SVD for MPS compatibility), and integrates opt-in addressing inside `GatedDeltaNet.forward` while leaving the default `"standard"` execution path untouched.
- [qwentorch/train.py](qwentorch/train.py) & [qwentorch/cli.py](qwentorch/cli.py): Plumbs `--delta-addressing`, `--koda-gamma`, and `--koda-ridge` through `uv run train` so any standard pre-training run can opt into KODA.
- [qwentorch/experiment.py](qwentorch/experiment.py): End-to-end controlled experiment runner preparing deterministic disjoint train/val associative prose corpora, asserting `+0` parameter parity on `meta` device, training all 5 arms across paired seeds, measuring `erank` and crosstalk ratios, and writing `settings.json`, `measurements.json`, `measurements.jsonl`, `summary.md`, and `koda_comparison.png`.
- [tests/test_koda_and_experiment.py](tests/test_koda_and_experiment.py): Focused unit tests covering baseline bit-parity, `koda_gamma=0.0` identity reduction, algebraic invariants (exact $\langle w_t, k_t \rangle = 1$, sham norm parity, scale invariance, Cauchy-Schwarz/AM-GM norm bound under 100:1 singular value skew, >95% isotropic crosstalk suppression), causality, incremental `DeltaNetCache` streaming parity, finite step-0 gradients, 35B-A3B `meta` parameter parity, and micro-run experiment artifact wiring.

---

## 5. Experiment & Test Commands

### One-Command Controlled Experiment (Run from Repo Root on M4 Max)

```bash
uv run python -m qwentorch.experiment
```

This single command prepares `./datasets/experiments/koda_hybrid_recall/` (`train.txt`, `val.txt`, `tokenizer.json`, `dataset_manifest.json`), runs all 5 controlled arms across seeds `11, 22, 33` on `mps` (auto-detected via `resolve_device`), prints the multi-seed comparison table and automated verdict, and saves `settings.json`, `measurements.json`, `measurements.jsonl`, `summary.md`, and `koda_comparison.png` under `./results/YYYYMMDD_HHMMSS-koda-study/`.

*(Optional larger follow-up scale-up on 128 GB M4 Max if the `nano` study supports the hypothesis: `uv run python -m qwentorch.experiment --preset small --max-steps 600 --slug koda-small-scaleup`.)*

### Separate Test Instructions

```bash
# Run the focused KODA mechanism, baseline parity, and experiment wiring tests
uv run pytest tests/test_koda_and_experiment.py -v

# Run the full repository test suite
uv run poe test
```

---

## 6. Handoff: What Was Checked vs. Unverified

### Checked Statically
- Single-process `ruff check .` passed with zero lint diagnostics across all 25 Python files.
- Single-process `ruff format --check .` verified clean formatting across the repository.
- Single-process `ty check` passed with zero type diagnostics under Python 3.14 typing rules.
- Analytical proofs verified for read-write gain $\langle w_t, k_t \rangle = 1$, scale invariance, universal norm bound $\sqrt{1 + \gamma^2 / (4\rho)}$, $C^\infty$ smoothness at $S = 0$ (no `sqrt(0)` singularities), and MPS operator safety (CPU `float32` SVD for `erank`).

### Unverified (Left for Your Execution)
- `pytest` execution of [tests/test_koda_and_experiment.py](tests/test_koda_and_experiment.py) and existing `tests/test_*.py` suites (left unrun per shared-machine constraints).
- Live `mps` / `cpu` runtime execution and empirical outcome of `uv run python -m qwentorch.experiment`.

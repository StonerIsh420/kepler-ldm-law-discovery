![License](https://img.shields.io/badge/license-MIT-blue.svg)
![Python](https://img.shields.io/badge/python-3.10%2B-green)
![Status](https://img.shields.io/badge/status-validated-brightgreen)

# Kepler Law Discovery Machine (LDM)

This repo implements the core experiment from the paper:

> **Law-Discovery Machines: Symbolic Regression as a Type for Physics-Aware AI**

The goal is simple:

- Take noisy synthetic orbital data generated from **Kepler’s Third Law**  
  \( T = 2\pi \sqrt{a^3 / \mu} \),
- Train two very different models on the *same* data:
  - A dense **MLP** (black-box regressor),
  - A **Law Discovery Machine (LDM)** based on symbolic regression (PySR),
- Compare how they behave *in distribution* and far **out-of-distribution**.

The LDM is designed to rediscover the *actual law* in closed form (exponents and constant), not just interpolate the dataset.

---

## 1. Overview

### 1.1 What this code does

Running the main script:

```bash
python kepler_ldm_experiment.py --outdir kepler_ldm_out
```

will:

1. **Generate synthetic datasets**:
   - In-distribution (ID): semi-major axis \(a \in [1, 5]\),  
   - Out-of-distribution (OOD): \(a \in [10, 20]\),  
   - Gravitational parameter \(\mu \in [0.5, 2.0]\),
   - Multiplicative Gaussian noise on the period \(T\) (10% default).

2. **Train Model A: MLP baseline**
   - 3-layer MLP (GELU activations) with ~8.5k parameters.
   - Z-score normalized features/targets.
   - Trained with Adam on noisy targets \(T_{\text{obs}}\).

3. **Train Model B: Law-Discovery Machine (LDM)**
   - PySR symbolic regressor, searching over expressions of the form  
     \( f(a, \mu) \) using operators like `+`, `-`, `*`, `/`, `^`, `sqrt`, `log`.
   - Trained directly on noisy targets \(T_{\text{obs}}\).

4. **Evaluate both models**:
   - ID test set (same domain as training),
   - OOD test set (extrapolation region),
   - Metrics: MSE, MAE, and a heuristic **Generalization Efficiency (GE)**.

5. **Export plots and metrics**:
   - `metrics.json` – metrics + discovered equation,
   - `id_scatter.png` – True vs Predicted (ID),
   - `ood_scatter.png` – True vs Predicted (OOD),
   - `pysr_pareto.png` – PySR loss vs complexity (Pareto front).

---

## 2. Installation

> **Recommended**: Use Python **3.10 or 3.11** in a fresh virtual environment.  
> PySR + Julia are still a bit fragile on bleeding-edge Python versions.

### 2.1 Create and activate a venv (Windows example)

```bash
py -3.11 -m venv .venv_ldm
.\.venv_ldm\Scriptsctivate
python -m pip install --upgrade pip
```

### 2.2 Install dependencies

```bash
pip install pysr numpy sympy matplotlib torch
```

> If you want to be explicit about PySR versions, use:  
> `pip install "pysr>=1.5.8"`

### 2.3 Install the PySR Julia backend

PySR uses a Julia backend (`SymbolicRegression.jl`).

Run once:

```bash
python -c "import pysr; print('PySR version:', getattr(pysr, '__version__', 'unknown')); pysr.install()"
```

This will:

- Download/configure Julia if needed,
- Install the symbolic regression backend,
- Set up the bridge so `PySRRegressor` works.

If this step fails, fix it before running the main experiment: the MLP will still run without Julia, but the LDM will not.

---

## 3. Usage

### 3.1 Basic run

From the repo root (with the venv activated):

```bash
python kepler_ldm_experiment.py --outdir kepler_ldm_out
```

This will create the folder:

```text
kepler_ldm_out/
  metrics.json
  id_scatter.png
  ood_scatter.png
  pysr_pareto.png
```

### 3.2 Key CLI options

You can inspect them with:

```bash
python kepler_ldm_experiment.py --help
```

Important ones:

- **Data**
  - `--n_train` (default: 4096)
  - `--n_val` (1024)
  - `--n_test_id` (2048)
  - `--n_test_ood` (2048)
  - `--sigma` – relative noise level (default: 0.10)
  - `--seed` – RNG seed

- **MLP**
  - `--mlp_hidden_dim` (64)
  - `--mlp_n_hidden` (3)
  - `--mlp_batch_size` (256)
  - `--mlp_lr` (1e-3)
  - `--mlp_epochs` (300)

- **PySR (LDM)**
  - `--pysr_niterations` (300)
  - `--pysr_populations` (4)
  - `--pysr_population_size` (64)
  - `--pysr_maxsize` (20)
  - `--pysr_procs` (1)

You can increase `--pysr_niterations`, `--pysr_population_size`, and `--pysr_procs` for heavier searches on bigger CPUs.

---

## 4. Outputs and Interpretation

### 4.1 `metrics.json`

This file contains:

- **MLP metrics**

  ```json
  "mlp": {
    "type": "MLPBaseline",
    "n_parameters": 8577,
    "mse_id": ...,
    "mse_ood": ...,
    "mae_id": ...,
    "mae_ood": ...,
    "generalization_efficiency": ...
  }
  ```

- **LDM (PySR) metrics**

  ```json
  "ldm": {
    "type": "KeplerSymbolicLDM",
    "equation_sympy": "((x0**1.4969) / (x1**0.5025))*6.3114",
    "n_symbolic_params": 3,
    "mse_id": ...,
    "mse_ood": ...,
    "mae_id": ...,
    "mae_ood": ...,
    "generalization_efficiency": ...,
    "estimated_exponents": {
      "alpha": 1.497,
      "beta": -0.5
    }
  }
  ```

Interpretation:

- **Equation**: The LDM recovers a law extremely close to  
  \( T \approx 6.31\, a^{1.497}\, \mu^{-0.5} \),  
  which matches the Kepler/Newton form \( T = 2\pi \sqrt{a^3/\mu} \) up to small deviations from noise and finite search.

- **ID vs OOD**:
  - The MLP gets low MSE on the ID test set, but its OOD error explodes.
  - The LDM keeps low error even in the OOD region and tracks the correct power-law scaling.

- **Generalization Efficiency (GE)**:
  - A **heuristic “capacity-normalized error” score**:
    \[
    \text{GE} =
      \frac{1}{\log_{10}(n_{\text{params}}+2)}
      \cdot
      \frac{1}{( \text{MSE}_\text{OOD} + \varepsilon ) / (\text{MSE}_\text{ID} + \varepsilon )}
    \]
  - Higher GE = better OOD performance per parameter.
  - In typical runs, the LDM’s GE is ~200× higher than the MLP’s.

### 4.2 Plots

![id_scatter](https://github.com/StonerIsh420/kepler-ldm-law-discovery/blob/a1dca02fcb0b1d33b06aae60c0cf017fe3bc0b48/kepler_ldm_out/id_scatter.png) 
- **In-Distribution**

  True \(T\) vs predicted \(T\) for both models within \(a \in [1,5]\).

  - Both MLP and LDM sit close to the diagonal.
  - This shows that the black-box network can interpolate the training domain just fine.

![ood_scatter](https://github.com/StonerIsh420/kepler-ldm-law-discovery/blob/a1dca02fcb0b1d33b06aae60c0cf017fe3bc0b48/kepler_ldm_out/ood_scatter.png)
- **Out-of-Distribution**

  True \(T\) vs predicted \(T\) for \(a \in [10,20]\).

  - Orange (LDM) points stay on the diagonal.
  - Blue (MLP) points sag below the line: the MLP systematically underestimates \(T\) when extrapolating.

  This is the "money plot": the LDM keeps the **global power-law**, the MLP doesn’t.

![pareto](https://github.com/StonerIsh420/kepler-ldm-law-discovery/blob/a1dca02fcb0b1d33b06aae60c0cf017fe3bc0b48/kepler_ldm_out/pysr_pareto.png)
- **Error vs Complexity**

  Loss (MSE, log-scale) vs expression complexity (tree size) from PySR’s hall of fame.

  - Far left: underfitting, very high loss (too simple).
  - Right tail: increasingly baroque expressions that barely reduce loss.
  - The **knee of the curve** corresponds to the clean Kepler-like law (roughly complexity 8) – the simplest expression that fits the data well.

---

## 5. Known Limitations & Notes

- This is intentionally a **toy problem**:
  - Two inputs (\(a\), \(\mu\)),
  - Clean analytic generating law,
  - Moderate noise.
- The point is not that “MLPs are bad,” but that:
  - Black-box models can look great in-distribution while failing qualitatively out-of-distribution.
  - Symbolic regression can discover concise, interpretable laws that extrapolate correctly.

- The **Generalization Efficiency (GE)** metric is a **heuristic**, not a standard statistical quantity. It’s useful for comparing relative “bang per parameter” but should not be treated as a universal benchmark.

---

## 6. Reproducibility

- All random number generation uses NumPy `default_rng(seed)`.
- The datasets, architecture, and PySR settings used in the paper are encoded in:
  - `make_datasets(...)` for data,
  - `MLPBaseline` for the baseline,
  - `KeplerSymbolicLDM` for PySR configuration.

To reproduce a run, log:

- Python version,
- PySR version and Julia backend version,
- The CLI arguments used,
- The generated `metrics.json` and plots.

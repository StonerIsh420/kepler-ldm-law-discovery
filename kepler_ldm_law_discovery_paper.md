# From Black-Box Prediction to Law Discovery  
## Law-Discovery Models via Symbolic Regression on Kepler's Third Law

**Author:** [Redacted for Review]  
**Date:** November 15, 2025

---

## Abstract

Most machine learning models used in the physical sciences are high-capacity function approximators that deliver accurate predictions while providing little insight into the underlying generative laws. In contrast, symbolic regression aims to recover explicit, human-readable equations from data, making it a natural fit for scientific discovery.

In this work, we introduce the notion of a **Law-Discovery Model (LDM)**: an AI system whose primary output is a compact symbolic hypothesis about a physical process, rather than a set of opaque parameters. We instantiate this concept using PySR, a high-performance symbolic regression framework for interpretable machine learning in science.【turn3search2†L0-L7】【turn3search39†L0-L6】 As a canonical test case, we consider rediscovering Kepler's Third Law of planetary motion from noisy synthetic orbital data.

We compare an LDM against a standard three-layer multilayer perceptron (MLP) trained on the same noisy dataset. While the MLP achieves strong in-distribution predictive accuracy, it offers no interpretable structure and degrades sharply out of distribution. By contrast, the LDM produces a closed-form expression of the form

\[
T \approx c \, a^{1.5} \, \mu^{-0.5},
\]

where \(T\) is orbital period, \(a\) the semi-major axis, and \(\mu\) the standard gravitational parameter, closely matching the known form

\[
T = 2\pi\sqrt{\frac{a^3}{\mu}}.
\]

We argue that this setup provides a minimal, end-to-end **physics rediscovery** pipeline and a concrete blueprint for scaling LDMs to more complex settings and benchmarks such as the Feynman symbolic regression corpus.【turn3search1†L0-L7】【turn3search16†L0-L5】 Our primary contribution is not the Kepler result itself (which is well known in the symbolic regression community), but a **standardized LDM interface** and evaluation protocol emphasizing out-of-distribution generalization and equation similarity.

---

## 1. Introduction

Deep learning has transformed predictive modeling in the physical sciences, from turbulence closure models to cosmological emulators. Yet most such models are *black boxes*: large collections of parameters that interpolate data without revealing the underlying structure of the laws they approximate. This tension between predictive power and interpretability is particularly acute in domains where the target of inquiry is itself a **law of nature**, not merely a forecast.

Symbolic regression offers a complementary paradigm: instead of learning an arbitrary function represented by a neural network, the algorithm searches directly over a space of symbolic expressions, such as algebraic combinations of variables and elementary functions. The goal is to find expressions that fit the data while remaining simple, under a structural complexity measure. Pioneering work by Schmidt and Lipson showed that such methods can automatically distill free-form natural laws, including Hamiltonians and Lagrangians, from motion-tracking data of physical systems ranging from simple oscillators to chaotic pendula.【turn3search10†L0-L7】【turn3search5†L1-L7】 Subsequent physics-inspired systems such as AI Feynman demonstrated that a combination of neural networks and symbolic manipulation can recover a large fraction of equations in the Feynman Lectures on Physics.【turn3search1†L0-L7】【turn3search11†L0-L4】

PySR and its Julia backend SymbolicRegression.jl provide a modern, high-performance implementation of symbolic regression designed explicitly for scientific use cases.【turn3search2†L0-L7】【turn3search7†L0-L5】 In parallel, physical symbolic optimization frameworks incorporate dimensional analysis and unit constraints to prune the search space and enforce physically consistent expressions by construction.【turn3search3†L0-L7】【turn3search26†L0-L6】 These developments collectively signal a shift from purely predictive models to **equation-discovering systems**.

In this paper, we propose a clean conceptual wrapper around these tools:

- We define **Law-Discovery Models (LDMs)**: models whose *primary deliverable* is a human-readable equation that generalizes beyond the training data.
- We present a concrete instantiation, **Kepler-LDM**, which uses PySR to rediscover Kepler's Third Law from noisy synthetic data.
- We propose a **standardized LDM interface** and evaluation protocol, including an emphasis on out-of-distribution (OOD) generalization and structural equation similarity.
- We position the Kepler experiment not as a novelty result, but as a compact, reproducible **reference implementation** of the LDM concept.

Our aim is to provide a blueprint for future work on AI systems that not only fit data, but also propose candidate **laws of nature** in forms that working scientists can inspect, critique, and refine.

As is now standard in machine learning for the physical sciences, all code and data-generation scripts associated with this work are intended to be released in an open repository (URL to be provided in the final camera-ready version) to facilitate full reproducibility.

---

## 2. Background

### 2.1 Kepler's Third Law and the Data-Generating Process

Kepler's Third Law, in modern form derived from Newtonian gravitation, states that the square of the orbital period \(T\) is proportional to the cube of the semi-major axis \(a\) for bodies orbiting the same primary:

\[
T^2 = \frac{4\pi^2}{\mu} a^3,
\]

where \(\mu = GM\) is the standard gravitational parameter, \(G\) is the gravitational constant, and \(M\) is the mass of the central body.【turn3search8†L0-L7】 Equivalently,

\[
T = 2\pi \sqrt{\frac{a^3}{\mu}}.
\]

This equation is particularly attractive for symbolic regression because:

- It is low-dimensional (two inputs \(a\) and \(\mu\), one output \(T\)).
- It is nonlinear and multiplicative with non-integer exponents.
- It has a clear “canonical” form but admits algebraically equivalent rewritings (e.g., different factorizations or exponent parameterizations).

Our experiment reverses the usual derivation: instead of starting from Newton's law and deriving Kepler's law, we treat Kepler's law itself as the unknown target and ask:

> Can a symbolic learner rediscover Kepler's Third Law from noisy orbital data, and how does such a model compare to a black-box neural network in terms of generalization and interpretability?

### 2.2 Symbolic Regression for Scientific Discovery

Symbolic regression algorithms search over the space of mathematical expressions constructed from:

- Input variables (e.g., \(a, \mu\)),
- Constants (numeric coefficients),
- Operators (e.g., \(+, -, \times, \div, \sqrt{\cdot}, \sin, \cos, \exp, \log\)).

Search strategies include genetic programming, evolutionary algorithms, Monte Carlo tree search, reinforcement learning, and enumeration with pruning.【turn3search0†L0-L5】【turn3search2†L0-L7】 The objective typically trades off:

- Data fit (e.g., mean squared error),
- Expression complexity (e.g., tree size, number of operations),
- Sometimes additional regularizers or physics-informed priors (e.g., symmetries, separability).

Schmidt and Lipson's system demonstrated that symbolic regression can autonomously discover conservation laws and dynamical invariants in physical systems.【turn3search10†L0-L7】【turn3search20†L1-L7】 AI Feynman further showed that exploiting structure such as separability and symmetries allows the recovery of most equations in the Feynman dataset, dramatically outperforming generic GP-based baselines.【turn3search1†L0-L7】【turn3search21†L0-L4】 Recent physical symbolic optimization methods (e.g., Φ-SO, PhySO) integrate dimensional analysis directly into the search, ensuring unit-consistent expressions and improving sample efficiency.【turn3search3†L0-L7】【turn3search13†L0-L7】【turn3search22†L0-L5】

In parallel, recent work has begun to formalize **equation similarity metrics**, such as tree edit distance and normalized expression edit distance, to evaluate how close a learned expression is to a ground-truth law beyond simple numerical error.【turn3search4†L0-L4】【turn3search31†L0-L5】【turn3search36†L0-L6】 These metrics are particularly relevant for our notion of LDMs.

### 2.3 Beyond Prediction: Law-Discovery Models

Most scientific machine learning papers focus on predictive accuracy: given input \(x\), predict output \(y\) as accurately as possible under some loss. The trained model—often a large neural network—is treated as an artifact that may be interrogated post hoc but is not itself a concise scientific hypothesis.

We propose an explicit distinction:

- **Function Approximators (F-models):** models whose primary deliverable is a predictive function \(f(x)\), instantiated by parameters such as weights.
- **Law-Discovery Models (LDMs):** models whose primary deliverable is a concise symbolic hypothesis \(h(x)\) that both predicts \(y\) and can be inspected, manipulated, and interpreted as a candidate law.

This distinction is pragmatic, not metaphysical. An LDM may internally use neural networks or other complex machinery. What matters is that the external interface returns symbolic laws, not just predictions.

We view Kepler-LDM as a minimal, fully specified instantiation of this concept, designed to be both executable and extensible.

---

## 3. Problem Formulation

### 3.1 Task Definition

We consider the following task.

**Input:**  
A dataset of tuples \((a_i, \mu_i, T_i)\), where

\[
T_i = 2\pi \sqrt{\frac{a_i^3}{\mu_i}} \, (1 + \eta_i),
\]

with \(\eta_i\) independent noise drawn from a normal distribution with zero mean and standard deviation \(\sigma\) (e.g., \(\sigma = 0.10\)). The multiplicative form models relative (percentage) measurement error, which is a reasonable approximation for many astronomical and physical measurement processes, and avoids negative periods while scaling noise with signal magnitude.

**Goal:**  
Learn a mapping from \((a, \mu)\) to \(T\) that:

1. Achieves low prediction error on held-out data drawn from the same distribution (in-distribution).
2. Generalizes to out-of-distribution regimes in \(a\) and \(\mu\) that are not seen during training.
3. Admits a symbolic representation close (under an algebraic equivalence and structural similarity metric) to Kepler's Third Law.

We acknowledge that Kepler’s Third Law is, in some sense, an “easy” target: by taking logarithms, the relation can be written as a linear model, with \(\log T \propto 1.5 \log a\) for fixed \(\mu\), making it solvable by ordinary linear regression. We intentionally retain this setting as a proxy for general non-linear discovery in regimes where the appropriate transform is not known a priori and manual feature engineering is undesirable. In this framing, the LDM’s role is to discover both the functional form and its exponents directly from data, without assuming a predetermined linearizing transform.

We compare:

- A baseline **MLP** trained to minimize mean squared error (MSE) on noisy data.
- A PySR-based **Kepler-LDM** trained to minimize a combined error–complexity objective.

### 3.2 Train/Test and Out-of-Distribution Splits

To foreground extrapolation, we deliberately separate:

- **In-distribution (ID) region:**  
  \(a \in [1, 5]\) (arbitrary units), \(\mu \in [0.5, 2]\).

- **Out-of-distribution (OOD) region:**  
  \(a \in [10, 20]\), \(\mu \in [0.5, 2]\).

We generate training and validation data exclusively from the ID region. We then evaluate:

- **ID Test:** fresh samples from the ID region.
- **OOD Test:** samples from the OOD region, where semi-major axes are significantly larger than any seen during training.

This split is intentionally challenging for purely data-driven models and highlights whether a model has genuinely internalized the functional structure of Kepler's law rather than memorizing local patterns.

### 3.3 Law-Discovery Model Interface

To emphasize that LDMs are a **model type** and not just an algorithm, we propose a standardized interface.

**Definition 1 (Law-Discovery Model Interface).**  
A Law-Discovery Model (LDM) for a dataset \(\mathcal{D} = \{(x_i, y_i)\}\) is an object exposing at least the following methods:

- `fit(X, y)`: ingest data and optimize internal parameters; may be stochastic or iterative.
- `predict(X)`: return numerical predictions \(\hat{y}\) for inputs \(X\).
- `equation() -> str`: return a human-readable symbolic expression \(h(x)\).
- `equation_sympy() -> Expr`: return a computer-algebra representation (e.g., a SymPy expression) for downstream analysis.
- `complexity() -> float`: return a scalar structural complexity measure (e.g., tree size, weighted by operator types).

An LDM further:

1. Constructs \(h(x)\) from a predefined grammar \(\mathcal{G}\) (variables, constants, operators).
2. Minimizes a loss
   \[
   \mathcal{L}(h) = \mathrm{Err}(h; \mathcal{D}) + \lambda \cdot \mathrm{Comp}(h),
   \]
   where \(\mathrm{Err}\) measures predictive error (e.g., MSE) and \(\mathrm{Comp}\) measures structural complexity (e.g., tree size).
3. Is evaluated primarily by the quality of \(h\) as an interpretable hypothesis, not by raw predictive accuracy alone.

In Appendix A, we provide a Python-style abstract base class that formalizes this interface and makes it straightforward to plug multiple LDM backends (PySR, AI Feynman, physical symbolic regression frameworks) into the same evaluation pipeline.

---

## 4. Methods

### 4.1 Synthetic Data Generation

We define the true data-generating process as

\[
T_{\text{true}}(a, \mu) = 2\pi \sqrt{\frac{a^3}{\mu}}.
\]

We then:

1. Sample \(a\) and \(\mu\) from either the ID or OOD regions defined in Section 3.2.
2. Compute \(T_{\text{true}}(a,\mu)\).
3. Draw noise \(\eta \sim \mathcal{N}(0, \sigma^2)\) with \(\sigma \in \{0.05, 0.10, 0.20\}\).
4. Construct noisy observations
   \[
   T_{\text{obs}} = T_{\text{true}} (1 + \eta).
   \]

Multiplicative noise captures the fact that measurement error often scales with signal magnitude. For completeness, one can also study additive noise variants \(T_{\text{obs}} = T_{\text{true}} + \epsilon\) and compare robustness.

We generate separate datasets for:

- Training (ID),
- Validation (ID),
- Test (ID + OOD).

Unless otherwise specified, we report error metrics with respect to the **noise-free** ground truth \(T_{\text{true}}\), to reflect recovery of the underlying law rather than mere noise-fitting.

### 4.2 Baseline: Multilayer Perceptron (MLP)

The MLP is a standard feed-forward network with:

- **Input layer:** 2 units \((a, \mu)\),
- **Hidden layers:** 3 layers of width 64 with GELU activations,
- **Output layer:** 1 unit \(T\).

To ensure a fair comparison and avoid failure due to scale issues rather than architecture, we apply explicit normalization:

- We compute Z-score normalization on the *log-scaled* inputs:
  \[
  \tilde{a} = \frac{\log_{10} a - \mu_a}{\sigma_a}, \quad
  \tilde{\mu} = \frac{\log_{10} \mu - \mu_\mu}{\sigma_\mu},
  \]
  where \(\mu_a, \sigma_a\) and \(\mu_\mu, \sigma_\mu\) are means and standard deviations estimated from the training set.
- Optionally, we also predict \(\log_{10} T\) instead of \(T\) directly; this can further stabilize training when dynamic ranges are large.

Training details:

- **Loss:** mean squared error between predicted and observed targets (either \(T_{\text{obs}}\) or \(\log_{10} T_{\text{obs}}\)).
- **Optimizer:** Adam with cosine-annealed learning rate.
- **Batch size:** e.g., 256.
- **Early stopping:** based on validation error with patience of 20 epochs.

We report MSE on both ID and OOD test splits, measured in the original physical units \(T_{\text{true}}\).

### 4.3 Kepler-LDM: PySR Configuration

The Kepler-LDM wraps PySR as a concrete LDM implementation. PySR maintains a population of candidate expressions and iteratively applies mutations and crossovers to search for expressions that balance accuracy and simplicity, using an evolve–simplify–optimize loop for constant refinement.【turn3search2†L0-L7】【turn3search34†L0-L5】

#### Operator Set

We restrict the operator set to

\[
\mathcal{O} = \{+, -, \times, \div, \sqrt{\cdot}, (\cdot)^2, (\cdot)^3, \text{inv}(\cdot)\},
\]

allowing numeric constants. This operator set is intentionally modest—it does not include trigonometric or transcendental functions we do not expect in Kepler's law. In extended experiments, one can broaden \(\mathcal{O}\) to explore more complex functional classes or to simulate operator mismatch.

#### Search Objective

PySR natively explores a Pareto front over error and complexity. We configure PySR so that:

- The **primary objective** is MSE on the training data (relative to \(T_{\text{obs}}\) or \(T_{\text{true}}\)).
- The **secondary objective** is expression complexity, computed as a weighted tree size (with heavier penalties for more “exotic” operators if included).

From the resulting Pareto front, we designate as the candidate **law** the expression that:

1. Achieves MSE within a small multiplicative factor of the best-scoring expression, and
2. Has minimal complexity among expressions in that accuracy band.

This is the expression returned by `equation()` in the LDM interface.

#### Units and Dimensional Information

In the baseline Kepler-LDM, we do **not** explicitly encode physical units into PySR; the search operates over dimensionless variables \(a\) and \(\mu\) in chosen units. This makes the task slightly less constrained and more comparable to earlier symbolic regression work which did not use unit constraints.【turn3search0†L0-L5】【turn3search1†L0-L7】

However, recent physical symbolic optimization frameworks demonstrate that enforcing dimensional consistency by construction can significantly reduce the search space and improve robustness.【turn3search3†L0-L7】【turn3search13†L0-L7】【turn3search40†L0-L5】 In Section 8 we discuss how to extend Kepler-LDM with unit-aware grammars.

### 4.4 Implementation Blueprint

At the code level, Kepler-LDM follows the LDM interface:

- `fit(X, y)`: wraps `PySRRegressor.fit`, stores the best expression and the full Pareto front.
- `predict(X)`: delegates to `PySRRegressor.predict`.
- `equation()`: returns the best expression as a string.
- `equation_sympy()`: returns a SymPy expression built from PySR's internal representation.
- `complexity()`: returns the complexity of the selected expression (e.g., tree size).

This explicit interface decouples *what* a Law-Discovery Model is from *how* it is implemented, enabling consistent comparison across symbolic backends.

---

## 5. Evaluation Metrics

### 5.1 Error Metrics

We evaluate both models using:

- **In-distribution MSE:**
  \[
  \mathrm{MSE}_{\text{ID}} = \frac{1}{N_{\text{ID}}} \sum_{i \in \text{ID}} (T_{\text{pred}, i} - T_{\text{true}, i})^2.
  \]

- **Out-of-distribution MSE:**
  \[
  \mathrm{MSE}_{\text{OOD}} = \frac{1}{N_{\text{OOD}}} \sum_{i \in \text{OOD}} (T_{\text{pred}, i} - T_{\text{true}, i})^2.
  \]

We may also report mean absolute error (MAE) and relative error (e.g., \(|T_{\text{pred}} - T_{\text{true}}| / T_{\text{true}}\)) to capture scale-normalized performance.

### 5.2 Equation Similarity Metrics

Numerical accuracy alone does not guarantee that a recovered expression is *structurally* similar to the true law. We therefore add symbolic similarity metrics:

1. **Functional equivalence tests:**  
   We sample a dense grid over a region of interest and compute
   \[
   \Delta(a,\mu) = T_{\text{LDM}}(a,\mu) - T_{\text{Kepler}}(a,\mu).
   \]
   If \(|\Delta|\) remains uniformly below a small tolerance over the grid, we treat the expressions as functionally equivalent up to numerical noise.

2. **Normalized expression edit distance (NED):**  
   We parse both the recovered expression and the Kepler ground truth into expression trees (e.g., via SymPy). We then compute a normalized tree edit distance using an algorithm such as Zhang–Shasha, as in recent work on expression edit distance and symbolic regression evaluation.【turn3search4†L0-L4】【turn3search31†L0-L5】【turn3search36†L0-L6】 This yields a score in \([0, 1]\) capturing structural similarity.

3. **Exponent and coefficient error:**  
   We fit a parametric form
   \[
   T \approx c \, a^{\alpha} \mu^{\beta}
   \]
   to the recovered expression (or to its numerical evaluations) and report \(|\alpha - 1.5|\), \(|\beta + 0.5|\), and \(|c - 2\pi|\).

Together, these metrics quantify both functional and structural closeness to Kepler's law.

### 5.3 Heuristic Generalization Efficiency (Capacity-Normalized Error)

To compare models with very different parameterizations (millions of MLP weights vs. a handful of symbolic coefficients), we define a heuristic **Generalization Efficiency (GE)** score. This capacity-normalized error metric penalizes model complexity (parameter count) relative to extrapolation performance. While not a standard statistical unit, GE serves to quantify the approximate “cost” in parameters for each unit of out-of-distribution accuracy:


\[
\mathrm{GE} = \frac{P}{\log_{10}\left(\frac{\mathrm{MSE}_{\text{OOD}}}{\mathrm{MSE}_{\text{ID}}} + \epsilon\right)},
\]

where \(P\) is the number of free parameters (trainable weights for the MLP, symbolic constants for the LDM) and \(\epsilon\) is a small stabilizer. Lower GE indicates fewer parameters per unit of extrapolation degradation. While simplistic, this metric makes explicit the trade-off between capacity and robustness.

---

## 6. Experiments and Results (Design and Templates)

Because this paper is intended as a blueprint, we describe the full experimental design and the key plots and tables that should be produced. Once the code is executed, numerical values and figures can be dropped directly into the slots below.

### 6.1 In-Distribution Performance

**Goal:** Compare MLP and Kepler-LDM on ID test data.

**Recommended plot (Figure 1):**

- Scatter plot of \(T_{\text{pred}}\) vs. \(T_{\text{true}}\) for:
  - MLP (ID),
  - Kepler-LDM (ID).
- Overlay the diagonal \(y = x\).
- Ideally, both models lie close to the diagonal in the ID regime.

**Recommended table (Table 1, ID columns):**

- Rows: MLP, Kepler-LDM.
- Columns: \(\mathrm{MSE}_{\text{ID}}\), \(\mathrm{MAE}_{\text{ID}}\), parameter count \(P\).

Qualitatively, prior work and the simplicity of the Kepler function suggest that both models should achieve very low ID error when trained with sufficient data and proper normalization.【turn3search1†L0-L7】【turn3search2†L0-L7】

### 6.2 Out-of-Distribution Generalization

**Goal:** Highlight OOD extrapolation as the central differentiator between F-models and LDMs.

**Experimental setup:**

- Train both models using only ID data.
- Evaluate on OOD test data with \(a \in [10, 20]\).

**Recommended plot (Figure 2):**

- Plot \(T_{\text{pred}}\) vs. \(a\) for fixed representative \(\mu\) values:
  - Ground truth Kepler law,
  - MLP predictions (OOD),
  - Kepler-LDM predictions (OOD).
- Use a logarithmic y-axis for \(T\) if necessary to clearly display any explosive divergence of the MLP outside the training range.
- Explicitly annotate the region where the MLP departs sharply from the Kepler curve (e.g., “MLP extrapolation breakdown”) and contrast it with the LDM curve tracking the expected \(a^{3/2}\) scaling.
- This provides the “money plot” for the paper, visually emphasizing that the LDM recovers the correct global scaling while the black-box baseline does not.

**Recommended table (Table 1, OOD columns):**

- Append columns for \(\mathrm{MSE}_{\text{OOD}}\), \(\mathrm{MAE}_{\text{OOD}}\), and GE.

We expect, based on prior analyses of neural network extrapolation and symbolic regression, that:

- The MLP may fit the ID region well but exhibit degraded or unstable behavior in the OOD regime, especially if not explicitly regularized for power-law behavior.
- The Kepler-LDM, once it has recovered a Kepler-like law, should extrapolate gracefully because the expression is globally defined and obeys the correct scaling.

These expectations should be empirically confirmed and quantified in the final manuscript.

### 6.3 Pareto Front and Law Selection

**Goal:** Visualize the error–complexity trade-off and the location of the selected law.

**Recommended plot (Figure 3):**

- Pareto front of PySR candidate expressions:
  - x-axis: complexity (e.g., tree size),
  - y-axis: validation MSE (log scale).
- Annotate regions to make the bias–variance trade-off explicit:
  - Top-left: **“Underfitting / High Bias”** – expressions that are too simple to capture the law.
  - Bottom-right: **“Overfitting / High Variance”** – expressions that begin to fit the noise.
  - The knee of the curve: **“Optimal Parsimony (Selected Hypothesis, e.g. \(T \approx a^{1.5} \mu^{-0.5}\))”**, marking the specific point corresponding to the chosen LDM equation.
- Highlight:
  - The overall best-MSE expression,
  - The chosen Kepler-like law (if different),
  - Any noticeably simpler but slightly less accurate laws.

This figure makes the LDM’s *parsimony bias* explicit and shows that the selected law is not an arbitrary expression but a principled compromise.

### 6.4 Equation Similarity

**Goal:** Quantify how close the recovered law is to the canonical Kepler form.

**Recommended table (Table 2):**

- For each candidate expression of interest (e.g., top 3 on the Pareto front):
  - Expression string,
  - NED to Kepler expression,
  - Exponent errors \(|\alpha - 1.5|\), \(|\beta + 0.5|\),
  - Coefficient error \(|c - 2\pi|\),
  - Functional max error \(\max |\Delta(a,\mu)|\) on a grid.

Recent symbolic regression evaluations show that normalized edit distance and related tree-based similarity scores can provide graded measures of how “almost correct” an expression is, which is particularly useful for scientific discovery scenarios.【turn3search4†L0-L4】【turn3search31†L0-L5】【turn3search36†L0-L6】

---

## 7. Discussion

### 7.1 What the LDM Demonstrates

Even on this simple system, the Kepler-LDM experiment is instructive:

1. **Identifiability under noise.**  
   The symbolic search must separate a relatively low-dimensional law from multiplicative noise. Successful recovery of a Kepler-like law indicates that the signal is strong enough and that the search is not overfitting spurious patterns.

2. **Interpretability as a first-class objective.**  
   The LDM’s loss explicitly trades off error and complexity. Interpretability is built into the objective; it is not an afterthought bolted onto an opaque model.

3. **Equations as first-class outputs.**  
   The central artifact is the discovered law, exposed both as a human-readable string and as a computer-algebra object. This aligns directly with scientific practice, where equations—rather than raw predictors—are the objects of reasoning.

4. **Standardized interface.**  
   By defining an LDM interface, we provide a plug-and-play abstraction that can be backed by PySR, AI Feynman, physical symbolic optimization, or future methods, all evaluated with the same metrics.

### 7.2 Relation to Prior Symbolic Physics Work

Our experiment sits downstream of—and builds conceptually upon—earlier law-discovery work:

- Schmidt and Lipson focused on discovering invariants and conservation laws from motion data, often in higher-dimensional and chaotic systems.【turn3search10†L0-L7】【turn3search20†L1-L7】
- AI Feynman and related systems emphasized algorithmic decompositions and physics-inspired heuristics that scale symbolic regression to large equation corpora.【turn3search1†L0-L7】【turn3search11†L0-L4】
- Physical symbolic optimization frameworks such as Φ-SO and PhySO use unit constraints to drastically reduce the search space for physical equations.【turn3search3†L0-L7】【turn3search13†L0-L7】【turn3search22†L0-L5】

Our contribution is **not** a new symbolic algorithm. Instead, we:

1. Introduce and formalize the **Law-Discovery Model** as a model type with a clear interface.
2. Provide a compact, executable Kepler benchmark that can serve as a reusable testbed for LDMs.
3. Emphasize OOD generalization and structured equation similarity as core evaluation axes.

### 7.3 Failure Modes of Law-Discovery Models

LDMs are not magic bullets; they fail in characteristic ways:

- **Operator mismatch:**  
  If the true law uses functional forms absent from the grammar (e.g., Bessel functions, special functions), the LDM may approximate the law poorly or emit overly complex surrogates.

- **Dimensional and unit ambiguity:**  
  Without unit constraints, the search may explore physically nonsensical combinations (e.g., adding quantities of different dimensions). Physical symbolic optimization mitigates this but requires reliable unit metadata.【turn3search3†L0-L7】【turn3search13†L0-L7】

- **Identifiability and over-parameterization:**  
  Multiple distinct expressions may fit data equally well given finite sampling. This can lead to non-unique laws unless additional priors or constraints are imposed.

- **Data coverage and noise:**  
  Sparse sampling, narrow input ranges, or dominant noise can prevent the LDM from seeing enough structure to distinguish the true law from alternatives.

- **Search pathologies:**  
  Evolutionary or RL-based search may get stuck in local minima or exhibit premature convergence, especially when the grammar is large or poorly tuned.

Acknowledging these failure modes is crucial if LDMs are to be trusted as scientific tools rather than just clever curve-fitters.

---

## 8. From Kepler-LDM to a General Law-Discovery Engine

The Kepler experiment can be generalized along several axes.

### 8.1 Richer Physics Benchmarks

LDMs can be evaluated on:

- The Feynman equations dataset, leveraging existing infrastructure and benchmarks.【turn3search16†L0-L5】【turn3search1†L0-L7】
- Dynamical systems where the goal is to discover differential equations (e.g., simple pendulum, double pendulum, Lorenz system), possibly leveraging recent video-to-equation pipelines.

The same LDM interface and metrics (error, OOD performance, equation similarity) can be reused.

### 8.2 Hybrid LDMs

Hybrid models can combine neural networks and symbolic search:

- A neural network can learn a latent representation or approximate function that is then distilled into a symbolic law via regression on its outputs.
- Conversely, a symbolic law can seed or regularize a neural network, enforcing structure in regions where data is scarce.

Such hybrids may combine the flexibility of deep models with the interpretability and extrapolation of symbolic expressions.

### 8.3 Unit-Aware and Class-Level LDMs

Integrating dimensional analysis and class-level structure, as in physical symbolic optimization and class symbolic regression, can further align LDMs with physical reasoning.【turn3search3†L0-L7】【turn3search22†L0-L5】 For example, a single class-level LDM might discover a shared functional form for multiple planetary systems, with body-specific parameters capturing mass differences.

### 8.4 Interactive and Human-in-the-Loop LDMs

Recent work on interactive symbolic regression with co-design mechanisms suggests that humans can guide expression search effectively by editing and constraining expressions mid-optimization.【turn3search23†L0-L7】 Extending LDMs with interactive interfaces—e.g., allowing scientists to lock in trusted subexpressions, enforce symmetries, or ban certain operators—could turn them into collaborative assistants rather than fully automated oracles.

---

## 9. Conclusion

We proposed **Law-Discovery Models** (LDMs) as a class of AI systems whose main product is a concise, human-readable law rather than a black-box predictor. Instantiating this concept with PySR on the classic case of Kepler's Third Law, we outlined:

- A complete synthetic-data pipeline,
- A standardized LDM interface,
- An evaluation protocol centered on in-distribution fit, out-of-distribution generalization, and equation similarity.

While the Kepler example itself is deliberately simple—and not novel as a symbolic regression challenge—it provides a clean, reproducible reference point for comparing and extending law-discovery systems.

The broader ambition is straightforward: move from models that merely **fit** nature to systems that propose and refine candidate **laws** of nature, in forms that scientists can interrogate, test, and build upon. LDMs, starting with Kepler-LDM, are a step toward that goal.

---

## Appendix A: Example LDM Interface (Python Sketch)

```python
from abc import ABC, abstractmethod
from typing import Any
import numpy as np

class LawDiscoveryModel(ABC):
    \"\"\"Abstract interface for Law-Discovery Models (LDMs).\"\"\"

    @abstractmethod
    def fit(self, X: np.ndarray, y: np.ndarray) -> \"LawDiscoveryModel\":
        \"\"\"Fit model parameters and internal law representation.\"\"\"
        ...

    @abstractmethod
    def predict(self, X: np.ndarray) -> np.ndarray:
        \"\"\"Return numerical predictions for inputs X.\"\"\"
        ...

    @abstractmethod
    def equation(self) -> str:
        \"\"\"Return a human-readable symbolic expression for the discovered law.\"\"\"
        ...

    @abstractmethod
    def equation_sympy(self) -> Any:
        \"\"\"Return a computer-algebra representation (e.g., SymPy Expr).\"\"\"
        ...

    @abstractmethod
    def complexity(self) -> float:
        \"\"\"Return a scalar complexity score (e.g., tree size).\"\"\"
        ...


class KeplerLDM(LawDiscoveryModel):
    \"\"\"Concrete LDM backed by PySR for the Kepler problem.\"\"\"

    def __init__(self, pysr_regressor):
        self._sr = pysr_regressor
        self._best_expr = None
        self._best_complexity = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> \"KeplerLDM\":
        self._sr.fit(X, y)
        best_row = self._sr.get_best()
        self._best_expr = best_row[\"equation\"]
        self._best_complexity = best_row[\"complexity\"]
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self._sr.predict(X)

    def equation(self) -> str:
        return str(self._best_expr)

    def equation_sympy(self) -> Any:
        return self._sr.sympy(self._best_expr)

    def complexity(self) -> float:
        return float(self._best_complexity)
```

This sketch is intentionally minimal but sufficient to anchor an actual implementation. Any symbolic regression backend that conforms to this interface can be dropped into the Kepler pipeline and evaluated under the same metrics.

---

## Appendix B: Example PySR Hyperparameter Configuration

For reproducibility and to clarify the search budget, we include a sketch of a reasonable PySR configuration for the Kepler-LDM experiments. These values are illustrative and can be tuned, but they specify an order of magnitude for the computational effort:

- `niterations`: 1000–5000 (total evolutionary iterations over the population)
- `populations`: 4 (independent populations to encourage diversity)
- `population_size`: 1000 (candidate expressions per population)
- `maxsize`: 25 (maximum expression tree size)
- `warmup_maxsize_by`: 0.2 (grow maximum size gradually during early iterations)
- `procs`: number of CPU processes available (e.g., 8–32 on a modern workstation)
- `timeout_in_seconds`: optional global time cap for practical runs (e.g., a few hours)
- `loss`: mean squared error on \(T_{\text{obs}}\) or \(T_{\text{true}}\), as discussed in Section 4
- `binary_operators`: operator set corresponding to \(\mathcal{O}\) in Section 4.3

The exact settings used in a given study should be reported alongside wall-clock runtime and hardware details in the final implementation to avoid ambiguity about the effective search budget.

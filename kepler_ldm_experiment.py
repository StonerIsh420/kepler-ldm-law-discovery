"""
Kepler Law-Discovery Machine experiment.

This script generates synthetic orbital data from Kepler's Third Law,
trains a baseline neural network (MLP) and a Law-Discovery Model (LDM)
backed by PySR symbolic regression, and compares their interpolation
and extrapolation performance.

Expected usage (from shell):

    python kepler_ldm_experiment.py --outdir kepler_ldm_out

Environment requirements
------------------------
- Python 3.8–3.11 (PySR is currently not stable on 3.12+)
- numpy, matplotlib, torch, sympy, pandas
- pysr 0.3+ installed and working with Julia

If PySR cannot be imported, this script will raise a clear error
message at startup.
"""

import argparse
import json
import math
import os
from dataclasses import dataclass
from typing import Dict, Tuple, Optional

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
import sympy as sp

# -------------------------------------------------------------------
# PySR import with explicit error if unavailable
# -------------------------------------------------------------------

HAVE_PYSR = False
_PYSR_IMPORT_ERROR: Optional[Exception] = None
PySRRegressor = None  # type: ignore

try:
    # Canonical import path in current PySR versions
    from pysr import PySRRegressor as _PySRRegressor  # type: ignore

    PySRRegressor = _PySRRegressor
    HAVE_PYSR = True
except Exception as e_root:
    # Try the legacy module path just in case
    try:
        from pysr.sr import PySRRegressor as _PySRRegressor  # type: ignore

        PySRRegressor = _PySRRegressor
        HAVE_PYSR = True
    except Exception as e_legacy:
        HAVE_PYSR = False
        # Keep a compact error chain for later
        _PYSR_IMPORT_ERROR = e_legacy if isinstance(e_legacy, Exception) else e_root


# -------------------------------------------------------------------
# Data generation
# -------------------------------------------------------------------

def kepler_period(a: np.ndarray, mu: np.ndarray) -> np.ndarray:
    """Kepler's Third Law: T = 2 * pi * sqrt(a^3 / mu)."""
    return 2.0 * math.pi * np.sqrt((a ** 3) / mu)


def sample_kepler(
    n: int,
    a_range: Tuple[float, float],
    mu_range: Tuple[float, float],
    sigma: float,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Sample n points from the Kepler data-generating process.

    Returns:
        X        : shape (n, 2), columns [a, mu]
        T_true   : shape (n,)
        T_obs    : shape (n,) with multiplicative Gaussian noise:
                   T_obs = T_true * (1 + eta), eta ~ N(0, sigma).
    """
    a = rng.uniform(a_range[0], a_range[1], size=n)
    mu = rng.uniform(mu_range[0], mu_range[1], size=n)

    T_true = kepler_period(a, mu)
    noise = rng.normal(loc=0.0, scale=sigma, size=n)
    T_obs = T_true * (1.0 + noise)

    X = np.stack([a, mu], axis=1).astype(np.float64)
    T_true = T_true.astype(np.float64)
    T_obs = T_obs.astype(np.float64)
    return X, T_true, T_obs


@dataclass
class KeplerDatasets:
    X_train: np.ndarray
    y_train_true: np.ndarray
    y_train_obs: np.ndarray
    X_val: np.ndarray
    y_val_true: np.ndarray
    y_val_obs: np.ndarray
    X_test_id: np.ndarray
    y_test_id_true: np.ndarray
    y_test_id_obs: np.ndarray
    X_test_ood: np.ndarray
    y_test_ood_true: np.ndarray
    y_test_ood_obs: np.ndarray


def make_datasets(
    n_train: int = 4096,
    n_val: int = 1024,
    n_test_id: int = 2048,
    n_test_ood: int = 2048,
    sigma: float = 0.10,
    seed: int = 0,
) -> KeplerDatasets:
    """
    Generate in-distribution and out-of-distribution Kepler datasets.

    ID region:    a in [1, 5]
    OOD region:   a in [10, 20]
    mu range:     [0.5, 2.0]
    """
    rng = np.random.default_rng(seed)

    a_id = (1.0, 5.0)
    a_ood = (10.0, 20.0)
    mu_range = (0.5, 2.0)

    # ID region: train + val + test_id
    X_id, T_id_true, T_id_obs = sample_kepler(
        n_train + n_val + n_test_id, a_id, mu_range, sigma, rng
    )

    X_train = X_id[:n_train]
    y_train_true = T_id_true[:n_train]
    y_train_obs = T_id_obs[:n_train]

    X_val = X_id[n_train:n_train + n_val]
    y_val_true = T_id_true[n_train:n_train + n_val]
    y_val_obs = T_id_obs[n_train:n_train + n_val]

    X_test_id = X_id[n_train + n_val :]
    y_test_id_true = T_id_true[n_train + n_val :]
    y_test_id_obs = T_id_obs[n_train + n_val :]

    # OOD region
    X_test_ood, T_ood_true, T_ood_obs = sample_kepler(
        n_test_ood, a_ood, mu_range, sigma, rng
    )

    return KeplerDatasets(
        X_train=X_train,
        y_train_true=y_train_true,
        y_train_obs=y_train_obs,
        X_val=X_val,
        y_val_true=y_val_true,
        y_val_obs=y_val_obs,
        X_test_id=X_test_id,
        y_test_id_true=y_test_id_true,
        y_test_id_obs=y_test_id_obs,
        X_test_ood=X_test_ood,
        y_test_ood_true=T_ood_true,
        y_test_ood_obs=T_ood_obs,
    )


# -------------------------------------------------------------------
# MLP baseline
# -------------------------------------------------------------------

class KeplerMLP(nn.Module):
    def __init__(self, in_dim: int = 2, hidden_dim: int = 64, n_hidden: int = 3):
        super().__init__()
        layers = []
        dim = in_dim
        for _ in range(n_hidden):
            layers.append(nn.Linear(dim, hidden_dim))
            layers.append(nn.GELU())
            dim = hidden_dim
        layers.append(nn.Linear(dim, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class MLPBaseline:
    """
    Baseline MLP with Z-score normalization on inputs and targets.
    """

    def __init__(
        self,
        in_dim: int = 2,
        hidden_dim: int = 64,
        n_hidden: int = 3,
        batch_size: int = 256,
        lr: float = 1e-3,
        epochs: int = 300,
        device: Optional[str] = None,
        weight_decay: float = 0.0,
    ):
        self.model = KeplerMLP(in_dim=in_dim, hidden_dim=hidden_dim, n_hidden=n_hidden)
        self.batch_size = batch_size
        self.lr = lr
        self.epochs = epochs
        self.weight_decay = weight_decay

        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.model.to(self.device)

        # normalization stats
        self.x_mean: Optional[np.ndarray] = None
        self.x_std: Optional[np.ndarray] = None
        self.y_mean: Optional[float] = None
        self.y_std: Optional[float] = None

    def _compute_norm_stats(self, X: np.ndarray, y: np.ndarray) -> None:
        self.x_mean = X.mean(axis=0, keepdims=True)
        self.x_std = X.std(axis=0, keepdims=True)
        self.x_std[self.x_std < 1e-8] = 1.0

        self.y_mean = float(y.mean())
        self.y_std = float(y.std())
        if self.y_std < 1e-8:
            self.y_std = 1.0

    def _normalize_X(self, X: np.ndarray) -> np.ndarray:
        assert self.x_mean is not None and self.x_std is not None
        return (X - self.x_mean) / self.x_std

    def _normalize_y(self, y: np.ndarray) -> np.ndarray:
        assert self.y_mean is not None and self.y_std is not None
        return (y - self.y_mean) / self.y_std

    def _denormalize_y(self, y_norm: np.ndarray) -> np.ndarray:
        assert self.y_mean is not None and self.y_std is not None
        return y_norm * self.y_std + self.y_mean

    def fit(self, X: np.ndarray, y: np.ndarray, X_val=None, y_val=None) -> "MLPBaseline":
        """
        Fit the MLP on noisy observations y (T_obs).

        X, y are numpy arrays with shapes (n, 2) and (n,).
        """
        self._compute_norm_stats(X, y)
        Xn = self._normalize_X(X)
        yn = self._normalize_y(y)

        X_tensor = torch.from_numpy(Xn.astype(np.float32))
        y_tensor = torch.from_numpy(yn.astype(np.float32)).unsqueeze(-1)

        ds = TensorDataset(X_tensor, y_tensor)
        dl = DataLoader(ds, batch_size=self.batch_size, shuffle=True)

        optimizer = torch.optim.Adam(
            self.model.parameters(), lr=self.lr, weight_decay=self.weight_decay
        )
        loss_fn = nn.MSELoss()

        if X_val is not None and y_val is not None:
            Xv = self._normalize_X(X_val)
            yv = self._normalize_y(y_val)
            Xv_t = torch.from_numpy(Xv.astype(np.float32)).to(self.device)
            yv_t = torch.from_numpy(yv.astype(np.float32)).unsqueeze(-1).to(self.device)
        else:
            Xv_t = None
            yv_t = None

        best_val = float("inf")
        best_state = None

        for epoch in range(1, self.epochs + 1):
            self.model.train()
            running_loss = 0.0
            for xb, yb in dl:
                xb = xb.to(self.device)
                yb = yb.to(self.device)

                optimizer.zero_grad()
                pred = self.model(xb)
                loss = loss_fn(pred, yb)
                loss.backward()
                optimizer.step()
                running_loss += loss.item() * xb.size(0)

            train_loss = running_loss / len(ds)

            if Xv_t is not None and yv_t is not None:
                self.model.eval()
                with torch.no_grad():
                    val_pred = self.model(Xv_t)
                    val_loss = loss_fn(val_pred, yv_t).item()
                if val_loss < best_val:
                    best_val = val_loss
                    best_state = self.model.state_dict()

                if epoch % 25 == 0:
                    print(
                        f"[MLP] Epoch {epoch:4d} | "
                        f"train_loss={train_loss:.4e} | val_loss={val_loss:.4e}"
                    )
            else:
                if epoch % 25 == 0:
                    print(f"[MLP] Epoch {epoch:4d} | train_loss={train_loss:.4e}")

        if best_state is not None:
            self.model.load_state_dict(best_state)

        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Predict T in physical units for new inputs X (numpy array).
        """
        self.model.eval()
        Xn = self._normalize_X(X)
        X_tensor = torch.from_numpy(Xn.astype(np.float32)).to(self.device)
        with torch.no_grad():
            y_pred_norm = self.model(X_tensor).cpu().numpy().reshape(-1)
        y_pred = self._denormalize_y(y_pred_norm)
        return y_pred.astype(np.float64)

    def n_parameters(self) -> int:
        return sum(p.numel() for p in self.model.parameters() if p.requires_grad)

    def describe(self) -> Dict:
        return {
            "type": "MLPBaseline",
            "n_parameters": int(self.n_parameters()),
            "hidden_dim": int(next(self.model.net.children()).out_features),
            "n_layers": len([m for m in self.model.net if isinstance(m, nn.Linear)]),
        }


# -------------------------------------------------------------------
# Law-Discovery Machine via PySR
# -------------------------------------------------------------------

class LawDiscoveryMachine:
    def fit(self, X: np.ndarray, y: np.ndarray, X_val=None, y_val=None):
        raise NotImplementedError

    def predict(self, X: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def best_sympy(self):
        raise NotImplementedError

    def count_symbolic_params(self) -> int:
        raise NotImplementedError

    def describe(self) -> Dict:
        raise NotImplementedError


class KeplerSymbolicLDM(LawDiscoveryMachine):
    """Law Discovery Machine backed by PySR symbolic regression."""

    def __init__(
        self,
        niterations: int = 300,
        populations: int = 4,
        population_size: int = 64,
        maxsize: int = 20,
        unary_operators=None,
        binary_operators=None,
        verbose: bool = True,
        n_cpus: int = 1,
        tempdir: Optional[str] = None,
    ):
        if not HAVE_PYSR:
            raise RuntimeError(
                "PySRRegressor could not be imported. "
                "This is almost always an environment issue, not a bug in this script.\n"
                "Typical causes:\n"
                "  - PySR does not yet support your Python version (e.g., 3.12+).\n"
                "  - pysr is not installed, or is an old/partial install.\n\n"
                "Recommended fix:\n"
                "  1. Create a Python 3.10 or 3.11 virtualenv.\n"
                "  2. pip install pysr numpy sympy pandas matplotlib torch\n"
                "  3. In Python: import pysr; pysr.install()\n\n"
                f"Underlying ImportError: {_PYSR_IMPORT_ERROR!r}"
            )

        if unary_operators is None:
            unary_operators = ["sqrt", "log"]
        if binary_operators is None:
            # '^' is Julia power; PySR will map this to SymPy Pow.
            binary_operators = ["+", "-", "*", "/", "^"]

        self.verbose = verbose

        # Construct the PySRRegressor model
        self.model = PySRRegressor(
            niterations=int(niterations),
            populations=int(populations),
            population_size=int(population_size),
            maxsize=int(maxsize),
            unary_operators=unary_operators,
            binary_operators=binary_operators,
            model_selection="best",
            loss="L2DistLoss()",
            procs=int(n_cpus),
            tempdir=tempdir,
            progress=verbose,
        )

    def fit(self, X: np.ndarray, y: np.ndarray, X_val=None, y_val=None):
        """
        Fit PySR on raw (un-normalized) features and targets.

        X: shape (n, 2)
        y: shape (n,)
        """
        # PySR expects 2D X and 1D y
        y = y.reshape(-1)
        self.model.fit(X, y)
        if self.verbose:
            print("[PySR] Finished search.")
            try:
                print(self.model)
            except Exception:
                pass
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.asarray(self.model.predict(X), dtype=np.float64).reshape(-1)

    def best_sympy(self):
        """Return the best equation as a SymPy expression."""
        try:
            expr = self.model.sympy()
        except Exception:
            expr = None
        return expr

    def count_symbolic_params(self) -> int:
        expr = self.best_sympy()
        if expr is None:
            return 0
        floats = [
            node
            for node in sp.preorder_traversal(expr)
            if isinstance(node, (sp.Float, sp.Rational, sp.Integer))
        ]
        return len(floats)

    def describe(self) -> Dict:
        eq_expr = self.best_sympy()
        n_params = self.count_symbolic_params()

        # Try to expose a simple string form even if sympy() failed
        if eq_expr is not None:
            eq_str = str(eq_expr)
        else:
            try:
                eq_str = str(self.model)
            except Exception:
                eq_str = None

        return {
            "type": "KeplerSymbolicLDM",
            "n_symbolic_params": int(n_params),
            "equation_sympy": eq_str,
        }


# -------------------------------------------------------------------
# Metrics and analysis
# -------------------------------------------------------------------

def mse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean((y_true - y_pred) ** 2))


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(y_true - y_pred)))


def generalization_efficiency(
    mse_id: float, mse_ood: float, n_params: int, eps: float = 1e-12
) -> float:
    """
    Heuristic Generalization Efficiency (higher is better).

    Penalizes models with many parameters and poor OOD performance.
    GE = 1 / (log10(n_params + 2) * (mse_ood + eps)/(mse_id + eps))
    """
    ratio = (mse_ood + eps) / (mse_id + eps)
    return float(1.0 / (math.log10(float(n_params) + 2.0) * ratio))


def estimate_exponents_from_equation(
    ldm: KeplerSymbolicLDM,
    a_range: Tuple[float, float] = (1.0, 20.0),
    mu_range: Tuple[float, float] = (0.5, 2.0),
    n_samples: int = 5000,
    seed: int = 0,
) -> Dict[str, Optional[float]]:
    """
    Roughly estimate exponents (alpha, beta) in T ~ a^alpha * mu^beta by
    fitting a linear model in log-space on the LDM predictions.
    """
    rng = np.random.default_rng(seed)
    a = rng.uniform(a_range[0], a_range[1], size=n_samples)
    mu = rng.uniform(mu_range[0], mu_range[1], size=n_samples)
    X = np.stack([a, mu], axis=1)
    T_hat = ldm.predict(X)

    # Filter out non-positive predictions to avoid log issues
    mask = T_hat > 0
    if mask.sum() < 10:
        return {"alpha": None, "beta": None}

    a = a[mask]
    mu = mu[mask]
    T_hat = T_hat[mask]

    log_a = np.log(a)
    log_mu = np.log(mu)
    log_T = np.log(T_hat)

    # Fit log_T = c + alpha*log_a + beta*log_mu
    A = np.stack([np.ones_like(log_a), log_a, log_mu], axis=1)
    theta, *_ = np.linalg.lstsq(A, log_T, rcond=None)
    c, alpha, beta = theta
    return {"alpha": float(alpha), "beta": float(beta)}


# -------------------------------------------------------------------
# Plot helpers
# -------------------------------------------------------------------

def plot_id_scatter(
    y_true: np.ndarray,
    y_pred_mlp: np.ndarray,
    y_pred_ldm: np.ndarray,
    out_path: str,
) -> None:
    plt.figure(figsize=(6, 6))
    plt.scatter(y_true, y_pred_mlp, alpha=0.4, label="MLP", s=8)
    plt.scatter(y_true, y_pred_ldm, alpha=0.4, label="LDM (PySR)", s=8)
    lims = [min(y_true.min(), y_pred_mlp.min(), y_pred_ldm.min()),
            max(y_true.max(), y_pred_mlp.max(), y_pred_ldm.max())]
    plt.plot(lims, lims, "k--", linewidth=1)
    plt.xlabel(r"$T_{\mathrm{true}}$")
    plt.ylabel(r"$T_{\mathrm{pred}}$")
    plt.title("In-Distribution: True vs Predicted")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def plot_ood_scatter(
    y_true: np.ndarray,
    y_pred_mlp: np.ndarray,
    y_pred_ldm: np.ndarray,
    out_path: str,
) -> None:
    plt.figure(figsize=(6, 6))
    plt.scatter(y_true, y_pred_mlp, alpha=0.4, label="MLP", s=8)
    plt.scatter(y_true, y_pred_ldm, alpha=0.4, label="LDM (PySR)", s=8)
    lims = [min(y_true.min(), y_pred_mlp.min(), y_pred_ldm.min()),
            max(y_true.max(), y_pred_mlp.max(), y_pred_ldm.max())]
    plt.plot(lims, lims, "k--", linewidth=1)
    plt.xlabel(r"$T_{\mathrm{true}}$")
    plt.ylabel(r"$T_{\mathrm{pred}}$")
    plt.title("OOD: True vs Predicted")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def plot_pareto_front(ldm: KeplerSymbolicLDM, out_path: str) -> None:
    """
    Plot loss vs complexity Pareto front from PySR's equations_ table, if available.
    """
    eqs = getattr(ldm.model, "equations_", None)
    if eqs is None:
        print("[Plot] PySR.equations_ not available; skipping Pareto plot.")
        return

    try:
        loss = np.asarray(eqs["loss"], dtype=float)
        complexity = np.asarray(eqs["complexity"], dtype=float)
    except Exception:
        print("[Plot] Could not extract loss/complexity; skipping Pareto plot.")
        return

    plt.figure(figsize=(6, 4))
    plt.scatter(complexity, loss, s=10, alpha=0.7)
    plt.yscale("log")
    plt.xlabel("Complexity (tree size)")
    plt.ylabel("Loss (MSE)")
    plt.title("PySR Pareto Front: Error vs Complexity")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


# -------------------------------------------------------------------
# Main experiment
# -------------------------------------------------------------------

def run_experiment(args: argparse.Namespace) -> None:
    os.makedirs(args.outdir, exist_ok=True)

    print("[Data] Generating datasets...")
    ds = make_datasets(
        n_train=args.n_train,
        n_val=args.n_val,
        n_test_id=args.n_test_id,
        n_test_ood=args.n_test_ood,
        sigma=args.sigma,
        seed=args.seed,
    )

    # MLP baseline
    print("[MLP] Training baseline...")
    mlp = MLPBaseline(
        in_dim=2,
        hidden_dim=args.mlp_hidden_dim,
        n_hidden=args.mlp_n_hidden,
        batch_size=args.mlp_batch_size,
        lr=args.mlp_lr,
        epochs=args.mlp_epochs,
        weight_decay=args.mlp_weight_decay,
        device=args.device,
    )
    mlp.fit(ds.X_train, ds.y_train_obs, ds.X_val, ds.y_val_obs)

    # LDM (PySR)
    print("[LDM] Training PySR-based Law-Discovery Model...")
    ldm = KeplerSymbolicLDM(
        niterations=args.pysr_niterations,
        populations=args.pysr_populations,
        population_size=args.pysr_population_size,
        maxsize=args.pysr_maxsize,
        verbose=not args.pysr_quiet,
        n_cpus=args.pysr_procs,
        tempdir=args.pysr_tempdir,
    )
    ldm.fit(ds.X_train, ds.y_train_obs)

    # Predictions
    print("[Eval] Running predictions...")
    y_id_pred_mlp = mlp.predict(ds.X_test_id)
    y_id_pred_ldm = ldm.predict(ds.X_test_id)

    y_ood_pred_mlp = mlp.predict(ds.X_test_ood)
    y_ood_pred_ldm = ldm.predict(ds.X_test_ood)

    # Metrics
    print("[Eval] Computing metrics...")
    metrics: Dict[str, Dict] = {}

    # MLP metrics
    mlp_descr = mlp.describe()
    mlp_mse_id = mse(ds.y_test_id_true, y_id_pred_mlp)
    mlp_mse_ood = mse(ds.y_test_ood_true, y_ood_pred_mlp)
    mlp_mae_id = mae(ds.y_test_id_true, y_id_pred_mlp)
    mlp_mae_ood = mae(ds.y_test_ood_true, y_ood_pred_mlp)
    mlp_ge = generalization_efficiency(
        mlp_mse_id, mlp_mse_ood, n_params=mlp_descr["n_parameters"]
    )

    metrics["mlp"] = {
        **mlp_descr,
        "mse_id": mlp_mse_id,
        "mse_ood": mlp_mse_ood,
        "mae_id": mlp_mae_id,
        "mae_ood": mlp_mae_ood,
        "generalization_efficiency": mlp_ge,
    }

    # LDM metrics
    ldm_descr = ldm.describe()
    ldm_mse_id = mse(ds.y_test_id_true, y_id_pred_ldm)
    ldm_mse_ood = mse(ds.y_test_ood_true, y_ood_pred_ldm)
    ldm_mae_id = mae(ds.y_test_id_true, y_id_pred_ldm)
    ldm_mae_ood = mae(ds.y_test_ood_true, y_ood_pred_ldm)
    ldm_ge = generalization_efficiency(
        ldm_mse_id, ldm_mse_ood, n_params=ldm_descr["n_symbolic_params"]
    )
    exponents = estimate_exponents_from_equation(ldm)

    metrics["ldm"] = {
        **ldm_descr,
        "mse_id": ldm_mse_id,
        "mse_ood": ldm_mse_ood,
        "mae_id": ldm_mae_id,
        "mae_ood": ldm_mae_ood,
        "generalization_efficiency": ldm_ge,
        "estimated_exponents": exponents,
    }

    # Experiment config
    metrics["config"] = {
        "n_train": args.n_train,
        "n_val": args.n_val,
        "n_test_id": args.n_test_id,
        "n_test_ood": args.n_test_ood,
        "sigma": args.sigma,
        "seed": args.seed,
        "mlp": {
            "hidden_dim": args.mlp_hidden_dim,
            "n_hidden": args.mlp_n_hidden,
            "batch_size": args.mlp_batch_size,
            "lr": args.mlp_lr,
            "epochs": args.mlp_epochs,
            "weight_decay": args.mlp_weight_decay,
        },
        "pysr": {
            "niterations": args.pysr_niterations,
            "populations": args.pysr_populations,
            "population_size": args.pysr_population_size,
            "maxsize": args.pysr_maxsize,
            "procs": args.pysr_procs,
        },
    }

    metrics_path = os.path.join(args.outdir, "metrics.json")
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    print(f"[Eval] Metrics written to {metrics_path}")

    # Plots
    print("[Eval] Generating plots...")
    plot_id_scatter(
        ds.y_test_id_true,
        y_id_pred_mlp,
        y_id_pred_ldm,
        out_path=os.path.join(args.outdir, "id_scatter.png"),
    )
    plot_ood_scatter(
        ds.y_test_ood_true,
        y_ood_pred_mlp,
        y_ood_pred_ldm,
        out_path=os.path.join(args.outdir, "ood_scatter.png"),
    )
    plot_pareto_front(ldm, out_path=os.path.join(args.outdir, "pysr_pareto.png"))

    print("[Done] Experiment finished.")


# -------------------------------------------------------------------
# CLI
# -------------------------------------------------------------------

def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Kepler Law-Discovery Machine experiment (MLP vs PySR LDM)."
    )

    # Paths / misc
    p.add_argument(
        "--outdir",
        type=str,
        default="kepler_ldm_out",
        help="Output directory for metrics and plots.",
    )
    p.add_argument(
        "--device",
        type=str,
        default=None,
        help="Torch device string, e.g. 'cpu' or 'cuda'. Defaults to auto.",
    )

    # Data
    p.add_argument("--n_train", type=int, default=4096)
    p.add_argument("--n_val", type=int, default=1024)
    p.add_argument("--n_test_id", type=int, default=2048)
    p.add_argument("--n_test_ood", type=int, default=2048)
    p.add_argument("--sigma", type=float, default=0.10, help="Relative noise level.")
    p.add_argument("--seed", type=int, default=0)

    # MLP hyperparameters
    p.add_argument("--mlp_hidden_dim", type=int, default=64)
    p.add_argument("--mlp_n_hidden", type=int, default=3)
    p.add_argument("--mlp_batch_size", type=int, default=256)
    p.add_argument("--mlp_lr", type=float, default=1e-3)
    p.add_argument("--mlp_epochs", type=int, default=300)
    p.add_argument("--mlp_weight_decay", type=float, default=0.0)

    # PySR hyperparameters
    p.add_argument("--pysr_niterations", type=int, default=300)
    p.add_argument("--pysr_populations", type=int, default=4)
    p.add_argument("--pysr_population_size", type=int, default=64)
    p.add_argument("--pysr_maxsize", type=int, default=20)
    p.add_argument("--pysr_procs", type=int, default=1)
    p.add_argument(
        "--pysr_tempdir",
        type=str,
        default=None,
        help="Optional temporary directory for PySR backend.",
    )
    p.add_argument(
        "--pysr_quiet",
        action="store_true",
        help="If set, reduce PySR console output.",
    )

    return p


if __name__ == "__main__":
    parser = build_argparser()
    args = parser.parse_args()
    run_experiment(args)

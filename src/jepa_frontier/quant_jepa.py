"""Quant-JEPA: Latent Regime Representations for Non-Stationary Return Windows.

DISCLAIMER:
    This module is a purely synthetic CPU research experiment studying latent
    representation learning on regime-switching time series. It is NOT
    financial advice, NOT a trading strategy, and does NOT claim live market
    alpha. Real financial markets exhibit structural breaks, transaction costs,
    latency, and adversarial adaptation that are absent from this benchmark.

Reuses :class:`~jepa_frontier.sigreg.SIGReg` and
:func:`~jepa_frontier.sigreg.effective_rank` directly from
:mod:`jepa_frontier.sigreg`.

Key evaluation principles:
  - Strict chronological train/test split with an embargo gap >= window + horizon
    to prevent window-overlap leakage.
  - Normalization statistics (return scale) fitted strictly on the train split.
  - Honest pure i.i.d. random-walk control verifying near-zero out-of-sample
    return R^2 and near-chance (~0.50) directional accuracy (no fake alpha).
  - Four synthetic non-stationary regimes: ``bull``, ``bear``, ``high_vol``,
    and ``mean_revert``, modulated by a slow time-varying non-stationary drift
    and volatility envelope.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from jepa_frontier.sigreg import SIGReg, effective_rank

REGIME_NAMES: tuple[str, ...] = ("bull", "bear", "high_vol", "mean_revert")


def _configure_cpu_threads() -> None:
    torch.set_num_threads(1)


@dataclass(frozen=True)
class ReturnSeriesDataset:
    """Windowed causal return dataset with strict chronological split metadata."""

    windows: torch.Tensor  # (M, W) standardized causal return windows ending at t
    raw_returns: np.ndarray  # (M,) return r_t at window end
    regimes: np.ndarray  # (M,) integer regime label in 0..3 (-1 for pure random walk)
    next_returns: np.ndarray  # (M,) 1-step forward return r_{t+1}
    next_abs_returns: np.ndarray  # (M,) 1-step forward volatility proxy |r_{t+1}|
    next_cond_vol: np.ndarray  # (M,) true latent conditional vol sigma_{t+1} (diagnostic)
    train_end: int  # exclusive index in window array for training
    test_start: int  # inclusive index in window array for test (after embargo gap)
    scale: float  # train-only return standard deviation used to scale windows
    is_random_walk: bool


def simulate_regime_switching_returns(
    total_steps: int = 4800,
    window_size: int = 24,
    stay_prob: float = 0.978,
    train_frac: float = 0.70,
    nonstationary_amp: float = 0.20,
    seed: int = 0,
) -> ReturnSeriesDataset:
    """Generate synthetic non-stationary Markov regime-switching return windows.

    Regimes (AR(1) return dynamics with slow sinusoidal non-stationarity):
      - ``0 (bull)``: positive drift, moderate vol, slight momentum (phi=+0.15)
      - ``1 (bear)``: negative drift, moderate vol, slight momentum (phi=+0.15)
      - ``2 (high_vol)``: zero drift, high vol with Student-t(df=5) tails
      - ``3 (mean_revert)``: zero drift, moderate vol, negative lag-1 (phi=-0.60)
    """
    rng = np.random.default_rng(seed)
    n_regimes = len(REGIME_NAMES)
    base_mu = np.array([0.004, -0.004, 0.0, 0.0], dtype=np.float64)
    base_sigma = np.array([0.008, 0.008, 0.026, 0.011], dtype=np.float64)
    phi = np.array([0.15, 0.15, 0.0, -0.60], dtype=np.float64)

    regimes = np.empty(total_steps, dtype=np.int64)
    returns = np.empty(total_steps, dtype=np.float64)
    cond_vol = np.empty(total_steps, dtype=np.float64)

    cur_reg = int(rng.integers(0, n_regimes))
    prev_r = 0.0
    switch_prob = (1.0 - stay_prob) / (n_regimes - 1)
    for t in range(total_steps):
        if t > 0 and rng.random() > stay_prob:
            # Transition uniformly to any other regime.
            u = rng.random() * (1.0 - stay_prob)
            step = int(u / switch_prob)
            choices = [k for k in range(n_regimes) if k != cur_reg]
            cur_reg = choices[min(step, n_regimes - 2)]

        # Slow non-stationary envelope drifting volatility and drift over time.
        phase = 2.0 * math.pi * t / max(total_steps, 1)
        vol_env = 1.0 + nonstationary_amp * math.sin(phase)
        drift_env = 1.0 + 0.5 * nonstationary_amp * math.cos(2.0 * phase)

        mu_t = base_mu[cur_reg] * drift_env
        sigma_t = base_sigma[cur_reg] * vol_env
        if cur_reg == 2:
            # Unit-variance scaled Student-t(df=5) innovation for fat tails.
            innov = rng.standard_t(df=5) / math.sqrt(5.0 / 3.0)
        else:
            innov = rng.standard_normal()

        r_t = mu_t + phi[cur_reg] * (prev_r - mu_t) + sigma_t * innov
        regimes[t] = cur_reg
        returns[t] = r_t
        cond_vol[t] = sigma_t
        prev_r = r_t

    return _build_window_dataset(
        returns=returns,
        regimes=regimes,
        cond_vol=cond_vol,
        window_size=window_size,
        train_frac=train_frac,
        is_random_walk=False,
    )


def simulate_random_walk_returns(
    total_steps: int = 3600,
    window_size: int = 24,
    sigma: float = 0.012,
    train_frac: float = 0.70,
    seed: int = 123,
) -> ReturnSeriesDataset:
    """Generate a pure i.i.d. Gaussian random-walk control series ``r_t ~ N(0, sigma^2)``."""
    rng = np.random.default_rng(seed)
    returns = rng.normal(0.0, sigma, size=total_steps).astype(np.float64)
    regimes = np.full(total_steps, -1, dtype=np.int64)
    cond_vol = np.full(total_steps, sigma, dtype=np.float64)
    return _build_window_dataset(
        returns=returns,
        regimes=regimes,
        cond_vol=cond_vol,
        window_size=window_size,
        train_frac=train_frac,
        is_random_walk=True,
    )


def _build_window_dataset(
    returns: np.ndarray,
    regimes: np.ndarray,
    cond_vol: np.ndarray,
    window_size: int,
    train_frac: float,
    is_random_walk: bool,
) -> ReturnSeriesDataset:
    if window_size < 4:
        raise ValueError(f"window_size must be >= 4, got {window_size}")
    if not 0.3 <= train_frac <= 0.85:
        raise ValueError(f"train_frac must be in [0.3, 0.85], got {train_frac}")

    # Window i uses returns[i : i + window_size] and targets return at i + window_size.
    n_windows = len(returns) - window_size
    if n_windows < 2 * (window_size + 10):
        raise ValueError(f"Series too short for window_size={window_size} and embargo gap")

    raw_windows = np.stack(
        [returns[i : i + window_size] for i in range(n_windows)], axis=0
    ).astype(np.float32)
    end_idx = np.arange(window_size - 1, window_size - 1 + n_windows)
    next_idx = end_idx + 1

    embargo = window_size + 2
    train_end = int(n_windows * train_frac)
    test_start = train_end + embargo
    if test_start >= n_windows - 50:
        raise ValueError("Not enough test samples after chronological split and embargo")

    # Fit return scaling strictly on training slice to avoid lookahead leakage.
    train_raw_end = end_idx[train_end - 1] + 1
    scale = float(max(np.std(returns[:train_raw_end]), 1e-6))
    scaled_windows = torch.from_numpy((raw_windows / scale).astype(np.float32))

    return ReturnSeriesDataset(
        windows=scaled_windows,
        raw_returns=returns[end_idx].astype(np.float64),
        regimes=regimes[end_idx].astype(np.int64),
        next_returns=returns[next_idx].astype(np.float64),
        next_abs_returns=np.abs(returns[next_idx]).astype(np.float64),
        next_cond_vol=cond_vol[next_idx].astype(np.float64),
        train_end=train_end,
        test_start=test_start,
        scale=scale,
        is_random_walk=is_random_walk,
    )


@dataclass(frozen=True)
class QuantJEPAConfig:
    """Configuration for :class:`QuantJEPA`."""

    window_size: int
    embed_dim: int = 16
    hidden_dim: int = 64
    horizon: int = 24
    sigreg_weight: float = 0.12
    num_slices: int = 64


class QuantJEPA(nn.Module):
    """Self-supervised temporal JEPA over causal financial return windows.

    Encodes causal window ``x_t`` into latent ``z_t`` and predicts the latent
    representation of a slightly shifted future window ``x_{t+h}``:

        L = MSE(predictor(z_t), z_{t+h}) + sigreg_weight * 0.5 * (SIGReg(z_t) + SIGReg(z_{t+h}))

    Because regime persistence is slower than single-step return noise,
    predictive invariance with SIGReg encourages ``z_t`` to capture persistent
    latent regime structure (drift, volatility, autocorrelation) without using
    any regime labels.
    """

    def __init__(self, config: QuantJEPAConfig) -> None:
        super().__init__()
        if config.horizon < 1:
            raise ValueError(f"horizon must be >= 1, got {config.horizon}")
        self.config = config
        self.encoder = nn.Sequential(
            nn.Linear(config.window_size, config.hidden_dim),
            nn.LayerNorm(config.hidden_dim),
            nn.GELU(),
            nn.Linear(config.hidden_dim, config.hidden_dim),
            nn.LayerNorm(config.hidden_dim),
            nn.GELU(),
            nn.Linear(config.hidden_dim, config.embed_dim),
        )
        self.predictor = nn.Sequential(
            nn.Linear(config.embed_dim, config.hidden_dim),
            nn.GELU(),
            nn.Linear(config.hidden_dim, config.embed_dim),
        )
        self.sigreg = SIGReg(num_slices=config.num_slices)

    def encode(self, windows: torch.Tensor) -> torch.Tensor:
        """Encode standardized causal return windows ``(..., W)`` to ``(..., D)``."""
        return self.encoder(windows)

    def compute_loss(
        self,
        x_ctx: torch.Tensor,
        x_tgt: torch.Tensor,
        generator: torch.Generator | None = None,
    ) -> dict[str, torch.Tensor]:
        """Compute temporal JEPA + SIGReg loss for context/target window pairs."""
        z_ctx = self.encode(x_ctx)
        z_tgt = self.encode(x_tgt)
        z_hat = self.predictor(z_ctx)
        pred_loss = F.mse_loss(z_hat, z_tgt)

        if self.config.sigreg_weight > 0.0:
            sig_ctx = self.sigreg(z_ctx, generator=generator)
            sig_tgt = self.sigreg(z_tgt, generator=generator)
            sigreg_loss = 0.5 * (sig_ctx + sig_tgt)
        else:
            sigreg_loss = z_ctx.new_zeros(())

        total = pred_loss + self.config.sigreg_weight * sigreg_loss
        return {
            "loss": total,
            "pred_loss": pred_loss,
            "sigreg_loss": sigreg_loss,
        }


def train_quant_jepa(
    model: QuantJEPA,
    train_windows: torch.Tensor,
    steps: int = 260,
    batch_size: int = 128,
    lr: float = 3e-3,
    weight_decay: float = 1e-4,
    grad_clip: float = 2.0,
    seed: int = 0,
) -> dict[str, list[float]]:
    """Train :class:`QuantJEPA` strictly on the chronological training windows."""
    _configure_cpu_threads()
    h = model.config.horizon
    max_idx = train_windows.shape[0] - h
    if max_idx < batch_size:
        batch_eff = max(2, max_idx)
    else:
        batch_eff = batch_size

    gen = torch.Generator().manual_seed(seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    history: dict[str, list[float]] = {"loss": [], "pred_loss": [], "sigreg_loss": []}

    model.train()
    for _ in range(steps):
        idx = torch.randint(0, max_idx, (batch_eff,), generator=gen)
        x_ctx = train_windows[idx]
        x_tgt = train_windows[idx + h]

        optimizer.zero_grad(set_to_none=True)
        out = model.compute_loss(x_ctx, x_tgt, generator=gen)
        out["loss"].backward()
        if grad_clip > 0.0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
        optimizer.step()

        for key in history:
            history[key].append(float(out[key].item()))

    return history


def _fit_predict_ridge(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    alpha: float = 1.0,
) -> np.ndarray:
    x_mean = x_train.mean(axis=0)
    x_std = np.maximum(x_train.std(axis=0), 1e-6)
    xn_tr = (x_train - x_mean) / x_std
    xn_te = (x_test - x_mean) / x_std
    y_mean = float(np.mean(y_train))
    yc = y_train - y_mean
    w = np.linalg.solve(xn_tr.T @ xn_tr + alpha * np.eye(xn_tr.shape[1]), xn_tr.T @ yc)
    return xn_te @ w + y_mean


def _oos_r2(y_true: np.ndarray, y_pred: np.ndarray, y_train_mean: float) -> float:
    """Out-of-sample R^2 relative to the constant train-mean predictor."""
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - y_train_mean) ** 2))
    if ss_tot < 1e-18:
        return 0.0
    return 1.0 - ss_res / ss_tot


def _binary_auroc(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Exact binary AUROC via Mann-Whitney U rank sum (handles ties)."""
    pos = y_true == 1
    n_pos = int(np.sum(pos))
    n_neg = len(y_true) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    sorted_scores = scores[order]
    i = 0
    n = len(sorted_scores)
    while i < n:
        j = i
        while j + 1 < n and sorted_scores[j + 1] == sorted_scores[i]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        ranks[order[i : j + 1]] = avg_rank
        i = j + 1
    u = float(np.sum(ranks[pos])) - n_pos * (n_pos + 1) / 2.0
    return u / (n_pos * n_neg)


def macro_ovr_auroc(y_true: np.ndarray, probs: np.ndarray, num_classes: int) -> float:
    """Compute macro one-vs-rest AUROC across classes present in ``y_true``."""
    scores: list[float] = []
    for c in range(num_classes):
        auc = _binary_auroc((y_true == c).astype(np.int64), probs[:, c])
        if math.isfinite(auc):
            scores.append(auc)
    return float(np.mean(scores)) if scores else float("nan")


def _fit_predict_logreg(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    num_classes: int,
    l2: float = 1e-2,
    steps: int = 250,
    lr: float = 0.15,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit L2-regularized multinomial logistic regression probe and return ``(preds, probs)``."""
    x_mean = x_train.mean(axis=0)
    x_std = np.maximum(x_train.std(axis=0), 1e-6)
    x_tr = torch.from_numpy(((x_train - x_mean) / x_std).astype(np.float32))
    x_te = torch.from_numpy(((x_test - x_mean) / x_std).astype(np.float32))
    y_tr = torch.from_numpy(y_train.astype(np.int64))

    clf = nn.Linear(x_tr.shape[1], num_classes)
    nn.init.zeros_(clf.weight)
    nn.init.zeros_(clf.bias)
    opt = torch.optim.Adam(clf.parameters(), lr=lr)
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        logits = clf(x_tr)
        loss = F.cross_entropy(logits, y_tr) + 0.5 * l2 * clf.weight.pow(2).sum()
        loss.backward()
        opt.step()

    with torch.no_grad():
        probs = F.softmax(clf(x_te), dim=-1).numpy().astype(np.float64)
    preds = np.argmax(probs, axis=1)
    return preds, probs


def _directional_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.sign(y_pred) == np.sign(y_true)))


@dataclass(frozen=True)
class QuantEvalMetrics:
    """Evaluation summary for a model or baseline on a :class:`ReturnSeriesDataset`."""

    dataset_name: str
    method: str
    regime_acc: float  # nan on pure random walk
    regime_auroc: float  # nan on pure random walk
    vol_proxy_r2: float  # 1-step |r_{t+1}| OOS R^2
    cond_vol_r2: float  # true latent sigma_{t+1} diagnostic OOS R^2 (nan on RW)
    return_r2: float  # 1-step r_{t+1} OOS R^2
    return_dir_acc: float  # 1-step directional accuracy
    effective_rank: float  # nan for persistence baseline


def _evaluate_features(
    dataset_name: str,
    method: str,
    x_train: np.ndarray,
    x_test: np.ndarray,
    ds: ReturnSeriesDataset,
    eff_rank: float,
) -> QuantEvalMetrics:
    tr = slice(0, ds.train_end)
    te = slice(ds.test_start, None)

    y_ret_tr, y_ret_te = ds.next_returns[tr], ds.next_returns[te]
    y_vol_tr, y_vol_te = ds.next_abs_returns[tr], ds.next_abs_returns[te]

    ret_hat = _fit_predict_ridge(x_train, y_ret_tr, x_test, alpha=5.0)
    vol_hat = _fit_predict_ridge(x_train, y_vol_tr, x_test, alpha=5.0)

    ret_r2 = _oos_r2(y_ret_te, ret_hat, float(y_ret_tr.mean()))
    vol_r2 = _oos_r2(y_vol_te, vol_hat, float(y_vol_tr.mean()))
    dir_acc = _directional_accuracy(y_ret_te, ret_hat)

    if ds.is_random_walk:
        reg_acc = float("nan")
        reg_auroc = float("nan")
        cvol_r2 = float("nan")
    else:
        y_reg_tr, y_reg_te = ds.regimes[tr], ds.regimes[te]
        preds, probs = _fit_predict_logreg(
            x_train, y_reg_tr, x_test, num_classes=len(REGIME_NAMES)
        )
        reg_acc = float(np.mean(preds == y_reg_te))
        reg_auroc = macro_ovr_auroc(y_reg_te, probs, num_classes=len(REGIME_NAMES))
        y_cv_tr, y_cv_te = ds.next_cond_vol[tr], ds.next_cond_vol[te]
        cv_hat = _fit_predict_ridge(x_train, y_cv_tr, x_test, alpha=5.0)
        cvol_r2 = _oos_r2(y_cv_te, cv_hat, float(y_cv_tr.mean()))

    return QuantEvalMetrics(
        dataset_name=dataset_name,
        method=method,
        regime_acc=reg_acc,
        regime_auroc=reg_auroc,
        vol_proxy_r2=vol_r2,
        cond_vol_r2=cvol_r2,
        return_r2=ret_r2,
        return_dir_acc=dir_acc,
        effective_rank=eff_rank,
    )


def _evaluate_persistence(dataset_name: str, ds: ReturnSeriesDataset) -> QuantEvalMetrics:
    """Causal persistence baseline: ``r_hat_{t+1} = r_t``, ``vol_hat_{t+1} = std(window)``."""
    tr = slice(0, ds.train_end)
    te = slice(ds.test_start, None)

    y_ret_tr, y_ret_te = ds.next_returns[tr], ds.next_returns[te]
    y_vol_tr, y_vol_te = ds.next_abs_returns[tr], ds.next_abs_returns[te]

    ret_hat = ds.raw_returns[te]
    # Scale window std back to return units and multiply by sqrt(2/pi) for E[|N(0, sigma)|].
    win_std_te = ds.windows[te].numpy().std(axis=1) * ds.scale
    vol_hat = win_std_te * math.sqrt(2.0 / math.pi)

    ret_r2 = _oos_r2(y_ret_te, ret_hat, float(y_ret_tr.mean()))
    vol_r2 = _oos_r2(y_vol_te, vol_hat, float(y_vol_tr.mean()))
    dir_acc = _directional_accuracy(y_ret_te, ret_hat)

    if ds.is_random_walk:
        cvol_r2 = float("nan")
    else:
        y_cv_tr, y_cv_te = ds.next_cond_vol[tr], ds.next_cond_vol[te]
        cvol_r2 = _oos_r2(y_cv_te, win_std_te, float(y_cv_tr.mean()))

    return QuantEvalMetrics(
        dataset_name=dataset_name,
        method="persistence",
        regime_acc=float("nan"),
        regime_auroc=float("nan"),
        vol_proxy_r2=vol_r2,
        cond_vol_r2=cvol_r2,
        return_r2=ret_r2,
        return_dir_acc=dir_acc,
        effective_rank=float("nan"),
    )


def evaluate_suite(
    dataset_name: str,
    ds: ReturnSeriesDataset,
    train_steps: int = 260,
    seed: int = 0,
) -> list[QuantEvalMetrics]:
    """Train Quant-JEPA variants and evaluate against raw-linear and persistence baselines."""
    _configure_cpu_threads()
    tr_win = ds.windows[: ds.train_end]
    te_win = ds.windows[ds.test_start :]
    raw_tr = tr_win.numpy()
    raw_te = te_win.numpy()
    raw_rank = effective_rank(te_win)

    results: list[QuantEvalMetrics] = [
        _evaluate_persistence(dataset_name, ds),
        _evaluate_features(dataset_name, "raw_linear", raw_tr, raw_te, ds, eff_rank=raw_rank),
    ]

    for method, sigreg_w in [("unconstrained_jepa", 0.0), ("quant_jepa", 0.12)]:
        torch.manual_seed(seed + 11)
        win_len = ds.windows.shape[1]
        cfg = QuantJEPAConfig(
            window_size=win_len,
            embed_dim=16,
            hidden_dim=64,
            horizon=win_len,
            sigreg_weight=sigreg_w,
            num_slices=64,
        )
        model = QuantJEPA(cfg)
        train_quant_jepa(model, tr_win, steps=train_steps, batch_size=128, lr=3e-3, seed=seed + 17)
        model.eval()
        with torch.no_grad():
            z_tr = model.encode(tr_win).numpy()
            z_te_t = model.encode(te_win)
            z_te = z_te_t.numpy()
        eff_r = effective_rank(z_te_t)
        results.append(
            _evaluate_features(dataset_name, method, z_tr, z_te, ds, eff_rank=eff_r)
        )
    return results


def _fmt(val: float, digits: int = 3) -> str:
    if not math.isfinite(val):
        return "n/a"
    return f"{val:.{digits}f}"


def run_benchmark() -> str:
    """Run CPU synthetic Quant-JEPA benchmark and return a markdown report (``### `` headings)."""
    _configure_cpu_threads()
    rs_ds = simulate_regime_switching_returns(total_steps=4800, window_size=24, seed=0)
    rw_ds = simulate_random_walk_returns(total_steps=4800, window_size=24, seed=123)

    lines: list[str] = [
        "### Quant-JEPA Synthetic CPU Benchmark",
        "",
        "DISCLAIMER: Purely synthetic CPU research experiment (`OMP_NUM_THREADS=1`, "
        "`torch.set_num_threads(1)`). Not financial advice, not a trading system, and "
        "no live market alpha claim. Chronological 70/30 split with embargo gap "
        "`window_size + 2` prevents window-overlap leakage; temporal JEPA uses a "
        "disjoint future target window (`horizon = window_size`).",
        "",
    ]

    for ds_name, ds, seed in [
        ("regime_switching (bull/bear/high_vol/mean_revert)", rs_ds, 0),
        ("pure_random_walk_control (i.i.d. Gaussian)", rw_ds, 1),
    ]:
        metrics = evaluate_suite(ds_name, ds, train_steps=320, seed=seed)
        lines.append(f"### Dataset: {ds_name}")
        lines.append("")
        lines.append(
            "| Method | Regime Acc | Regime AUROC | 1-Step |r| R2 | Cond Vol R2 | "
            "1-Step Return R2 | Dir Acc | Eff Rank |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
        for m in metrics:
            lines.append(
                f"| {m.method} | {_fmt(m.regime_acc)} | {_fmt(m.regime_auroc)} "
                f"| {_fmt(m.vol_proxy_r2)} | {_fmt(m.cond_vol_r2)} "
                f"| {_fmt(m.return_r2)} | {_fmt(m.return_dir_acc)} | {_fmt(m.effective_rank, 2)} |"
            )
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


if __name__ == "__main__":
    print(run_benchmark(), end="")

"""Unit and integration tests for Var-JEPA (arXiv:2603.20111)."""

from __future__ import annotations

from collections.abc import Iterator
import math
import pytest
import torch

from jepa_frontier.sigreg import effective_rank
from jepa_frontier.var_jepa import (
    GaussianHead,
    VarJEPA,
    gaussian_kl,
    sample_gaussian,
    train_var_jepa,
)


@pytest.fixture(scope="module", autouse=True)
def _single_thread_cpu() -> Iterator[None]:
    """Avoid OpenMP barrier overhead on small CPU tensors while restoring prior setting."""
    prev = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(prev)


def test_gaussian_head_bounds_and_reparameterization() -> None:
    """GaussianHead bounds logvar strictly and sample_gaussian preserves pathwise gradients."""
    torch.manual_seed(0)
    head = GaussianHead(in_dim=16, latent_dim=8, min_logvar=-6.0, max_logvar=3.0)

    # Normal and extreme magnitude inputs
    h_normal = torch.randn(10, 16)
    mu, logvar = head(h_normal)
    assert mu.shape == (10, 8)
    assert logvar.shape == (10, 8)
    assert torch.all(logvar >= -6.0) and torch.all(logvar <= 3.0)

    h_extreme = torch.randn(4, 5, 16) * 1e5
    mu_ext, logvar_ext = head(h_extreme)
    assert mu_ext.shape == (4, 5, 8)
    assert logvar_ext.shape == (4, 5, 8)
    assert torch.isfinite(mu_ext).all() and torch.isfinite(logvar_ext).all()
    assert torch.all(logvar_ext >= -6.0) and torch.all(logvar_ext <= 3.0)

    # Reparameterization gradients and deterministic generator
    mu_req = torch.tensor([[1.0, -2.0]], requires_grad=True)
    logvar_req = torch.tensor([[0.0, math.log(4.0)]], requires_grad=True)
    s1 = sample_gaussian(mu_req, logvar_req, generator=torch.Generator().manual_seed(123))
    s2 = sample_gaussian(mu_req, logvar_req, generator=torch.Generator().manual_seed(123))
    assert torch.equal(s1, s2)

    s1.sum().backward()
    assert mu_req.grad is not None and torch.allclose(mu_req.grad, torch.ones_like(mu_req))
    assert logvar_req.grad is not None and torch.isfinite(logvar_req.grad).all()
    assert logvar_req.grad.abs().sum().item() > 0.0

    # Empirical moments over many draws
    mu_big = torch.tensor([2.5, -1.5]).expand(4096, 2)
    logvar_big = torch.tensor([math.log(0.25), math.log(2.25)]).expand(4096, 2)
    draws = sample_gaussian(mu_big, logvar_big, generator=torch.Generator().manual_seed(7))
    assert torch.allclose(draws.mean(dim=0), torch.tensor([2.5, -1.5]), atol=0.1)
    assert torch.allclose(draws.var(dim=0), torch.tensor([0.25, 2.25]), atol=0.15)


def test_gaussian_kl_exactness() -> None:
    """gaussian_kl is 0 when distributions match, >0 otherwise, and matches analytical formula."""
    # Exact zero for standard normal vs N(0, I)
    zeros = torch.zeros(5, 6)
    kl_zero_std = gaussian_kl(zeros, zeros)
    assert kl_zero_std.shape == (5,)
    assert torch.equal(kl_zero_std, torch.zeros(5))

    # Exact zero for matching arbitrary Gaussians
    gen = torch.Generator().manual_seed(11)
    mu = torch.randn(7, 4, generator=gen) * 2.0
    logvar = torch.randn(7, 4, generator=gen) * 1.5
    kl_zero_match = gaussian_kl(mu, logvar, mu, logvar)
    assert kl_zero_match.shape == (7,)
    assert torch.allclose(kl_zero_match, torch.zeros(7), atol=1e-7)
    assert torch.equal(kl_zero_match, torch.zeros(7))

    # Strictly positive whenever means or variances differ
    mu_shift = mu + 0.3
    logvar_shift = logvar + 0.4
    assert torch.all(gaussian_kl(mu_shift, logvar, mu, logvar) > 0.0)
    assert torch.all(gaussian_kl(mu, logvar_shift, mu, logvar) > 0.0)
    assert torch.all(gaussian_kl(mu_shift, logvar_shift) > 0.0)

    # Exact match with analytical scalar formula:
    # KL(N(mu_q, s_q^2) || N(mu_p, s_p^2)) = 0.5 * (log(s_p^2 / s_q^2) + (s_q^2 + (mu_q - mu_p)^2)/s_p^2 - 1)
    mu_q_vals = [0.7, -1.3, 2.1]
    sig_q_vals = [0.4, 1.5, 0.8]
    mu_p_vals = [-0.2, 0.5, 2.1]
    sig_p_vals = [1.2, 0.7, 2.0]

    expected = 0.0
    for mq, sq, mp, sp in zip(mu_q_vals, sig_q_vals, mu_p_vals, sig_p_vals):
        expected += 0.5 * (
            math.log((sp * sp) / (sq * sq))
            + (sq * sq + (mq - mp) ** 2) / (sp * sp)
            - 1.0
        )

    mu_q_t = torch.tensor(mu_q_vals, dtype=torch.float64)
    logvar_q_t = torch.tensor([math.log(s * s) for s in sig_q_vals], dtype=torch.float64)
    mu_p_t = torch.tensor(mu_p_vals, dtype=torch.float64)
    logvar_p_t = torch.tensor([math.log(s * s) for s in sig_p_vals], dtype=torch.float64)

    kl_actual = gaussian_kl(mu_q_t, logvar_q_t, mu_p_t, logvar_p_t)
    assert kl_actual.ndim == 0
    assert math.isclose(kl_actual.item(), expected, rel_tol=1e-12, abs_tol=1e-12)

    # Matches PyTorch's reference Normal KL distribution implementation
    q_dist = torch.distributions.Normal(mu_q_t, torch.exp(0.5 * logvar_q_t))
    p_dist = torch.distributions.Normal(mu_p_t, torch.exp(0.5 * logvar_p_t))
    ref_kl = torch.distributions.kl_divergence(q_dist, p_dist).sum(dim=-1)
    assert torch.allclose(kl_actual, ref_kl, rtol=1e-12, atol=1e-12)

    # Standard normal shorthand matches explicit zeros
    kl_short = gaussian_kl(mu_q_t, logvar_q_t)
    kl_explicit = gaussian_kl(
        mu_q_t, logvar_q_t, torch.zeros_like(mu_q_t), torch.zeros_like(logvar_q_t)
    )
    assert torch.allclose(kl_short, kl_explicit, rtol=1e-12, atol=1e-12)


def test_non_leakage_from_target_y() -> None:
    """q(z | s_x) and p(s_y | s_x, z) must be bitwise identical regardless of target y."""
    torch.manual_seed(42)
    model = VarJEPA(context_dim=12, target_dim=10, latent_dim=8, aux_dim=6, hidden_dim=32)
    model.eval()

    x = torch.randn(16, 12)
    y_a = torch.randn(16, 10)
    y_b = -25.0 * y_a + 100.0 * torch.randn(16, 10)

    out_a = model.compute_elbo(x, y_a, generator=torch.Generator().manual_seed(999))
    out_b = model.compute_elbo(x, y_b, generator=torch.Generator().manual_seed(999))

    # Context posterior, auxiliary posterior q(z|s_x), and conditional prior p(s_y|s_x,z)
    # must be bitwise identical across completely different targets y_a vs y_b
    for key in (
        "mu_sx",
        "logvar_sx",
        "s_x",
        "mu_z",
        "logvar_z",
        "z",
        "mu_sy_prior",
        "logvar_sy_prior",
        "x_hat",
    ):
        assert torch.equal(out_a[key], out_b[key]), f"Target y leaked into '{key}'"

    # Target posterior q(s_y | s_x, z, y) MUST respond to y
    assert not torch.allclose(out_a["mu_sy_post"], out_b["mu_sy_post"])

    # Autograd graph check: zero structural dependence of q(z|s_x) and p(s_y|s_x,z) on y
    y_grad = torch.randn(16, 10, requires_grad=True)
    out_g = model.compute_elbo(x, y_grad, generator=torch.Generator().manual_seed(77))
    prior_scalar = (
        out_g["mu_z"].sum()
        + out_g["logvar_z"].sum()
        + out_g["mu_sy_prior"].sum()
        + out_g["logvar_sy_prior"].sum()
    )
    (grad_y,) = torch.autograd.grad(prior_scalar, y_grad, allow_unused=True)
    assert grad_y is None


def test_elbo_exact_decomposition_and_end_to_end_gradients() -> None:
    """Unified ELBO matches exact sum of terms and flows gradients to all 5 components."""
    torch.manual_seed(3)
    model = VarJEPA(context_dim=10, target_dim=10, latent_dim=6, aux_dim=4, hidden_dim=32)

    x = torch.randn(24, 10)
    y = torch.randn(24, 10)
    beta_x, beta_z, beta_y = 0.7, 0.4, 1.3

    out = model.compute_elbo(
        x,
        y,
        beta_x=beta_x,
        beta_z=beta_z,
        beta_y=beta_y,
        generator=torch.Generator().manual_seed(17),
    )

    expected_neg_elbo = (
        out["recon_x"]
        + out["recon_y"]
        + beta_x * out["kl_x"]
        + beta_z * out["kl_z"]
        + beta_y * out["kl_y"]
    )
    assert torch.allclose(out["neg_elbo"], expected_neg_elbo, rtol=1e-6, atol=1e-6)
    assert torch.allclose(out["elbo"], -out["neg_elbo"], rtol=1e-6, atol=1e-6)
    assert out["kl_x"].item() >= 0.0
    assert out["kl_z"].item() >= 0.0
    assert out["kl_y"].item() >= 0.0

    # End-to-end gradients through all 5 components (no EMA, no stop-grad)
    out["neg_elbo"].backward()
    for name, param in model.named_parameters():
        assert param.grad is not None, f"Missing gradient for {name}"
        assert torch.isfinite(param.grad).all(), f"Non-finite gradient for {name}"
        assert param.grad.abs().sum().item() > 0.0, f"Zero gradient for {name}"


def _make_heteroscedastic_coupled_dataset(
    num_samples: int = 1024,
    state_dim: int = 6,
    obs_dim: int = 12,
    low_noise_std: float = 0.05,
    high_noise_std: float = 1.4,
    seed: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generate a coupled context/target dataset (x, y, is_high_noise) with heteroscedastic target noise.

    Underlying latent state ``u ~ N(0, 1.5^2 I_state_dim)`` is mapped into both context
    ``x`` and target ``y``. A binary regime indicator ``is_high_noise`` is observable
    from context ``x`` and controls the target noise scale:
      - low-noise regime:  ``y = f(u) + 0.05 * eps_y``
      - high-noise regime: ``y = f(u) + 1.40 * eps_y``
    """
    gen = torch.Generator().manual_seed(seed)

    # Shared deterministic projection matrices (derived from fixed generator seed)
    proj_gen = torch.Generator().manual_seed(2026)
    w_x = torch.randn(state_dim, obs_dim, generator=proj_gen) / math.sqrt(state_dim)
    regime_dir_x = torch.randn(1, obs_dim, generator=proj_gen)
    regime_dir_x = regime_dir_x / regime_dir_x.norm() * 3.0

    a_dyn = torch.randn(state_dim, state_dim, generator=proj_gen) / math.sqrt(state_dim)
    w_y = torch.randn(state_dim, obs_dim, generator=proj_gen) / math.sqrt(state_dim)

    u = torch.randn(num_samples, state_dim, generator=gen) * 1.5
    is_high_noise = torch.arange(num_samples) % 2 == 1
    regime_sign = torch.where(is_high_noise, 1.0, -1.0).unsqueeze(-1)

    x = u @ w_x + regime_sign * regime_dir_x + 0.05 * torch.randn(num_samples, obs_dim, generator=gen)
    y_clean = (u @ a_dyn) @ w_y
    noise_scale = torch.where(is_high_noise, high_noise_std, low_noise_std).unsqueeze(-1)
    y = y_clean + noise_scale * torch.randn(num_samples, obs_dim, generator=gen)
    return x, y, is_high_noise


def test_var_jepa_heteroscedastic_training_and_calibrated_uncertainty() -> None:
    """VarJEPA lowers ELBO, avoids collapse without ad-hoc regularizers, and calibrates latent uncertainty."""
    torch.manual_seed(7)
    x_train, y_train, _ = _make_heteroscedastic_coupled_dataset(
        num_samples=1024, state_dim=6, obs_dim=12, seed=10
    )
    x_test, y_test, is_high_test = _make_heteroscedastic_coupled_dataset(
        num_samples=256, state_dim=6, obs_dim=12, seed=20
    )

    model = VarJEPA(
        context_dim=12,
        target_dim=12,
        latent_dim=12,
        aux_dim=4,
        hidden_dim=64,
        obs_std=0.45,
    )

    model.eval()
    with torch.no_grad():
        init_eval = model.compute_elbo(
            x_test, y_test, generator=torch.Generator().manual_seed(1)
        )
        init_neg_elbo = init_eval["neg_elbo"].item()

    # Pure unified ELBO training: beta_x = beta_z = beta_y = 1.0, zero ad-hoc regularizers
    history = train_var_jepa(
        model,
        x_train,
        y_train,
        steps=180,
        lr=4e-3,
        batch_size=96,
        beta_x=1.0,
        beta_z=1.0,
        beta_y=1.0,
        seed=42,
    )

    assert len(history["neg_elbo"]) == 180
    assert all(math.isfinite(v) for v in history["neg_elbo"])

    # 1. Negative ELBO drops sharply during training and on held-out test set
    start_loss = sum(history["neg_elbo"][:10]) / 10.0
    end_loss = sum(history["neg_elbo"][-10:]) / 10.0
    assert end_loss < 0.65 * start_loss

    model.eval()
    with torch.no_grad():
        final_eval = model.compute_elbo(
            x_test, y_test, generator=torch.Generator().manual_seed(1)
        )
        final_neg_elbo = final_eval["neg_elbo"].item()
        assert final_neg_elbo < 0.50 * init_neg_elbo

        # 2. Non-collapsed representations with zero ad-hoc regularizers
        rank_sx = effective_rank(final_eval["mu_sx"])
        rank_sy = effective_rank(final_eval["mu_sy_post"])
        assert rank_sx >= 4.5, f"Context latents collapsed: effective_rank={rank_sx:.2f}"
        assert rank_sy >= 4.5, f"Target latents collapsed: effective_rank={rank_sy:.2f}"

        # 3. Calibrated heteroscedastic uncertainty from p_theta(s_y | s_x, z) using ONLY x
        pred = model.predict_target_distribution(
            x_test, num_samples=16, generator=torch.Generator().manual_seed(55)
        )
        assert pred["sy_mean"].shape == (256, 12)
        assert pred["y_mean"].shape == (256, 12)
        assert pred["logvar_sy_prior"].shape == (256, 12)
        assert torch.allclose(
            pred["sy_total_var"],
            pred["sy_aleatoric_var"] + pred["sy_epistemic_var"],
            rtol=1e-5,
            atol=1e-6,
        )

        # Average predicted latent log-variance per sample
        sample_logvar = pred["logvar_sy_prior"].mean(dim=-1)  # (256,)
        low_logvar = sample_logvar[~is_high_test]
        high_logvar = sample_logvar[is_high_test]

        assert high_logvar.mean().item() > low_logvar.mean().item() + 0.5, (
            f"Expected high-noise logvar ({high_logvar.mean().item():.3f}) >> "
            f"low-noise logvar ({low_logvar.mean().item():.3f})"
        )

        # Decoded predictive variance is also higher in the high-noise regime
        sample_y_var = pred["y_var"].mean(dim=-1)
        assert sample_y_var[is_high_test].mean().item() > 1.8 * sample_y_var[~is_high_test].mean().item()

        # Simple midpoint threshold on logvar_sy_prior separates the two regimes cleanly
        midpoint = 0.5 * (high_logvar.mean() + low_logvar.mean())
        acc = ((sample_logvar > midpoint) == is_high_test).float().mean().item()
        assert acc >= 0.90, f"Expected >= 90% uncertainty regime separation, got {acc:.2%}"


def test_predict_target_distribution_determinism_and_single_sample() -> None:
    """predict_target_distribution supports deterministic generators and num_samples=1."""
    torch.manual_seed(9)
    model = VarJEPA(context_dim=8, target_dim=6, latent_dim=5, aux_dim=3, hidden_dim=24)
    model.eval()
    x = torch.randn(4, 8)

    with torch.no_grad():
        p1 = model.predict_target_distribution(
            x, num_samples=8, generator=torch.Generator().manual_seed(1234)
        )
        p2 = model.predict_target_distribution(
            x, num_samples=8, generator=torch.Generator().manual_seed(1234)
        )
        for key in ("sy_mean", "sy_aleatoric_var", "sy_epistemic_var", "y_mean", "y_total_var"):
            assert torch.equal(p1[key], p2[key])

        p_one = model.predict_target_distribution(
            x, num_samples=1, generator=torch.Generator().manual_seed(1234)
        )
        assert p_one["sy_mean"].shape == (4, 5)
        assert p_one["y_mean"].shape == (4, 6)
        assert torch.equal(p_one["sy_epistemic_var"], torch.zeros(4, 5))
        assert torch.allclose(p_one["sy_total_var"], p_one["sy_aleatoric_var"])


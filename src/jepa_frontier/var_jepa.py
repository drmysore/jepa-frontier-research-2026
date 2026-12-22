"""Var-JEPA: A Variational Formulation of the Joint-Embedding Predictive Architecture.

Reference:
    "Var-JEPA: A Variational Formulation of the Joint-Embedding Predictive Architecture."
    arXiv:2603.20111 (Mar / Aug 2026 v2).

Var-JEPA formulates JEPA as a principled hierarchical latent-variable generative model
trained end-to-end under a single unified Evidence Lower Bound (ELBO) with NO EMA
target encoders, NO stop-gradient heuristics, and NO ad-hoc anti-collapse regularizers.

Generative model:
    p_theta(x, y, s_x, z, s_y) =
        p(s_x) * p(z) * p_theta(s_y | s_x, z) * p_theta(x | s_x) * p_theta(y | s_y)

Variational posterior factorization (zero target leakage into z):
    q_phi(s_x, z, s_y | x, y) =
        q_phi(s_x | x) * q_phi(z | s_x) * q_phi(s_y | s_x, z, y)

Exact negative ELBO:
    -ELBO(x, y) =
        -E[log p_theta(x | s_x)]
        -E[log p_theta(y | s_y)]
        + beta_x * KL(q_phi(s_x | x) || N(0, I))
        + beta_z * KL(q_phi(z | s_x) || N(0, I))
        + beta_y * KL(q_phi(s_y | s_x, z, y) || p_theta(s_y | s_x, z))

The conditional KL term ``KL(q_phi(s_y | s_x, z, y) || p_theta(s_y | s_x, z))``
generalizes JEPA's latent prediction MSE to a distribution-matching objective, giving
principled heteroscedastic latent uncertainty quantification at test time via
``p_theta(s_y | s_x, z)`` without ever observing ``y``.
"""

from __future__ import annotations

import math
import torch
import torch.nn as nn


class GaussianHead(nn.Module):
    """Linear projection head producing diagonal Gaussian parameters ``(mu, logvar)``.

    Bounds ``logvar`` to ``[min_logvar, max_logvar]`` for numerical stability during
    exponentiation, KL evaluation, and reparameterized sampling.

    Args:
        in_dim: Input feature dimension.
        latent_dim: Output Gaussian dimensionality.
        min_logvar: Lower clamp bound on log-variance (default ``-10.0``).
        max_logvar: Upper clamp bound on log-variance (default ``4.0``).
    """

    def __init__(
        self,
        in_dim: int,
        latent_dim: int,
        min_logvar: float = -10.0,
        max_logvar: float = 4.0,
    ) -> None:
        super().__init__()
        if in_dim < 1:
            raise ValueError(f"in_dim must be >= 1, got {in_dim}")
        if latent_dim < 1:
            raise ValueError(f"latent_dim must be >= 1, got {latent_dim}")
        if min_logvar >= max_logvar:
            raise ValueError(
                f"min_logvar ({min_logvar}) must be < max_logvar ({max_logvar})"
            )

        self.in_dim = in_dim
        self.latent_dim = latent_dim
        self.min_logvar = float(min_logvar)
        self.max_logvar = float(max_logvar)

        self.mu_proj = nn.Linear(in_dim, latent_dim)
        self.logvar_proj = nn.Linear(in_dim, latent_dim)

        # Start logvar near 0 (unit variance) for smooth initial ELBO optimization
        nn.init.normal_(self.logvar_proj.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.logvar_proj.bias)

    def forward(self, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Map hidden features ``(..., in_dim)`` to ``(mu, logvar)`` of shape ``(..., latent_dim)``."""
        if h.shape[-1] != self.in_dim:
            raise ValueError(
                f"Expected last dimension {self.in_dim}, got shape {tuple(h.shape)}"
            )
        mu = self.mu_proj(h)
        logvar = torch.clamp(
            self.logvar_proj(h), min=self.min_logvar, max=self.max_logvar
        )
        return mu, logvar


def sample_gaussian(
    mu: torch.Tensor,
    logvar: torch.Tensor,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Reparameterized sample ``z = mu + exp(0.5 * logvar) * eps``, ``eps ~ N(0, I)``.

    Args:
        mu: Mean tensor of shape ``(..., D)``.
        logvar: Log-variance tensor of identical shape ``(..., D)``.
        generator: Optional PRNG generator for deterministic sampling.

    Returns:
        Sample tensor of shape ``(..., D)`` supporting pathwise gradients.
    """
    if mu.shape != logvar.shape:
        raise ValueError(
            f"mu and logvar must have identical shapes, got {tuple(mu.shape)} and {tuple(logvar.shape)}"
        )
    std = torch.exp(0.5 * logvar)
    if generator is None:
        eps = torch.randn_like(mu)
    else:
        eps = torch.randn(
            mu.shape, device=mu.device, dtype=mu.dtype, generator=generator
        )
    return mu + std * eps


def gaussian_kl(
    mu_q: torch.Tensor,
    logvar_q: torch.Tensor,
    mu_p: torch.Tensor | None = None,
    logvar_p: torch.Tensor | None = None,
) -> torch.Tensor:
    """Closed-form KL divergence ``KL(N(mu_q, diag(e^logvar_q)) || N(mu_p, diag(e^logvar_p)))``.

    Sums across the last (latent) dimension so an input of shape ``(..., D)`` returns
    per-sample KL divergences in nats of shape ``(...,)``. When both ``mu_p`` and
    ``logvar_p`` are ``None``, computes the exact KL against the isotropic standard
    normal prior ``N(0, I)``.

    Args:
        mu_q: Mean of distribution ``q``, shape ``(..., D)``.
        logvar_q: Log-variance of distribution ``q``, shape ``(..., D)``.
        mu_p: Optional mean of distribution ``p``, shape ``(..., D)`` (defaults to 0).
        logvar_p: Optional log-variance of distribution ``p``, shape ``(..., D)`` (defaults to 0).

    Returns:
        Non-negative tensor of shape ``(...,)`` giving exact KL divergence in nats.
    """
    if mu_q.shape != logvar_q.shape:
        raise ValueError(
            f"mu_q and logvar_q must have identical shapes, got {tuple(mu_q.shape)} and {tuple(logvar_q.shape)}"
        )

    if mu_p is None and logvar_p is None:
        kl_per_dim = 0.5 * (torch.exp(logvar_q) + mu_q.pow(2) - 1.0 - logvar_q)
    else:
        if mu_p is None:
            mu_p = torch.zeros_like(mu_q)
        if logvar_p is None:
            logvar_p = torch.zeros_like(logvar_q)
        if mu_p.shape != mu_q.shape or logvar_p.shape != logvar_q.shape:
            raise ValueError(
                f"Prior shapes mu_p={tuple(mu_p.shape)}, logvar_p={tuple(logvar_p.shape)} "
                f"must match posterior shape {tuple(mu_q.shape)}"
            )
        kl_per_dim = 0.5 * (
            (logvar_p - logvar_q)
            + torch.exp(logvar_q - logvar_p)
            + (mu_q - mu_p).pow(2) * torch.exp(-logvar_p)
            - 1.0
        )
    return kl_per_dim.sum(dim=-1)


def _build_mlp(in_dim: int, hidden_dim: int, out_dim: int) -> nn.Sequential:
    """Two-hidden-layer LayerNorm+GELU MLP operating strictly per-sample."""
    return nn.Sequential(
        nn.Linear(in_dim, hidden_dim),
        nn.LayerNorm(hidden_dim),
        nn.GELU(),
        nn.Linear(hidden_dim, hidden_dim),
        nn.LayerNorm(hidden_dim),
        nn.GELU(),
        nn.Linear(hidden_dim, out_dim),
    )


def _build_backbone(in_dim: int, hidden_dim: int) -> nn.Sequential:
    """Two-layer LayerNorm+GELU feature backbone feeding a ``GaussianHead``."""
    return nn.Sequential(
        nn.Linear(in_dim, hidden_dim),
        nn.LayerNorm(hidden_dim),
        nn.GELU(),
        nn.Linear(hidden_dim, hidden_dim),
        nn.LayerNorm(hidden_dim),
        nn.GELU(),
    )


class VarJEPA(nn.Module):
    """Variational Joint-Embedding Predictive Architecture (arXiv:2603.20111).

    Implements all 5 probabilistic components under a single unified ELBO with no EMA,
    no stop-gradient, and no ad-hoc anti-collapse regularizers:
      1. Context posterior: ``q_phi(s_x | x)`` -> ``(mu_sx, logvar_sx)``
      2. Auxiliary latent posterior: ``q_phi(z | s_x)`` -> ``(mu_z, logvar_z)``
         (conditioned strictly on ``s_x`` so target ``y`` never leaks)
      3. Target posterior: ``q_phi(s_y | s_x, z, y)`` -> ``(mu_sy_post, logvar_sy_post)``
      4. Conditional predictor prior: ``p_theta(s_y | s_x, z)`` -> ``(mu_sy_prior, logvar_sy_prior)``
      5. Generative decoders: ``p_theta(x | s_x)`` and ``p_theta(y | s_y)``

    Args:
        context_dim: Dimensionality of context observations ``x``.
        target_dim: Dimensionality of target observations ``y`` (defaults to ``context_dim``).
        latent_dim: Dimensionality of context and target latents ``s_x, s_y``.
        aux_dim: Dimensionality of auxiliary latent ``z``.
        hidden_dim: Hidden width for encoder, predictor, and decoder MLPs.
        obs_std: Fixed isotropic observation std ``sigma_obs`` for Gaussian decoders
            ``p_theta(x | s_x) = N(dec_x(s_x), sigma_obs^2 I)`` and
            ``p_theta(y | s_y) = N(dec_y(s_y), sigma_obs^2 I)``.
            Keeping decoder observation noise homoscedastic ensures heteroscedastic
            predictive uncertainty is captured in ``p_theta(s_y | s_x, z)``.
        min_logvar: Lower log-variance clamp for all Gaussian heads.
        max_logvar: Upper log-variance clamp for all Gaussian heads.
    """

    def __init__(
        self,
        context_dim: int,
        target_dim: int | None = None,
        latent_dim: int = 16,
        aux_dim: int = 8,
        hidden_dim: int = 128,
        obs_std: float = 0.5,
        min_logvar: float = -10.0,
        max_logvar: float = 4.0,
    ) -> None:
        super().__init__()
        if target_dim is None:
            target_dim = context_dim
        if context_dim < 1 or target_dim < 1:
            raise ValueError(
                f"context_dim ({context_dim}) and target_dim ({target_dim}) must be >= 1"
            )
        if latent_dim < 1 or aux_dim < 1 or hidden_dim < 1:
            raise ValueError("latent_dim, aux_dim, and hidden_dim must be >= 1")
        if obs_std <= 0.0:
            raise ValueError(f"obs_std must be > 0, got {obs_std}")

        self.context_dim = context_dim
        self.target_dim = target_dim
        self.latent_dim = latent_dim
        self.aux_dim = aux_dim
        self.hidden_dim = hidden_dim
        self.obs_std = float(obs_std)
        self.min_logvar = float(min_logvar)
        self.max_logvar = float(max_logvar)

        # 1. Context posterior q_phi(s_x | x)
        self.context_backbone = _build_backbone(context_dim, hidden_dim)
        self.context_head = GaussianHead(
            hidden_dim, latent_dim, min_logvar=min_logvar, max_logvar=max_logvar
        )

        # 2. Auxiliary latent posterior q_phi(z | s_x) — strictly independent of y
        self.aux_backbone = _build_backbone(latent_dim, hidden_dim)
        self.aux_head = GaussianHead(
            hidden_dim, aux_dim, min_logvar=min_logvar, max_logvar=max_logvar
        )

        # 3. Target posterior q_phi(s_y | s_x, z, y) — used during training
        self.target_posterior_backbone = _build_backbone(
            latent_dim + aux_dim + target_dim, hidden_dim
        )
        self.target_posterior_head = GaussianHead(
            hidden_dim, latent_dim, min_logvar=min_logvar, max_logvar=max_logvar
        )

        # 4. Conditional predictor prior p_theta(s_y | s_x, z) — probabilistic JEPA predictor
        self.target_prior_backbone = _build_backbone(latent_dim + aux_dim, hidden_dim)
        self.target_prior_head = GaussianHead(
            hidden_dim, latent_dim, min_logvar=min_logvar, max_logvar=max_logvar
        )

        # 5. Generative decoders p_theta(x | s_x) and p_theta(y | s_y)
        self.context_decoder = _build_mlp(latent_dim, hidden_dim, context_dim)
        self.target_decoder = _build_mlp(latent_dim, hidden_dim, target_dim)

    def encode_context(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute context posterior parameters ``q_phi(s_x | x) -> (mu_sx, logvar_sx)``."""
        return self.context_head(self.context_backbone(x))

    def encode_aux(self, s_x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute auxiliary posterior ``q_phi(z | s_x) -> (mu_z, logvar_z)`` (no target input)."""
        return self.aux_head(self.aux_backbone(s_x))

    def encode_target_posterior(
        self, s_x: torch.Tensor, z: torch.Tensor, y: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute training target posterior ``q_phi(s_y | s_x, z, y) -> (mu_sy_post, logvar_sy_post)``."""
        inp = torch.cat([s_x, z, y], dim=-1)
        return self.target_posterior_head(self.target_posterior_backbone(inp))

    def predict_target_prior(
        self, s_x: torch.Tensor, z: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute conditional predictor prior ``p_theta(s_y | s_x, z) -> (mu_sy_prior, logvar_sy_prior)``."""
        inp = torch.cat([s_x, z], dim=-1)
        return self.target_prior_head(self.target_prior_backbone(inp))

    def decode_context(self, s_x: torch.Tensor) -> torch.Tensor:
        """Decode context mean ``E[p_theta(x | s_x)]``."""
        return self.context_decoder(s_x)

    def decode_target(self, s_y: torch.Tensor) -> torch.Tensor:
        """Decode target mean ``E[p_theta(y | s_y)]``."""
        return self.target_decoder(s_y)

    def _gaussian_nll(self, obs: torch.Tensor, mean: torch.Tensor) -> torch.Tensor:
        """Exact per-sample isotropic Gaussian negative log-likelihood ``-log N(obs; mean, obs_std^2 I)``."""
        obs_var = self.obs_std * self.obs_std
        log_const = math.log(2.0 * math.pi * obs_var)
        return 0.5 * ((obs - mean).pow(2) / obs_var + log_const).sum(dim=-1)

    def compute_elbo(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        beta_x: float = 1.0,
        beta_z: float = 1.0,
        beta_y: float = 1.0,
        generator: torch.Generator | None = None,
    ) -> dict[str, torch.Tensor]:
        """Evaluate the exact negative ELBO and all intermediate variational quantities.

        Ordering note: ``s_x``, ``q(z | s_x)``, ``z``, and ``p_theta(s_y | s_x, z)`` are
        all computed strictly before reading ``y``, guaranteeing zero target leakage both
        in the computational graph and in stochastic RNG consumption.

        Args:
            x: Context observations of shape ``(..., context_dim)``.
            y: Target observations of shape ``(..., target_dim)``.
            beta_x: Weight on ``KL(q(s_x | x) || N(0, I))``.
            beta_z: Weight on ``KL(q(z | s_x) || N(0, I))``.
            beta_y: Weight on ``KL(q(s_y | s_x, z, y) || p_theta(s_y | s_x, z))``.
            generator: Optional PRNG generator for deterministic reparameterization.

        Returns:
            Dictionary containing scalar losses (``loss``, ``neg_elbo``, ``elbo``,
            ``recon_x``, ``recon_y``, ``kl_x``, ``kl_z``, ``kl_y``), posterior/prior
            Gaussian parameters, sampled latents, and reconstructions.
        """
        if x.shape[:-1] != y.shape[:-1]:
            raise ValueError(
                f"Batch shapes of x {tuple(x.shape)} and y {tuple(y.shape)} must match"
            )
        if x.shape[-1] != self.context_dim:
            raise ValueError(f"Expected x last dim {self.context_dim}, got {x.shape[-1]}")
        if y.shape[-1] != self.target_dim:
            raise ValueError(f"Expected y last dim {self.target_dim}, got {y.shape[-1]}")

        # 1. Context posterior q_phi(s_x | x)
        mu_sx, logvar_sx = self.encode_context(x)
        s_x = sample_gaussian(mu_sx, logvar_sx, generator=generator)

        # 2. Auxiliary posterior q_phi(z | s_x) — strictly before touching y
        mu_z, logvar_z = self.encode_aux(s_x)
        z = sample_gaussian(mu_z, logvar_z, generator=generator)

        # 3. Conditional predictor prior p_theta(s_y | s_x, z) — strictly before touching y
        mu_sy_prior, logvar_sy_prior = self.predict_target_prior(s_x, z)

        # 4. Target posterior q_phi(s_y | s_x, z, y) — training only
        mu_sy_post, logvar_sy_post = self.encode_target_posterior(s_x, z, y)
        s_y = sample_gaussian(mu_sy_post, logvar_sy_post, generator=generator)

        # 5. Generative reconstructions p_theta(x | s_x) and p_theta(y | s_y)
        x_hat = self.decode_context(s_x)
        y_hat = self.decode_target(s_y)

        recon_x = self._gaussian_nll(x, x_hat).mean()
        recon_y = self._gaussian_nll(y, y_hat).mean()

        kl_x = gaussian_kl(mu_sx, logvar_sx).mean()
        kl_z = gaussian_kl(mu_z, logvar_z).mean()
        kl_y = gaussian_kl(
            mu_sy_post, logvar_sy_post, mu_sy_prior, logvar_sy_prior
        ).mean()

        neg_elbo = recon_x + recon_y + beta_x * kl_x + beta_z * kl_z + beta_y * kl_y
        elbo = -neg_elbo

        return {
            "loss": neg_elbo,
            "neg_elbo": neg_elbo,
            "elbo": elbo,
            "recon_x": recon_x,
            "recon_y": recon_y,
            "kl_x": kl_x,
            "kl_z": kl_z,
            "kl_y": kl_y,
            "s_x": s_x,
            "z": z,
            "s_y": s_y,
            "mu_sx": mu_sx,
            "logvar_sx": logvar_sx,
            "mu_z": mu_z,
            "logvar_z": logvar_z,
            "mu_sy_post": mu_sy_post,
            "logvar_sy_post": logvar_sy_post,
            "mu_sy_prior": mu_sy_prior,
            "logvar_sy_prior": logvar_sy_prior,
            "x_hat": x_hat,
            "y_hat": y_hat,
        }

    def forward(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        beta_x: float = 1.0,
        beta_z: float = 1.0,
        beta_y: float = 1.0,
        generator: torch.Generator | None = None,
    ) -> dict[str, torch.Tensor]:
        """Forward pass delegating to :meth:`compute_elbo`."""
        return self.compute_elbo(
            x,
            y,
            beta_x=beta_x,
            beta_z=beta_z,
            beta_y=beta_y,
            generator=generator,
        )

    def predict_target_distribution(
        self,
        x: torch.Tensor,
        num_samples: int = 16,
        generator: torch.Generator | None = None,
    ) -> dict[str, torch.Tensor]:
        """Monte Carlo predictive distribution over ``s_y`` and ``y`` given only context ``x``.

        Uses the Law of Total Variance over ``num_samples`` ancestral draws
        ``s_x ~ q_phi(s_x | x)``, ``z ~ q_phi(z | s_x)``, ``s_y ~ p_theta(s_y | s_x, z)``:
          - Aleatoric latent variance: ``E[exp(logvar_sy_prior)]``
          - Epistemic / context-stochastic latent variance: ``Var(mu_sy_prior)``
          - Total latent variance: ``aleatoric + epistemic``

        Args:
            x: Context observations of shape ``(..., context_dim)``.
            num_samples: Number of Monte Carlo trajectories ``M >= 1`` (default ``16``).
            generator: Optional PRNG generator for deterministic Monte Carlo draws.

        Returns:
            Dictionary with predictive means, aleatoric/epistemic/total variances and
            stds for ``s_y``, mean ``logvar_sy_prior``, decoded ``y`` predictive mean
            and variance, and raw Monte Carlo samples.
        """
        if num_samples < 1:
            raise ValueError(f"num_samples must be >= 1, got {num_samples}")
        if x.shape[-1] != self.context_dim:
            raise ValueError(f"Expected x last dim {self.context_dim}, got {x.shape[-1]}")

        mu_sx, logvar_sx = self.encode_context(x)
        expand_shape = (num_samples, *mu_sx.shape)
        mu_sx_mc = mu_sx.unsqueeze(0).expand(expand_shape)
        logvar_sx_mc = logvar_sx.unsqueeze(0).expand(expand_shape)

        s_x_mc = sample_gaussian(mu_sx_mc, logvar_sx_mc, generator=generator)
        mu_z_mc, logvar_z_mc = self.encode_aux(s_x_mc)
        z_mc = sample_gaussian(mu_z_mc, logvar_z_mc, generator=generator)

        mu_sy_prior_mc, logvar_sy_prior_mc = self.predict_target_prior(s_x_mc, z_mc)
        s_y_mc = sample_gaussian(mu_sy_prior_mc, logvar_sy_prior_mc, generator=generator)
        y_mc = self.decode_target(s_y_mc)

        # Law of Total Variance decomposition for latent s_y
        sy_mean = mu_sy_prior_mc.mean(dim=0)
        sy_aleatoric_var = torch.exp(logvar_sy_prior_mc).mean(dim=0)
        if num_samples > 1:
            sy_epistemic_var = mu_sy_prior_mc.var(dim=0, unbiased=False)
            y_latent_var = y_mc.var(dim=0, unbiased=False)
        else:
            sy_epistemic_var = torch.zeros_like(sy_mean)
            y_latent_var = torch.zeros_like(y_mc.squeeze(0))

        sy_total_var = sy_aleatoric_var + sy_epistemic_var
        logvar_sy_prior_mean = logvar_sy_prior_mc.mean(dim=0)

        y_mean = y_mc.mean(dim=0)
        y_total_var = y_latent_var + (self.obs_std * self.obs_std)

        return {
            "mu_sx": mu_sx,
            "logvar_sx": logvar_sx,
            "sy_mean": sy_mean,
            "sy_aleatoric_var": sy_aleatoric_var,
            "sy_epistemic_var": sy_epistemic_var,
            "sy_total_var": sy_total_var,
            "sy_aleatoric_std": torch.sqrt(sy_aleatoric_var.clamp_min(1e-12)),
            "sy_epistemic_std": torch.sqrt(sy_epistemic_var.clamp_min(1e-12)),
            "sy_total_std": torch.sqrt(sy_total_var.clamp_min(1e-12)),
            "logvar_sy_prior": logvar_sy_prior_mean,
            "y_mean": y_mean,
            "y_var": y_latent_var,
            "y_total_var": y_total_var,
            "y_std": torch.sqrt(y_total_var.clamp_min(1e-12)),
            "sy_samples": s_y_mc,
            "y_samples": y_mc,
            "mu_sy_prior_samples": mu_sy_prior_mc,
            "logvar_sy_prior_samples": logvar_sy_prior_mc,
        }


def train_var_jepa(
    model: VarJEPA,
    x: torch.Tensor,
    y: torch.Tensor,
    steps: int = 250,
    lr: float = 3e-3,
    batch_size: int = 64,
    beta_x: float = 1.0,
    beta_z: float = 1.0,
    beta_y: float = 1.0,
    weight_decay: float = 1e-4,
    grad_clip: float = 5.0,
    seed: int = 0,
) -> dict[str, list[float]]:
    """Train a ``VarJEPA`` model end-to-end by minimizing the unified negative ELBO.

    Args:
        model: ``VarJEPA`` instance optimized in-place.
        x: Context dataset tensor of shape ``(N, context_dim)``.
        y: Target dataset tensor of shape ``(N, target_dim)``.
        steps: Number of gradient updates.
        lr: AdamW learning rate.
        batch_size: Minibatch size per gradient step (capped at ``N``).
        beta_x: Weight on ``KL(q(s_x | x) || N(0, I))``.
        beta_z: Weight on ``KL(q(z | s_x) || N(0, I))``.
        beta_y: Weight on ``KL(q(s_y | s_x, z, y) || p_theta(s_y | s_x, z))``.
        weight_decay: AdamW weight decay.
        grad_clip: Max L2 gradient norm (disabled when ``<= 0``).
        seed: PRNG seed for deterministic minibatch and latent sampling.

    Returns:
        Dictionary of per-step scalar float histories: ``neg_elbo``, ``elbo``,
        ``recon_x``, ``recon_y``, ``kl_x``, ``kl_z``, and ``kl_y``.
    """
    if steps < 1:
        raise ValueError(f"steps must be >= 1, got {steps}")
    if x.ndim != 2 or y.ndim != 2:
        raise ValueError(
            f"Expected 2D tensors x (N, D_x) and y (N, D_y), got {tuple(x.shape)} and {tuple(y.shape)}"
        )
    if x.shape[0] != y.shape[0] or x.shape[0] < 1:
        raise ValueError(
            f"x and y must share non-zero sample count, got {x.shape[0]} and {y.shape[0]}"
        )

    num_samples = x.shape[0]
    eff_batch = min(batch_size, num_samples)
    gen = torch.Generator().manual_seed(seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    history: dict[str, list[float]] = {
        "neg_elbo": [],
        "elbo": [],
        "recon_x": [],
        "recon_y": [],
        "kl_x": [],
        "kl_z": [],
        "kl_y": [],
    }

    model.train()
    for _ in range(steps):
        idx = torch.randperm(num_samples, generator=gen)[:eff_batch]
        x_batch = x[idx]
        y_batch = y[idx]

        optimizer.zero_grad(set_to_none=True)
        out = model.compute_elbo(
            x_batch,
            y_batch,
            beta_x=beta_x,
            beta_z=beta_z,
            beta_y=beta_y,
            generator=gen,
        )
        loss = out["neg_elbo"]
        loss.backward()
        if grad_clip > 0.0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
        optimizer.step()

        history["neg_elbo"].append(float(loss.item()))
        history["elbo"].append(float(out["elbo"].item()))
        history["recon_x"].append(float(out["recon_x"].item()))
        history["recon_y"].append(float(out["recon_y"].item()))
        history["kl_x"].append(float(out["kl_x"].item()))
        history["kl_z"].append(float(out["kl_z"].item()))
        history["kl_y"].append(float(out["kl_y"].item()))

    return history

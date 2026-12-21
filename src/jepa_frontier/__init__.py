"""JEPA & 2026 Frontier AI Architectures Research Suite.

Self-contained, mathematically faithful PyTorch implementations and CPU
reproducible benchmarks of 2025-2026 papers from Brown/NYU/Mila/Meta/AMI Labs,
Stanford, MIT, ETH Zurich, Oxford, Cambridge, and EPFL.
"""

from jepa_frontier.env import MultiTimescalePointMassEnv, WorldConfig
from jepa_frontier.frontier_2026 import (
    ContextDistillationTTT,
    MaskedDiscreteDiffusionLM,
    StateSpaceAttention,
    StateSpaceAttentionState,
    StratifiedSearchResult,
    TTTAdaptationMetrics,
    TTTLinearLayer,
    stratified_test_time_search,
)
from jepa_frontier.hjepa import HJEPA, HJEPAConfig, train_hjepa
from jepa_frontier.lewm import LatentPredictor, LeWorldModel, PixelEncoder, train_lewm
from jepa_frontier.sigreg import LeJEPA, SIGReg, effective_rank, epps_pulley_1d
from jepa_frontier.t2g_lrc import (
    POINT_MASS_STATE_NAMES,
    TimeToGoalMetric,
    evaluate_world_model_lrc,
    fit_linear_state_probe,
    latent_rollout_consistency,
    temporal_ranking_accuracy,
    train_t2g_metric,
)

__all__ = [
    "SIGReg",
    "LeJEPA",
    "epps_pulley_1d",
    "effective_rank",
    "WorldConfig",
    "MultiTimescalePointMassEnv",
    "PixelEncoder",
    "LatentPredictor",
    "LeWorldModel",
    "train_lewm",
    "HJEPAConfig",
    "HJEPA",
    "train_hjepa",
    "TimeToGoalMetric",
    "train_t2g_metric",
    "temporal_ranking_accuracy",
    "latent_rollout_consistency",
    "evaluate_world_model_lrc",
    "fit_linear_state_probe",
    "POINT_MASS_STATE_NAMES",
    "TTTLinearLayer",
    "ContextDistillationTTT",
    "TTTAdaptationMetrics",
    "StateSpaceAttention",
    "StateSpaceAttentionState",
    "MaskedDiscreteDiffusionLM",
    "StratifiedSearchResult",
    "stratified_test_time_search",
]

"""JEPA & 2026 Frontier AI Architectures Research Suite.

Self-contained, mathematically faithful PyTorch implementations and CPU
reproducible benchmarks of 2025-2026 papers from Brown/NYU/Mila/Meta/AMI Labs,
Stanford, MIT, ETH Zurich, Oxford, Cambridge, and EPFL.
"""

from jepa_frontier.d_jepa import (
    DJEPARescorer,
    DecisionAlignmentOperator,
    DecisionAlignmentOutput,
    compute_decision_alignment_loss,
    measure_decision_local_gap,
)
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
from jepa_frontier.lambda_jepa import LambdaJEPA, SACReg, compare_backbone_collapse
from jepa_frontier.lapa import (
    AttributionSummary,
    LAPAWrapper,
    LandingModel,
    SegmentOutcome,
    aggregate_segment_outcomes,
    attribute_segment_failure,
)
from jepa_frontier.levjepa import (
    LeVJEPA,
    PreLNTransformerBlock,
    build_block_causal_mask,
    build_block_causal_mask_from_frame_ids,
    random_token_drop,
)
from jepa_frontier.lewm import LatentPredictor, LeWorldModel, PixelEncoder, train_lewm
from jepa_frontier.lrc_jepa import (
    CrossAttentionResidualDecoder,
    LRCJEPA,
    ResidualContextExtractor,
    make_nuisance_background_obs,
    train_lrc_jepa,
)
from jepa_frontier.mjepa import MJEPA, ModalityTokenizer, SharedLatentPredictor
from jepa_frontier.pipeline import run_jepa_world_model_pipeline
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
from jepa_frontier.var_jepa import (
    GaussianHead,
    VarJEPA,
    gaussian_kl,
    sample_gaussian,
    train_var_jepa,
)
from jepa_frontier.vl_jepa import (
    CrossModalPredictor,
    LatentTextDecoder,
    QueryEncoder,
    SelectiveDecodeResult,
    SelectiveStreamDecoder,
    TextYEncoder,
    VLJEPA,
    VisionXEncoder,
    bidirectional_infonce_loss,
)

from jepa_frontier import data, lapa_tuning, phys_jepa, quant_jepa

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
    "LandingModel",
    "SegmentOutcome",
    "AttributionSummary",
    "attribute_segment_failure",
    "aggregate_segment_outcomes",
    "LAPAWrapper",
    "ResidualContextExtractor",
    "CrossAttentionResidualDecoder",
    "LRCJEPA",
    "make_nuisance_background_obs",
    "train_lrc_jepa",
    "VisionXEncoder",
    "QueryEncoder",
    "TextYEncoder",
    "CrossModalPredictor",
    "LatentTextDecoder",
    "VLJEPA",
    "SelectiveDecodeResult",
    "SelectiveStreamDecoder",
    "bidirectional_infonce_loss",
    "GaussianHead",
    "sample_gaussian",
    "gaussian_kl",
    "VarJEPA",
    "train_var_jepa",
    "SACReg",
    "LambdaJEPA",
    "compare_backbone_collapse",
    "build_block_causal_mask",
    "build_block_causal_mask_from_frame_ids",
    "random_token_drop",
    "PreLNTransformerBlock",
    "LeVJEPA",
    "DecisionAlignmentOutput",
    "DecisionAlignmentOperator",
    "DJEPARescorer",
    "compute_decision_alignment_loss",
    "measure_decision_local_gap",
    "ModalityTokenizer",
    "SharedLatentPredictor",
    "MJEPA",
    "run_jepa_world_model_pipeline",
    "TTTLinearLayer",
    "ContextDistillationTTT",
    "TTTAdaptationMetrics",
    "StateSpaceAttention",
    "StateSpaceAttentionState",
    "MaskedDiscreteDiffusionLM",
    "StratifiedSearchResult",
    "stratified_test_time_search",
    "data",
    "lapa_tuning",
    "phys_jepa",
    "quant_jepa",
]

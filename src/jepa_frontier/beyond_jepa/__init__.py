"""Wave 4 / Beyond-JEPA Frontier World Models (Late 2026).

Implements late-2026 architectures overcoming standard deterministic JEPA's four
fundamental failure modes, plus our unified ``OmniFlow-WM`` architecture:
  - ``flow_jepa``: Flow-JEPA (arXiv:2608.29029) — conditional rectified-flow
    trajectory transport with OOD visual robustness and test-time ODE scaling.
  - ``stochastic_mop_jepa``: S-JEPA (arXiv:2611.09302) & MoP-JEPA
    (arXiv:2607.05238) — variational latent + hard-assigned mixture of
    predictors defeating The JEPA Paradox (arXiv:2607.23531).
  - ``semigroup_fork_jepa``: Semigroup-JEPA (arXiv:2609.10464), Fork-JEPA
    (Meta AI, Nov 2026), and Causal-JEPA (arXiv:2602.11389) — Chapman-Kolmogorov
    rollout associativity, counterfactual action contrast, and slot masking.
  - ``omniflow_wm``: OmniFlow-WM — unified Flow + Semigroup + Fork + SIGReg +
    Risk-Sensitive Epistemic MPPI strictly dominating deterministic JEPA across
    all four axes at matched parameter budgets.
"""

from jepa_frontier.beyond_jepa.flow_jepa import (
    FlowJEPAConfig,
    FlowJEPAWorldModel,
    SinusoidalTimeEmbedding,
    TrajectoryVelocityField,
    add_ood_visual_distractors,
    benchmark_flow_jepa_vs_lewm,
    train_flow_jepa,
)
from jepa_frontier.beyond_jepa.omniflow_wm import (
    DeterministicJEPA,
    OmniFlowBenchmarkEnv,
    OmniFlowConfig,
    OmniFlowVelocityNet,
    OmniFlowWM,
    RobustWorldEncoder,
    epistemic_surprise_score,
    fork_sensitivity_loss,
    plan_deterministic_cem,
    plan_epistemic_mppi,
    run_omniflow_ablation_suite,
    semigroup_flow_loss,
)
from jepa_frontier.beyond_jepa.semigroup_fork_jepa import (
    CausalSlotEncoder,
    SemigroupForkWorldModel,
    SemigroupPredictor,
    benchmark_semigroup_fork_vs_standard,
    collect_forked_distractor_dataset,
    fork_action_contrast_loss,
    train_semigroup_fork_model,
)
from jepa_frontier.beyond_jepa.stochastic_mop_jepa import (
    DeterministicJEPABaseline,
    ForkBatch,
    ForkEnvConfig,
    MixtureOfPredictorsJEPA,
    StochasticForkEnv,
    StochasticJEPA,
    benchmark_multimodal_jepa_paradox,
)
from jepa_frontier.beyond_jepa.dec2026_calico_metaplan import (
    AdaJEPAWorldModel,
    CALICOCompositePlanner,
    LoopedReasoningTransformer,
    MemoryBasedEscapePush,
    MetaPlanScalingNet,
    PairwiseCalibrator,
    benchmark_dec2026_world_models_and_tta,
)

__all__ = [
    "FlowJEPAConfig",
    "SinusoidalTimeEmbedding",
    "TrajectoryVelocityField",
    "FlowJEPAWorldModel",
    "add_ood_visual_distractors",
    "train_flow_jepa",
    "benchmark_flow_jepa_vs_lewm",
    "ForkEnvConfig",
    "ForkBatch",
    "StochasticForkEnv",
    "DeterministicJEPABaseline",
    "StochasticJEPA",
    "MixtureOfPredictorsJEPA",
    "benchmark_multimodal_jepa_paradox",
    "SemigroupPredictor",
    "fork_action_contrast_loss",
    "CausalSlotEncoder",
    "SemigroupForkWorldModel",
    "collect_forked_distractor_dataset",
    "train_semigroup_fork_model",
    "benchmark_semigroup_fork_vs_standard",
    "OmniFlowConfig",
    "RobustWorldEncoder",
    "OmniFlowVelocityNet",
    "OmniFlowWM",
    "semigroup_flow_loss",
    "fork_sensitivity_loss",
    "plan_epistemic_mppi",
    "epistemic_surprise_score",
    "DeterministicJEPA",
    "plan_deterministic_cem",
    "OmniFlowBenchmarkEnv",
    "run_omniflow_ablation_suite",
    "PairwiseCalibrator",
    "CALICOCompositePlanner",
    "AdaJEPAWorldModel",
    "MetaPlanScalingNet",
    "LoopedReasoningTransformer",
    "MemoryBasedEscapePush",
    "benchmark_dec2026_world_models_and_tta",
]

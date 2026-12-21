"""2026 Frontier Architectures Subpackage.

Provides faithful, CPU-reproducible PyTorch implementations of three major
2025-2026 architectural paradigms complementing JEPA world models:

- ``ttt_memory``: Fast-Weight Test-Time Training (``TTTLinearLayer`` &
  ``ContextDistillationTTT``; arXiv:2407.04620, arXiv:2601.16175, arXiv:2608.01672).
- ``state_space_attn``: Switching Linear / State Space Attention with
  context-dependent retention and exact chunked/streaming equivalence
  (``StateSpaceAttention``; arXiv:2609.39034, arXiv:2611.33625).
- ``discrete_diffusion``: Masked Discrete Diffusion Language Models and
  Stratified Test-Time Scaling Search (``MaskedDiscreteDiffusionLM`` &
  ``stratified_test_time_search``; arXiv:2607.13431, arXiv:2604.06260).
"""

from jepa_frontier.frontier_2026.discrete_diffusion import (
    MaskedDiscreteDiffusionLM,
    StratifiedSearchResult,
    stratified_test_time_search,
)
from jepa_frontier.frontier_2026.state_space_attn import (
    StateSpaceAttention,
    StateSpaceAttentionState,
)
from jepa_frontier.frontier_2026.ttt_memory import (
    ContextDistillationTTT,
    TTTAdaptationMetrics,
    TTTLinearLayer,
)

__all__ = [
    "TTTLinearLayer",
    "ContextDistillationTTT",
    "TTTAdaptationMetrics",
    "StateSpaceAttention",
    "StateSpaceAttentionState",
    "MaskedDiscreteDiffusionLM",
    "StratifiedSearchResult",
    "stratified_test_time_search",
]

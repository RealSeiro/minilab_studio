"""Universal Procedural-Domain Two-Stage LM2LM-DAPO & Structured-CoT SFT package."""

from .prompt_schema import build_proposer_messages, parse_proposal_response
from .domain_generator import ProceduralDomain, ProceduralDomainGenerator
from .reward import (
    GroupRewardResult,
    UniversalRWMRewardEngine,
    VerifiableMultiTurnRewardEngine,
    compute_discounted_turn_returns,
    is_informative_group,
    overlong_penalty,
)
from .calibration import run_on_policy_calibration
from .sft_data import build_analytical_think, generate_chat_tools_sft, generate_proposer_sft
from .dapo import (
    UniversalDAPOTrainer,
    build_post_eos_mask,
    compute_dapo_loss,
    compute_group_advantages,
    dapo_minibatch_update,
    forward_response_logps,
    run_multiturn_episode,
    selective_token_logps,
)

__all__ = [
    "GroupRewardResult",
    "ProceduralDomain",
    "ProceduralDomainGenerator",
    "UniversalDAPOTrainer",
    "UniversalRWMRewardEngine",
    "VerifiableMultiTurnRewardEngine",
    "build_analytical_think",
    "build_proposer_messages",
    "compute_dapo_loss",
    "compute_group_advantages",
    "dapo_minibatch_update",
    "generate_chat_tools_sft",
    "generate_proposer_sft",
    "is_informative_group",
    "overlong_penalty",
    "parse_proposal_response",
    "run_multiturn_episode",
    "run_on_policy_calibration",
]

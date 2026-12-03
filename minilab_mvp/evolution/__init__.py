"""Evolution & Defense Engine: Anytime-Valid Sequential Evidence, Replication Gate, and Dynamic LLM Hypotheses."""

from .evidence import EvidenceSnapshot, SequentialEvidenceTracker, gaussian_logpdf, student_t_logpdf
from .llm_hypothesis import LLMHypothesisGenerator, ProposedHypothesis
from .revision_gate import RevisionEvent, RevisionGate

__all__ = [
    "EvidenceSnapshot",
    "LLMHypothesisGenerator",
    "ProposedHypothesis",
    "RevisionEvent",
    "RevisionGate",
    "SequentialEvidenceTracker",
    "gaussian_logpdf",
    "student_t_logpdf",
]

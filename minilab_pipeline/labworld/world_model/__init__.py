"""World Model v4: Mixed-type PFN v3, Expanded Prior, 4-Loop Evolution, Conformal Uncertainty, and Acquisition."""

from .encoder import MixedEncodedBatch, MixedInputEncoder, extract_smiles_descriptors
from .pfn_prior import ExpandedScientificPriorSampler
from .pfn_v3 import InContextLabPFNv3, PretrainedLabPFNv3
from .mechanisms import (
    CrystallizedMechanisticWorldV4,
    DomainPriorV4,
    HeuristicPriorEngine,
    LabMemoryV4,
    LocalPriorConflictGate,
    MechanismBankV4,
)
from .core import LabWorldV4, ObjectivePrediction, WorldPredictionV4
from .acquisition import MultiObjectiveAcquisition

__all__ = [
    "CrystallizedMechanisticWorldV4",
    "DomainPriorV4",
    "ExpandedScientificPriorSampler",
    "HeuristicPriorEngine",
    "InContextLabPFNv3",
    "LabMemoryV4",
    "LabWorldV4",
    "LocalPriorConflictGate",
    "MechanismBankV4",
    "MixedEncodedBatch",
    "MixedInputEncoder",
    "MultiObjectiveAcquisition",
    "ObjectivePrediction",
    "PretrainedLabPFNv3",
    "WorldPredictionV4",
    "extract_smiles_descriptors",
]

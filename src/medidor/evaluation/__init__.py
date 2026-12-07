"""Systematic evaluation (Phase 6): ground-truth manifests, runner, metrics and reports."""

from medidor.evaluation.manifest import (
    Conditions,
    GroundTruthObject,
    Manifest,
    ObjectRef,
    Sample,
    SampleKind,
    Split,
    check_manifest,
    load_manifest,
)
from medidor.evaluation.metrics import ErrorStats, EvalSummary, summarize
from medidor.evaluation.runner import SampleOutcome, evaluate_manifest, match_objects

__all__ = [
    "Conditions",
    "ErrorStats",
    "EvalSummary",
    "GroundTruthObject",
    "Manifest",
    "ObjectRef",
    "Sample",
    "SampleKind",
    "SampleOutcome",
    "Split",
    "check_manifest",
    "evaluate_manifest",
    "load_manifest",
    "match_objects",
    "summarize",
]

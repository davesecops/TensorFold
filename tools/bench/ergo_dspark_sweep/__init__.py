"""Reproducible 4-arm Ergo-dspark temperature-sweep benchmark and parity harness."""
from .matrix import ARM_ORDER, MatrixSpec, PromptSpec, SweepCell, build_matrix_spec, rotated_arms, token_sha256

__all__ = [
    "ARM_ORDER",
    "MatrixSpec",
    "PromptSpec",
    "SweepCell",
    "build_matrix_spec",
    "rotated_arms",
    "token_sha256",
]

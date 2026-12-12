"""
LIBKT — Language-Informed Bayesian Knowledge Tracing
===================================================

A Dynamic Bayesian Network (DBN) framework for modelling student skill mastery
from open-ended question responses with rubric-level scoring.

Modules
-------
config       – Global / per-experiment configuration dataclasses.
data         – Data schemas and dataset utilities.
model        – Core DBN construction and parameterisation with PyTorch.
prerequisites– Q-matrix and skill-graph construction utilities.
prior        – Prior distribution construction for model parameters.
llm          – LLM integration (vLLM serving, embedding extraction, rubric scoring).
inference    – EM / MLE parameter estimation and training loop.
evaluation   – Score prediction and evaluation metrics.
utils        – Shared helper functions.
"""

__version__ = "0.1.0"

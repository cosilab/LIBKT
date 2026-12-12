"""LIBKT with a fixed symmetric noise channel on observed rubric grades.

Latent rubric probabilities p(Y=1|S) still drive solution choice and code
generation. Only semantic-grade observations use p(Z=1|S)=epsilon+(1-2epsilon)p.
Execution-based testcase observations are excluded from this noise channel.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch

from ..config import validate_observation_epsilon
from .dbn import LIBKTModel


class LIBKTNoisyModel(LIBKTModel):
    """An explicitly configured, fixed-rate rubric observation model."""

    def __init__(
        self,
        *args,
        epsilon: float,
        semantic_rubric_mask: torch.Tensor | None = None,
        **kwargs,
    ):
        self._epsilon = validate_observation_epsilon(epsilon)
        super().__init__(*args, **kwargs)
        if semantic_rubric_mask is None:
            semantic_rubric_mask = torch.ones(self.num_rubrics, dtype=torch.bool)
        semantic_rubric_mask = torch.as_tensor(
            semantic_rubric_mask, dtype=torch.bool, device=self.device
        )
        if tuple(semantic_rubric_mask.shape) != (self.num_rubrics,):
            raise ValueError("semantic_rubric_mask must contain one flag per rubric.")
        self.register_buffer(
            "semantic_rubric_mask", semantic_rubric_mask.detach().clone()
        )

    @property
    def epsilon(self) -> float:
        return self._epsilon

    def observation_probabilities(
        self,
        latent_probabilities: torch.Tensor,
        rubric_indices: torch.Tensor | None = None,
    ) -> torch.Tensor:
        mask = self.semantic_rubric_mask
        if rubric_indices is not None:
            mask = mask[rubric_indices.to(mask.device)]
        if latent_probabilities.shape[-1] != mask.numel():
            raise ValueError(
                "Observation probabilities and semantic rubric mask must have the same rubric dimension."
            )
        if self.epsilon == 0.0:
            return latent_probabilities
        reported = self.epsilon + (1.0 - 2.0 * self.epsilon) * latent_probabilities
        return torch.where(
            mask.to(latent_probabilities.device), reported, latent_probabilities
        )

    def observation_noise_state(self) -> dict:
        return {
            "type": "fixed_symmetric_rubric_flip",
            "epsilon": self.epsilon,
            "semantic_rubric_mask": self.semantic_rubric_mask.detach().cpu().clone(),
        }

    def validate_observation_noise_state(self, state: dict | None) -> None:
        if (
            state is None
            or state.get("type") != "fixed_symmetric_rubric_flip"
            or state.get("epsilon") != self.epsilon
        ):
            raise ValueError(
                "Checkpoint observation model/epsilon does not match LIBKT-noisy configuration. Use a checkpoint from the same epsilon run."
            )
        saved_mask = torch.as_tensor(
            state.get("semantic_rubric_mask"), dtype=torch.bool
        )
        if not torch.equal(saved_mask.cpu(), self.semantic_rubric_mask.cpu()):
            raise ValueError(
                "Checkpoint semantic/testcase rubric mask does not match this dataset."
            )

    def save_parameters(self, output_dir: str) -> None:
        super().save_parameters(output_dir)
        path = Path(output_dir) / "emission_parameters.json"
        parameters = json.loads(path.read_text())
        state = self.observation_noise_state()
        state["semantic_rubric_mask"] = state["semantic_rubric_mask"].tolist()
        parameters["observation_noise"] = state
        path.write_text(json.dumps(parameters, indent=4) + "\n")

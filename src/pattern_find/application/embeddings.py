from __future__ import annotations

import uuid
from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np

from pattern_find.infrastructure.config import EmbeddingSettings, RuntimeSettings


class EmbeddingEncoder(ABC):
    name: str
    dimension: int

    @abstractmethod
    def encode_batch(self, feature_matrices: list[np.ndarray]) -> np.ndarray:
        raise NotImplementedError


class TemporalCNNEncoder(EmbeddingEncoder):
    """Deterministic Temporal CNN encoder with optional checkpoint loading."""

    name = "temporal_cnn"

    def __init__(self, settings: EmbeddingSettings, runtime: RuntimeSettings):
        self.dimension = settings.dimension
        self._torch = self._import_torch()
        self.device = runtime.device
        self.model = self._build_model(input_channels=32, dimension=settings.dimension)
        if settings.checkpoint_path:
            checkpoint = Path(settings.checkpoint_path)
            if checkpoint.exists():
                state = self._torch.load(checkpoint, map_location=self.device)
                self.model.load_state_dict(state)
        self.model.to(self.device)
        self.model.eval()

    @staticmethod
    def _import_torch():
        import torch

        return torch

    def _build_model(self, input_channels: int, dimension: int):
        torch = self._torch
        torch.manual_seed(42)

        class TemporalCNN(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.net = torch.nn.Sequential(
                    torch.nn.Conv1d(input_channels, 64, kernel_size=5, padding=2),
                    torch.nn.GELU(),
                    torch.nn.BatchNorm1d(64),
                    torch.nn.Conv1d(64, 128, kernel_size=5, padding=2),
                    torch.nn.GELU(),
                    torch.nn.AdaptiveAvgPool1d(1),
                    torch.nn.Flatten(),
                    torch.nn.Linear(128, dimension),
                )

            def forward(self, value):
                embedding = self.net(value)
                return torch.nn.functional.normalize(embedding, dim=1)

        return TemporalCNN()

    def encode_batch(self, feature_matrices: list[np.ndarray]) -> np.ndarray:
        if not feature_matrices:
            return np.empty((0, self.dimension), dtype=np.float32)
        max_length = max(matrix.shape[0] for matrix in feature_matrices)
        batch = np.zeros((len(feature_matrices), max_length, feature_matrices[0].shape[1]), dtype=np.float32)
        for index, matrix in enumerate(feature_matrices):
            batch[index, : matrix.shape[0], :] = matrix
        torch = self._torch
        tensor = torch.from_numpy(batch).to(self.device).transpose(1, 2)
        with torch.no_grad():
            embeddings = self.model(tensor).cpu().numpy().astype(np.float32)
        return embeddings


class EncoderFactory:
    def __init__(self, embedding_settings: EmbeddingSettings, runtime_settings: RuntimeSettings):
        self.embedding_settings = embedding_settings
        self.runtime_settings = runtime_settings

    def available_models(self) -> list[dict[str, str | int]]:
        return [
            {
                "name": "temporal_cnn",
                "status": "available",
                "dimension": self.embedding_settings.dimension,
            }
        ]

    def create(self, model_name: str | None = None) -> EmbeddingEncoder:
        selected = model_name or self.embedding_settings.model
        if selected == "temporal_cnn":
            return TemporalCNNEncoder(self.embedding_settings, self.runtime_settings)
        raise ValueError(f"Embedding model is not installed or enabled: {selected}")


def stable_point_id(window_id: int, model_name: str, dimension: int) -> str:
    raw = f"{window_id}:{model_name}:{dimension}"
    return str(uuid.uuid5(uuid.NAMESPACE_URL, raw))

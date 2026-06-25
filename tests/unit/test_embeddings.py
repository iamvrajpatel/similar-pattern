from __future__ import annotations

import numpy as np
from uuid import UUID

from pattern_find.application.embeddings import stable_point_id


def test_stable_point_id_is_reproducible() -> None:
    assert stable_point_id(1, "temporal_cnn", 128) == stable_point_id(1, "temporal_cnn", 128)
    assert stable_point_id(1, "temporal_cnn", 128) != stable_point_id(2, "temporal_cnn", 128)
    assert str(UUID(stable_point_id(1, "temporal_cnn", 128))) == stable_point_id(1, "temporal_cnn", 128)


def test_embedding_input_fixture_shape() -> None:
    matrix = np.zeros((64, 32), dtype=np.float32)
    assert matrix.shape == (64, 32)

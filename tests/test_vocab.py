"""The vocabulary scripts need torch and matplotlib, which are not test dependencies."""

import sys

import numpy as np
import pytest

from adaptive_serving.config import REPO_ROOT

pytest.importorskip("torch")
pytest.importorskip("matplotlib")
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import torch
from build_vocab import top_tokens
from vocab_coverage import ceiling, load_map


def test_d2t_is_read_as_offsets(tmp_path):
    t2d = torch.tensor([True, False, True, False, False, True])
    state = {"d2t": torch.tensor([0, 1, 3]), "t2d": t2d, "lm_head.weight": torch.zeros(3, 2)}
    torch.save(state, tmp_path / "ok.bin")
    ids, width = load_map(tmp_path / "ok.bin")
    assert ids.tolist() == [0, 2, 5] and width == 6
    torch.save(state | {"d2t": torch.tensor([0, 2, 5])}, tmp_path / "absolute.bin")
    with pytest.raises(AssertionError):
        load_map(tmp_path / "absolute.bin")


def test_vocabulary_keeps_frequent_tokens_and_fills_with_low_ids():
    assert top_tokens(np.array([0, 5, 0, 0, 9, 1]), 5).tolist() == [0, 1, 2, 4, 5]


@pytest.mark.parametrize(
    ("covered", "rounds"),
    [([0] * 9, 8), ([1] * 9, 2), ([1, 0, 1, 0, 1], 3), ([1, 1, 1, 0, 1, 1, 1, 1, 1], 3)],
)
def test_ceiling_counts_rounds_of_a_perfect_draft(covered, rounds):
    # Token id = position, so the mask marks which positions can be drafted.
    assert ceiling(np.arange(len(covered)), np.array(covered, dtype=bool)) == rounds

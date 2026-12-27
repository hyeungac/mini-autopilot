import numpy as np
import pytest

from src.preprocessing import direction, make_windows, split_sources
from src.train import evaluate


@pytest.mark.parametrize("dx, cls", [(-11, 0), (-10, 1), (0, 1), (10, 1), (11, 2)])
def test_direction_boundary(dx, cls):
    assert direction(dx) == cls


def test_last_frame_alignment():
    frames = np.arange(7).reshape(7, 1, 1, 1)
    x, y = make_windows(frames, [0, 0, 0, 0, -11, np.nan, 11])
    assert x[..., 0, 0, 0].tolist() == [[0, 1, 2, 3, 4], [2, 3, 4, 5, 6]]
    assert y.tolist() == [0, 2]


def test_short_or_misaligned_input():
    frames = np.zeros((4, 4, 4, 1))
    x, y = make_windows(frames, np.zeros(4))
    assert x.shape == (0, 5, 4, 4, 1) and y.size == 0
    with pytest.raises(ValueError):
        make_windows(frames, np.zeros(3))


def test_video_disjoint_split(tmp_path):
    original = tmp_path / "train.mov"
    alias = tmp_path / "alias.mov"
    original.touch()
    alias.symlink_to(original)
    with pytest.raises(ValueError, match="separate videos"):
        split_sources([original], [alias])
    train, valid = split_sources([original], [tmp_path / "another.mov"])
    assert not set(train) & set(valid)


def test_metrics_keep_missing_classes():
    report = evaluate([0, 1, 1, 1], [0, 0, 1, 1])
    assert report["always_straight_accuracy"] == 0.75
    assert report["confusion_matrix"] == [[1, 0, 0], [1, 2, 0], [0, 0, 0]]
    assert report["per_class"]["left"]["recall"] == 1

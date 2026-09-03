import numpy as np

from medscanqc.dice import dice_score, multiclass_dice


def test_perfect_overlap_is_one():
    mask = np.zeros((4, 4, 4), dtype=bool)
    mask[1:3, 1:3, 1:3] = True
    assert dice_score(mask, mask) == 1.0


def test_no_overlap_is_zero():
    a = np.zeros((4, 4, 4), dtype=bool)
    a[0, 0, 0] = True
    b = np.zeros((4, 4, 4), dtype=bool)
    b[3, 3, 3] = True
    assert dice_score(a, b) < 1e-3


def test_both_empty_is_defined_as_one():
    a = np.zeros((4, 4, 4), dtype=bool)
    b = np.zeros((4, 4, 4), dtype=bool)
    assert dice_score(a, b) == 1.0


def test_known_partial_overlap_value():
    # pred: 4 voxels, target: 4 voxels, intersection: 2 voxels
    # dice = 2*2 / (4+4) = 0.5
    pred = np.zeros((10,), dtype=bool)
    pred[0:4] = True
    target = np.zeros((10,), dtype=bool)
    target[2:6] = True
    assert abs(dice_score(pred, target) - 0.5) < 1e-3


def test_shape_mismatch_raises():
    a = np.zeros((2, 2))
    b = np.zeros((3, 3))
    try:
        dice_score(a, b)
        assert False, "expected ValueError"
    except ValueError:
        pass


def test_multiclass_dice_per_class():
    pred = np.array([0, 1, 1, 2, 2, 2])
    target = np.array([0, 1, 2, 2, 2, 0])
    result = multiclass_dice(pred, target, num_classes=3)
    assert set(result.keys()) == {0, 1, 2}
    # class 1: pred has 2 voxels (idx1,2), target has 1 voxel (idx1) -> intersection 1
    # dice = 2*1/(2+1) = 0.667
    assert abs(result[1] - (2 / 3)) < 1e-2

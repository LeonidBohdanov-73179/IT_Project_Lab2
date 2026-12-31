import numpy as np
import pytest

from app.preprocessing import HIGH, LOW, normalize, softmax, validate


def test_normalize_range_and_type():
    x = normalize(np.array([[0, 255]], dtype=np.uint8))
    assert x.dtype == np.float32
    assert x[0, 0] == pytest.approx(LOW)
    assert x[0, 1] == pytest.approx(HIGH)


def test_validate_ok():
    assert validate(np.zeros((28, 28)).tolist()).shape == (28, 28)


@pytest.mark.parametrize("bad, message", [
    (np.zeros((27, 28)).tolist(), "shape"),
    (np.full((28, 28), 255).tolist(), "normalized"),
    (np.full((28, 28), np.nan).tolist(), "NaN"),
    ([[1, 2], [3]], "28x28"),
])
def test_validate_rejects(bad, message):
    with pytest.raises(ValueError, match=message):
        validate(bad)


def test_softmax_sums_to_one():
    p = softmax(np.array([[1000.0, 1001.0, 999.0]]))
    assert p.sum() == pytest.approx(1.0)
    assert p.argmax() == 1

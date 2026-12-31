"""Input schema and preprocessing. The service expects a 28x28 grayscale image, float32, already normalized
with the Fashion-MNIST train statistics (same constants as lab07/src/common.py)."""
import numpy as np

MEAN, STD = 0.2860, 0.3530
SHAPE = (28, 28)
LOW, HIGH = (0 - MEAN) / STD, (1 - MEAN) / STD  # normalized values of black and white pixels
TOL = 1e-3


def normalize(pixels):
    """uint8 pixels 0..255 -> normalized float32 (used by clients and tests)."""
    return ((np.asarray(pixels, dtype=np.float32) / 255 - MEAN) / STD).astype(np.float32)


def validate(image):
    """Return the image as a float32 array or raise ValueError with a readable message."""
    try:
        x = np.array(image, dtype=np.float32)
    except (TypeError, ValueError):
        raise ValueError("image must be a 28x28 list of numbers")
    if x.shape != SHAPE:
        raise ValueError(f"image must have shape 28x28, got {'x'.join(map(str, x.shape)) or 'a single value'}")
    if not np.isfinite(x).all():
        raise ValueError("image contains NaN or infinite values")
    if x.min() < LOW - TOL or x.max() > HIGH + TOL:
        raise ValueError(f"values must be normalized and lie in [{LOW:.3f}, {HIGH:.3f}], "
                         f"got [{x.min():.3f}, {x.max():.3f}]")
    return x


def softmax(z):
    e = np.exp(z - z.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)

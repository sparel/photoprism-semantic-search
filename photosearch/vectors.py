"""Embedding validation shared by the worker and the search app."""
import math


class InvalidVector(ValueError):
    pass


def is_valid_vector(value, dimension):
    """A list of `dimension` finite numbers (not booleans) with a nonzero norm."""
    return (isinstance(value, list) and len(value) == dimension and
            all(isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) for x in value) and
            any(x != 0 for x in value))


def normalized(value, dimension):
    """Validate and L2-normalize, or raise InvalidVector with a safe message."""
    if not isinstance(value, list) or len(value) != dimension:
        raise InvalidVector('Embedding dimension mismatch; check the configured model.')
    if not is_valid_vector(value, dimension):
        raise InvalidVector('Embedding service returned an invalid vector.')
    norm = math.sqrt(sum(float(x) * float(x) for x in value))
    if not math.isfinite(norm) or norm == 0:
        raise InvalidVector('Embedding service returned an invalid vector.')
    return [float(x) / norm for x in value]

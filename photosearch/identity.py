"""Stable Qdrant point IDs derived from PhotoPrism photo UIDs.

One photo is one point. Re-running any stage lands on the same point, so a
missing vector can be added without touching the other one.
"""
import hashlib
import json
import uuid


def point_id(uid):
    if not isinstance(uid, str) or not uid:
        raise ValueError('A nonempty PhotoPrism UID is required.')
    # Use the UID exactly as PhotoPrism returns it: no stripping or case folding.
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f'photoprism:{uid}'))


def point_id_matches(uid, value):
    try:
        return str(uuid.UUID(str(value))) == point_id(uid)
    except ValueError:
        return False


def digest(value):
    """Deterministic fingerprint of JSON-serializable stage inputs."""
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode()).hexdigest()

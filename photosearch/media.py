"""Confined image selection. Never converts, writes or scans directories."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path, PurePosixPath
import re
import subprocess

MAX_IMAGE_BYTES = 20 * 1024 * 1024
JPEG_TYPES = ('jpg', 'jpeg')


class MediaError(RuntimeError):
    pass


@dataclass(frozen=True)
class SelectedImage:
    path: Path
    root: str   # 'sidecar' or 'originals'
    name: str   # path relative to that root, forward slashes
    file_hash: str  # PhotoPrism's file hash, or sha256 of the bytes as fallback


def safe_relative(name):
    """Return a normalized relative POSIX path, or None for anything unsafe."""
    if not isinstance(name, str) or not name or len(name) > 2000 or '\x00' in name:
        return None
    name = name.replace('\\', '/')
    if name.startswith('/') or re.match(r'^[A-Za-z]:', name) or '..' in PurePosixPath(name).parts:
        return None
    return name


def confine(root, relative):
    """Resolve `relative` under `root`, following symlinks; None if it escapes."""
    relative = safe_relative(relative)
    if relative is None:
        return None
    try:
        root = Path(root).resolve()
        path = (root / relative).resolve()
        path.relative_to(root)
        return path
    except (ValueError, OSError, RuntimeError):
        return None


def roots(settings):
    # PhotoPrism marks generated sidecars with Root "sidecar" and originals with "/".
    return {'sidecar': ('sidecar', settings.sidecar_root),
            '/': ('originals', settings.originals_root),
            'originals': ('originals', settings.originals_root)}


def select_embedding_jpeg(settings, files):
    """First existing declared JPEG: sidecars before originals, API order within each group."""
    known = roots(settings)
    candidates = []
    for entry in files or []:
        if not isinstance(entry, dict):
            continue
        marker, name = entry.get('Root'), entry.get('Name')
        if marker not in known or str(entry.get('FileType') or '').lower() not in JPEG_TYPES:
            continue
        relative = safe_relative(name)
        if relative is None:
            continue
        candidates.append((known[marker], relative, str(entry.get('Hash') or '')))
    candidates.sort(key=lambda item: item[0][0] != 'sidecar')  # stable sort keeps API order
    for (label, root), relative, file_hash in candidates:
        path = confine(root, relative)
        if path is not None and path.is_file():
            return SelectedImage(path, label, relative, file_hash or sha256_file(path))
    return None


def sha256_file(path):
    with Path(path).open('rb') as handle:
        return 'sha256:' + hashlib.file_digest(handle, 'sha256').hexdigest()


def read_jpeg(path):
    """Read bytes for embedding; refuse oversized files and files changing underneath."""
    before = path.stat()
    if before.st_size > MAX_IMAGE_BYTES:
        raise MediaError('Selected JPEG exceeds the 20 MiB limit.')
    data = path.read_bytes()
    after = path.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise MediaError('JPEG changed while reading; retry after indexing settles.')
    if not data.startswith(b'\xff\xd8\xff'):
        raise MediaError('Selected file is not a JPEG.')
    return data


def check_mount(settings):
    """Refuse to run against an empty or wrong mount: an unmounted NFS share looks like an empty folder."""
    root = Path(settings.originals_root)
    try:
        populated = root.is_dir() and any(root.iterdir())
    except OSError:
        populated = False
    if not populated:
        raise MediaError('Originals root is missing or empty; is the NAS mounted?')
    if settings.expected_mount_source:
        try:
            result = subprocess.run(['findmnt', '-rn', '-T', str(root), '-o', 'SOURCE,OPTIONS'],
                                    capture_output=True, text=True, check=True, timeout=10)
            source, options = result.stdout.strip().split(None, 1)
        except (OSError, ValueError, subprocess.SubprocessError):
            raise MediaError('Cannot verify the originals mount with findmnt.') from None
        if source.split('[')[0] != settings.expected_mount_source or 'ro' not in options.split(','):
            raise MediaError('Originals root is not the expected read-only mount.')
    if not Path(settings.sidecar_root).is_dir():
        raise MediaError('Sidecar root is unavailable.')

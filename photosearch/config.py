"""Settings from environment variables. Secrets can also come from *_FILE paths."""
from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path

VISUAL_DIM = 768     # google/siglip-base-patch16-512, image and text towers
CAPTION_DIM = 1024   # BAAI/bge-m3 dense embedding
SOURCE = 'photoprism'  # payload.source of every real photo point


def load_env_file(path):
    """Minimal KEY=VALUE loader. Existing environment variables win."""
    path = Path(path)
    if not path.is_file():
        return
    for line in path.read_text(encoding='utf-8').splitlines():
        line = line.strip()
        if not line or line.startswith('#') or '=' not in line:
            continue
        key, value = line.split('=', 1)
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in '"\'':
            value = value[1:-1]
        os.environ.setdefault(key.strip(), value)


def _secret(name):
    value = os.getenv(name, '').strip()
    if value:
        return value
    path = os.getenv(name + '_FILE', '').strip()
    return Path(path).read_text(encoding='utf-8').strip() if path else ''


def _csv(name, default):
    return tuple(part.strip() for part in os.getenv(name, default).split(',') if part.strip())


@dataclass(frozen=True)
class Settings:
    # PhotoPrism (read API; native vision/index only through `docker exec`)
    photoprism_url: str = 'http://localhost:2342'
    photoprism_public_url: str = 'http://localhost:2342'
    photoprism_token: str = ''
    photoprism_container: str = ''  # empty: skip native caption/labels/index stages
    photo_query: str = ''
    photo_page_size: int = 500
    originals_root: Path = Path('/photos/originals')
    sidecar_root: Path = Path('/photos/sidecar')
    expected_mount_source: str = ''  # e.g. nas.local:/Photos; empty: only check non-empty dir
    # Qdrant
    qdrant_url: str = 'http://localhost:6333'
    qdrant_key: str = ''
    collection: str = 'photoprism_photos'
    # Embedding services
    siglip_url: str = 'http://localhost:8083'
    embeddings_url: str = 'http://localhost:8082/v1'
    embeddings_model: str = 'BAAI/bge-m3'
    embeddings_key: str = ''
    # Logical revisions: bump one deliberately to regenerate that stage.
    visual_revision: str = 'siglip-base-patch16-512/v1'
    caption_revision: str = 'bge-m3/v1'
    labels_revision: str = 'labels/v1'
    state_dir: Path = Path('state')
    timeout: float = 120
    vision_timeout: float = 1800
    # Search web app access boundary
    allowed_networks: tuple[str, ...] = ('127.0.0.0/8', '::1/128')
    allowed_hosts: tuple[str, ...] = ('localhost', '127.0.0.1')

    @classmethod
    def from_env(cls):
        d = cls()
        photoprism_url = os.getenv('PHOTOPRISM_URL', d.photoprism_url).rstrip('/')
        return cls(
            photoprism_url=photoprism_url,
            photoprism_public_url=os.getenv('PHOTOPRISM_PUBLIC_URL', photoprism_url).rstrip('/'),
            photoprism_token=_secret('PHOTOPRISM_TOKEN'),
            photoprism_container=os.getenv('PHOTOPRISM_CONTAINER', '').strip(),
            photo_query=os.getenv('PHOTO_QUERY', ''),
            photo_page_size=int(os.getenv('PHOTO_PAGE_SIZE', d.photo_page_size)),
            originals_root=Path(os.getenv('ORIGINALS_ROOT', str(d.originals_root))),
            sidecar_root=Path(os.getenv('SIDECAR_ROOT', str(d.sidecar_root))),
            expected_mount_source=os.getenv('EXPECTED_MOUNT_SOURCE', '').strip(),
            qdrant_url=os.getenv('QDRANT_URL', d.qdrant_url).rstrip('/'),
            qdrant_key=_secret('QDRANT_API_KEY'),
            collection=os.getenv('QDRANT_COLLECTION', d.collection),
            siglip_url=os.getenv('SIGLIP_URL', d.siglip_url).rstrip('/'),
            embeddings_url=os.getenv('EMBEDDINGS_URL', d.embeddings_url).rstrip('/'),
            embeddings_model=os.getenv('EMBEDDINGS_MODEL', d.embeddings_model),
            embeddings_key=_secret('EMBEDDINGS_API_KEY'),
            visual_revision=os.getenv('VISUAL_REVISION', d.visual_revision),
            caption_revision=os.getenv('CAPTION_REVISION', d.caption_revision),
            labels_revision=os.getenv('LABELS_REVISION', d.labels_revision),
            state_dir=Path(os.getenv('STATE_DIR', str(d.state_dir))),
            timeout=float(os.getenv('UPSTREAM_TIMEOUT', d.timeout)),
            vision_timeout=float(os.getenv('VISION_TIMEOUT', d.vision_timeout)),
            allowed_networks=_csv('ALLOWED_NETWORKS', ','.join(d.allowed_networks)),
            allowed_hosts=_csv('ALLOWED_HOSTS', ','.join(d.allowed_hosts)),
        )

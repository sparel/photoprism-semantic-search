from dataclasses import replace
from io import BytesIO

from PIL import Image
import pytest

from photosearch.config import Settings


def jpeg_bytes(size=(1600, 1200), color=(40, 120, 80), exif=None):
    output = BytesIO()
    image = Image.new('RGB', size, color)
    kwargs = {'exif': exif} if exif is not None else {}
    image.save(output, 'JPEG', **kwargs)
    return output.getvalue()


@pytest.fixture
def library(tmp_path):
    sidecar, originals = tmp_path / 'sidecar', tmp_path / 'originals'
    sidecar.mkdir()
    originals.mkdir()
    settings = replace(Settings(), sidecar_root=sidecar, originals_root=originals, state_dir=tmp_path / 'state')
    return settings

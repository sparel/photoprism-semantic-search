from io import BytesIO
import os

from PIL import Image
import pytest

from photosearch.media import select_embedding_jpeg
from photosearch.web.app import image_candidates, parse_point_id, render_thumbnail
from conftest import jpeg_bytes


@pytest.mark.parametrize('payload', [
    {'image': {'root': 'originals', 'name': '/etc/passwd'}},
    {'image': {'root': 'originals', 'name': '../outside.jpg'}},
    {'image': {'root': 'originals', 'name': '..\\outside.jpg'}},
    {'image': {'root': 'originals', 'name': 'C:/Windows/win.ini'}},
    {'image': {'root': 'originals', 'name': 'Trip/a\x00.jpg'}},
    {'image': {'root': '/', 'name': 'Trip/a.jpg'}},           # unknown root marker
    {'folder': '../..', 'filename': 'secret.jpg'},
    {'folder': 'Trip', 'filename': '../../secret.jpg'},
    {'filename': '/etc/shadow'},
])
def test_unsafe_payload_paths_are_rejected(library, payload):
    assert image_candidates(library, payload) == []


def test_candidates_stay_inside_roots(library):
    paths = image_candidates(library, {'image': {'root': 'sidecar', 'name': 'Trip/IMG_1.HEIC.jpg'},
                                       'folder': 'Trip', 'filename': 'IMG_1.HEIC.jpg'})
    assert paths[0] == (library.sidecar_root / 'Trip/IMG_1.HEIC.jpg').resolve()
    assert all(p.is_relative_to(library.sidecar_root.resolve()) or
               p.is_relative_to(library.originals_root.resolve()) for p in paths)


def test_non_jpeg_extensions_are_not_candidates(library):
    assert image_candidates(library, {'image': {'root': 'originals', 'name': 'Trip/raw.CR2'}}) == []


def test_symlink_escape_is_rejected(library, tmp_path):
    outside = tmp_path / 'outside'
    outside.mkdir()
    (outside / 'secret.jpg').write_bytes(jpeg_bytes())
    try:
        os.symlink(outside, library.originals_root / 'escape', target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip('symlinks not permitted here (run the Docker test target)')
    assert image_candidates(library, {'image': {'root': 'originals', 'name': 'escape/secret.jpg'}}) == []
    assert render_thumbnail(library, {'image': {'root': 'originals', 'name': 'escape/secret.jpg'}}) is None


def test_thumbnail_is_resized_and_exif_free(library):
    exif = Image.Exif()
    exif[0x010F] = 'CameraMaker'  # Make
    (library.originals_root / 'Trip').mkdir()
    (library.originals_root / 'Trip/IMG_1.jpg').write_bytes(jpeg_bytes((2400, 1600), exif=exif.tobytes()))
    data = render_thumbnail(library, {'folder': 'Trip', 'filename': 'IMG_1.jpg'})
    with Image.open(BytesIO(data)) as thumb:
        assert thumb.format == 'JPEG'
        assert max(thumb.size) <= 640
        assert not thumb.getexif()


def test_file_named_jpg_that_is_not_a_jpeg_is_refused(library):
    output = BytesIO()
    Image.new('RGB', (10, 10)).save(output, 'PNG')
    (library.originals_root / 'fake.jpg').write_bytes(output.getvalue())
    assert render_thumbnail(library, {'filename': 'fake.jpg'}) is None


def test_missing_file_gives_none(library):
    assert render_thumbnail(library, {'folder': 'Trip', 'filename': 'gone.jpg'}) is None


@pytest.mark.parametrize('value', ['../etc/passwd', 'abc', '1; DROP', '99999999999999999999999'])
def test_thumbnail_ids_must_be_point_ids(value):
    from fastapi import HTTPException
    with pytest.raises(HTTPException):
        parse_point_id(value)


def test_point_id_forms_accepted():
    assert parse_point_id('42') == 42
    assert parse_point_id('6BA7B811-9DAD-11D1-80B4-00C04FD430C8') == '6ba7b811-9dad-11d1-80b4-00c04fd430c8'


def test_embedding_jpeg_prefers_sidecar_and_keeps_api_order(library):
    (library.originals_root / 'Trip').mkdir()
    (library.sidecar_root / 'Trip').mkdir()
    (library.originals_root / 'Trip/IMG_1.jpg').write_bytes(jpeg_bytes())
    (library.sidecar_root / 'Trip/IMG_1.HEIC.jpg').write_bytes(jpeg_bytes())
    files = [
        {'Root': '/', 'Name': 'Trip/IMG_1.HEIC', 'FileType': 'heic', 'Hash': 'h0'},
        {'Root': '/', 'Name': 'Trip/IMG_1.jpg', 'FileType': 'jpg', 'Hash': 'h1'},
        {'Root': 'sidecar', 'Name': 'Trip/missing.jpg', 'FileType': 'jpg', 'Hash': 'h2'},
        {'Root': 'sidecar', 'Name': 'Trip/IMG_1.HEIC.jpg', 'FileType': 'jpg', 'Hash': 'h3'},
        {'Root': 'sidecar', 'Name': '../../evil.jpg', 'FileType': 'jpg', 'Hash': 'h4'},
    ]
    selected = select_embedding_jpeg(library, files)
    assert (selected.root, selected.name, selected.file_hash) == ('sidecar', 'Trip/IMG_1.HEIC.jpg', 'h3')
    selected = select_embedding_jpeg(library, files[:2])
    assert (selected.root, selected.name) == ('originals', 'Trip/IMG_1.jpg')
    assert select_embedding_jpeg(library, files[:1]) is None

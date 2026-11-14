# Index contract

Everything that writes to or reads from the Qdrant collection agrees on these
rules. Changing any of them means a new collection or a deliberate migration.

## Collection

| Item | Value |
| --- | --- |
| Collection | `photoprism_photos` (configurable: `QDRANT_COLLECTION`) |
| Named vector `visual` | 768 values, Cosine. SigLIP `google/siglip-base-patch16-512`, image tower for photos, text tower for queries |
| Named vector `caption` | 1024 values, Cosine. BGE-M3 dense embedding of the PhotoPrism caption, same model for queries |
| Payload index | `source` (keyword) |
| Photo scope | `payload.source == "photoprism"`; every search and count filters on it |

`python -m photosearch init-collection` creates exactly this, and refuses to
touch an existing collection with a different schema. The equivalent request:

```bash
curl -X PUT http://localhost:6333/collections/photoprism_photos \
  -H 'Content-Type: application/json' \
  -d '{"vectors": {"visual":  {"size": 768,  "distance": "Cosine"},
                   "caption": {"size": 1024, "distance": "Cosine"}}}'
```

The two vectors live in unrelated embedding spaces. A query is always embedded
with the model that matches the vector it searches, and their scores are never
compared or averaged (see *Hybrid ranking*).

## Point identity

One photo is one point. The point ID is derived from PhotoPrism's photo UID:

```python
point_id = str(uuid.uuid5(uuid.NAMESPACE_URL, f"photoprism:{uid}"))
```

- The UID is used exactly as PhotoPrism returns it: no trimming, no case folding.
- `payload.uid` stores the UID; the worker refuses to write if a point's
  payload UID or source does not match its ID (identity conflict).
- Because the ID is deterministic, any stage can run again and land on the same
  point: adding a missing visual vector leaves the caption vector alone, and a
  label change only touches the payload.

## Writes

- A new point is created with `PUT /points` (upsert) carrying one named vector
  and the payload. Only one worker may run at a time (file lock in `state/`),
  because upsert has no create-if-absent.
- An existing point gets vectors through `PUT /points/vectors`, which replaces
  only the named vector it sends.
- Payload updates use `POST /points/payload`, which merges keys and keeps
  unknown existing keys.
- All writes use `?wait=true` and must be acknowledged as `completed`.
- Nothing is deleted automatically, not even when a NAS folder looks empty.

## Embedding inputs

| Vector | Input |
| --- | --- |
| `visual` | The selected JPEG's bytes, unchanged, as multipart field `file` (`image/jpeg`) to SigLIP `/embed/image`. Files above 20 MiB are skipped. The service owns decoding, EXIF orientation and preprocessing. |
| `caption` | `Caption.strip()` from PhotoPrism (`Description` on older versions), sent as `input` to an OpenAI-compatible `/embeddings`. No prefix, title or labels are added. |

JPEG selection: from the photo's `Files` list, entries with `FileType` jpg/jpeg;
generated sidecars (`Root: "sidecar"`) before originals (`Root: "/"`), PhotoPrism's
order within each group, first file that exists. HEIC/RAW originals are covered
through their sidecar JPEG. Paths are resolved and confined to the configured
root; `..`, absolute paths and symlinks leaving the root are rejected.

## Payload

| Key | Content |
| --- | --- |
| `source` | `"photoprism"` |
| `uid` | PhotoPrism photo UID |
| `title`, `caption` | as in PhotoPrism; `caption` is only updated once its vector has been written |
| `folder` | PhotoPrism `Path` (relative folder) |
| `filename` | base name of the embedded JPEG |
| `image` | `{"root": "sidecar" or "originals", "name": "relative/path.jpg"}` used for thumbnails |
| `labels` | accepted labels: `name`, `source`, `confidence` (0-100), `topicality` |

The search app returns only an allowlist of these fields to the browser and
never a filesystem path.

## Stage fingerprints (resumability)

The worker's SQLite manifest stores one row per photo and stage with a
fingerprint of the input:

| Stage | Fingerprint |
| --- | --- |
| `visual` | PhotoPrism file hash of the selected JPEG + `VISUAL_REVISION` |
| `caption-vector` | caption text + `CAPTION_REVISION` |
| `labels` | file hash + `LABELS_REVISION` |
| `payload` | the desired payload |

An unchanged fingerprint with a valid stored vector is skipped. A vector that
was generated but not yet written is cached in the manifest, so an interrupted
run never pays for the same inference twice. Bump a revision in `.env` to
regenerate one stage deliberately. When the manifest is new but valid vectors
already exist, they are adopted rather than regenerated.

## Hybrid ranking

Visual and caption searches run concurrently, each fetching
`max(60, 3 × limit)` candidates. Reciprocal rank fusion adds `1 / (60 + rank)`
(rank starting at 1) for each list a photo appears in; a photo missing from one
list gets nothing from it. Cosine scores from two different models are on
different scales and are shown per mode for information only. If either side
fails, hybrid search returns an explicit error instead of quietly falling back
to one mode. Scores are similarities, not probabilities.

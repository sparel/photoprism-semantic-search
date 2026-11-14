# Caption-derived label cleanup (documented, not shipped)

> **This is documentation, not a script.** It edits PhotoPrism's database
> directly, and table layout and behaviour change between releases. It was
> worked out against PhotoPrism build `261007-65faaae5d` on MariaDB. Read the
> source for *your* version before doing anything similar, and take a backup.

## The problem

When PhotoPrism has a caption, it also derives labels from the caption's
*words*, independently of the vision model's labels. These rows have
`label_src = 'caption'`. With long, descriptive AI captions this floods the
label list: in one library of about 6,500 photos it produced 16,289
caption-derived label assignments on 4,339 photos, mostly noise.

There is no switch to turn this off in that version; see the upstream request
[photoprism/photoprism#5513](https://github.com/photoprism/photoprism/issues/5513).

A second detail matters: when the image model later reports a label the
caption had already produced, PhotoPrism may update the *scores*
(topicality/NSFW) of the existing association without changing its source.
A row with source `caption` can therefore still be model-confirmed. Source
alone is not enough to decide.

## What to remove

Delete an association from `photos_labels` only if **all** of these hold:

- `label_src` is exactly `caption`;
- `uncertainty < 100` (100 means the user rejected the label; keep those rows);
- `topicality` and `nsfw` are both 0 or NULL (no score from an image model);
- the photo is in the scope you intend to clean.

Everything else stays: manual and batch labels, model labels, rejected labels,
caption rows carrying model scores, and the shared label definitions in
`labels` (even when their count drops to zero).

## Procedure outline

1. **Wait until PhotoPrism is idle**: no indexing, vision runs or metadata edits.
2. **Back up**: `docker exec <photoprism> photoprism backup -i` (database) and a
   Qdrant snapshot.
3. **Dry run**: count the candidates first and keep the selected rows.

   ```sql
   SELECT pl.photo_id, pl.label_id
   FROM photos_labels pl
   WHERE pl.label_src = BINARY 'caption' AND pl.uncertainty < 100
     AND COALESCE(pl.topicality, 0) = 0 AND COALESCE(pl.nsfw, 0) = 0;
   ```

4. **Stop the PhotoPrism container** (not the database). PhotoPrism caches
   photo labels in memory; editing under a running server is unsafe.
5. **Delete in one transaction**, check the affected row count against the dry
   run, then recompute `labels.photo_count` the way your version computes it
   (in the tested build: distinct visible, non-private, non-deleted photos per
   label, including category parents). `ROLLBACK` if anything differs.
6. **Start PhotoPrism again** and spot-check a few photos in the UI.
7. **Re-sync Qdrant payloads**: run `python -m photosearch enrich --apply
   --stages payload`. Only `labels` changes; vectors are untouched.

Repeat after anything that can recreate caption labels: indexing, new
captions, caption edits. In the original setup this ran as the last step of
the nightly job, behind the same lock as the rest.

## Why it is not automated here

- It is version specific: column names, the label-count rule and caching
  behaviour have to be re-checked for every PhotoPrism upgrade.
- A wrong predicate silently deletes data that cannot be regenerated, such as
  rejections a user made by hand.
- The safe implementation needs a full set of guards (row-count checks,
  fingerprints of tables that must not change, a removed-row snapshot for
  restore) that is longer than everything else in this repository.

Source references for the tested build:
[photo_caption.go](https://github.com/photoprism/photoprism/blob/65faaae5d/internal/entity/photo_caption.go),
[photo_label.go](https://github.com/photoprism/photoprism/blob/65faaae5d/internal/entity/photo_label.go),
[label_cache.go](https://github.com/photoprism/photoprism/blob/65faaae5d/internal/entity/label_cache.go).

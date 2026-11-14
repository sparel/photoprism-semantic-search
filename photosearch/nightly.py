"""Nightly run: verify mount, back up, let PhotoPrism discover new files, then enrich.

The caption-label cleanup described in docs/caption-label-cleanup.md is
deliberately NOT part of this job. It edits PhotoPrism's database directly and
depends on the exact PhotoPrism version.
"""
from __future__ import annotations

from .media import check_mount
from .state import utc_now, worker_lock


def run_nightly(settings, worker, qdrant, native, *, apply=False, skip_index=False, limit=10000, log=print):
    report = {'started_at': utc_now(), 'mode': 'apply' if apply else 'plan', 'steps': []}
    with worker_lock(settings.state_dir / 'worker.lock'):
        check_mount(settings)
        report['steps'].append('mount-verified')
        if apply:
            qdrant.snapshot()
            report['steps'].append('qdrant-snapshot')
            if native.enabled:
                native.backup_database()
                report['steps'].append('photoprism-database-backup')
                if not skip_index:
                    log('Running PhotoPrism index (normal discovery, no rescan)...')
                    native.index()
                    report['steps'].append('photoprism-index')
        report['worker'] = worker.run(apply=apply, limit=limit)
        report['steps'].append('enrichment')
    report['finished_at'] = utc_now()
    return report

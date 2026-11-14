"""Command line: python -m photosearch <command> [--apply] ..."""
from __future__ import annotations

import argparse
import json
import sys

from .clients import Embedder, Http, NativePhotoPrism, PhotoPrism, Qdrant, ServiceError
from .config import Settings, load_env_file
from .media import MediaError
from .nightly import run_nightly
from .state import LockError
from .worker import STAGES, Worker


def main(argv=None):
    parser = argparse.ArgumentParser(prog='photosearch', description=__doc__)
    parser.add_argument('--env-file', default='.env', help='KEY=VALUE file to load (default: .env)')
    sub = parser.add_subparsers(dest='command', required=True)
    sub.add_parser('init-collection', help='create the Qdrant collection if missing, else validate it')
    sub.add_parser('status', help='show collection schema and photo point count')
    enrich = sub.add_parser('enrich', help='run the enrichment worker (plan unless --apply)')
    enrich.add_argument('--apply', action='store_true', help='call models and write to Qdrant/PhotoPrism')
    enrich.add_argument('--limit', type=int, default=10000, help='max photos with work in this run')
    enrich.add_argument('--uid', action='append', default=[], help='restrict to this photo UID (repeatable)')
    enrich.add_argument('--stages', default=','.join(STAGES), help='comma-separated subset of ' + ','.join(STAGES))
    nightly = sub.add_parser('nightly', help='mount check, backups, PhotoPrism index, enrichment')
    nightly.add_argument('--apply', action='store_true')
    nightly.add_argument('--skip-index', action='store_true', help='do not run native PhotoPrism indexing')
    nightly.add_argument('--limit', type=int, default=10000)
    args = parser.parse_args(argv)

    load_env_file(args.env_file)
    settings = Settings.from_env()
    http = Http(settings.timeout)
    qdrant = Qdrant(settings, http)
    try:
        if args.command == 'init-collection':
            if qdrant.exists():
                problems = qdrant.schema_problems()
                if problems:
                    # Never recreate an existing collection automatically.
                    raise ServiceError('Existing collection has a different schema: ' + '; '.join(problems))
                print(f'Collection {settings.collection} exists with the expected schema.')
            else:
                qdrant.create_collection()
                print(f'Created collection {settings.collection} (visual 768 + caption 1024, Cosine).')
            return 0
        if args.command == 'status':
            problems = qdrant.schema_problems()
            print(json.dumps({'collection': settings.collection, 'schema_ok': not problems,
                              'problems': problems, 'photos': qdrant.count()}, indent=2))
            return 0 if not problems else 1
        native = NativePhotoPrism(settings)
        worker = Worker(settings, PhotoPrism(settings, http), qdrant, Embedder(settings, http), native)
        if args.command == 'enrich':
            stages = tuple(s.strip() for s in args.stages.split(',') if s.strip())
            report = worker.run(apply=args.apply, limit=args.limit, uids=args.uid, stages=stages)
        else:
            report = run_nightly(settings, worker, qdrant, native, apply=args.apply,
                                 skip_index=args.skip_index, limit=args.limit)
        print(json.dumps(report, indent=2))
        return 0
    except (ServiceError, MediaError, LockError, ValueError) as error:
        print(f'error: {error}', file=sys.stderr)
        return 2
    finally:
        http.close()


if __name__ == '__main__':
    sys.exit(main())

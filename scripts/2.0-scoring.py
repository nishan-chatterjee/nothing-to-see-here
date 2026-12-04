#!/usr/bin/env python
"""Summarize verified SensDoc results or run evaluation through the validation freeze."""

import argparse
import json
import os
from pathlib import Path
import sys

from sensdoc.data import BASELINE, DEFAULT_MANIFEST, ROOT, SMOKE, read_json, write_json
from sensdoc.publication import (compact_smoke, export_summaries, fixed_catalogue_coverage,
                                 historical_artifact_paths, update_readme)
from sensdoc.scoring import grouped_scores, paired_comparisons, references, results_by_run, validate_manifest


def main():
    if len(sys.argv) > 1 and sys.argv[1] == 'evaluate':
        os.execvp('bash', ['bash', str(ROOT/'slurm/2.1-training-encoders.sh'), *sys.argv[2:], '--phase', 'evaluate'])
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('operation', nargs='?', default='status',
                        choices=('status', 'results', 'references', 'evaluate'),
                        help='For evaluation options, run evaluate --help')
    parser.add_argument('--root', type=Path, default=BASELINE, help='Root of the verified experiment artifacts')
    parser.add_argument('--manifest', type=Path, help='Defaults to the selected root’s experiment manifest')
    parser.add_argument('--paired', action='store_true', help='Include paired family-bootstrap comparisons in results')
    parser.add_argument('--catalogue', choices=('semantic', 'core', 'full'),
                        help='Include coverage and available scores for a clean extension suite')
    parser.add_argument('--export-summary', action='store_true', help='Write aggregate test and validation publication JSON')
    parser.add_argument('--update-readme', action='store_true', help='Export and refresh the marked README results section')
    parser.add_argument('--export-smoke', action='store_true', help='Write public-safe summaries of the latest smoke suite')
    parser.add_argument('--smoke-root', type=Path, help='Verified smoke run directory for --export-smoke')
    args = parser.parse_args()
    if args.update_readme and (args.root.resolve() != BASELINE or args.manifest is not None):
        parser.error('README updates require the canonical experiment matrix')
    if args.operation == 'references' and (args.export_summary or args.update_readme):
        parser.error('Result exports require the experiment matrix')
    if args.catalogue and (args.operation == 'references' or args.manifest):
        parser.error('Catalogue coverage uses the historical manifest from the selected root')
    if args.paired and args.operation != 'results':
        parser.error('--paired requires results')
    if args.smoke_root and not args.export_smoke:
        parser.error('--smoke-root requires --export-smoke')
    if args.export_smoke:
        smoke, measured = compact_smoke(args.smoke_root or SMOKE)
        write_json(SMOKE / 'publication-smoke.json', smoke, compact=True)
        write_json(SMOKE / 'publication-benchmark.json', measured, compact=True)
    if args.operation == 'references':
        paper, historical = references(args.root)
        report = {'published': paper, 'historical': historical}
    else:
        manifest = read_json(args.manifest or (DEFAULT_MANIFEST if args.root == BASELINE
                                               else args.root / DEFAULT_MANIFEST.name))
        validate_manifest(manifest)
        if args.manifest is None and (args.root/'manifest-history/canonical-baseline-v1.json').is_file():
            historical_artifact_paths(args.root)
        results, histories, plan = results_by_run(args.root, manifest)
        report = {'expected_runs': len(manifest['jobs']),
                  'completed_training': len(histories),
                  'completed_evaluation': len({row['run_id'] for row in results}),
                  'frozen_protocols': sorted(plan['validation_selections']) if plan else []}
        if args.catalogue:
            report['clean_extension'] = fixed_catalogue_coverage(args.root, args.catalogue)
        if args.export_summary or args.update_readme:
            summaries, _ = export_summaries(args.root, manifest, results, histories, plan)
            if args.update_readme:
                update_readme(ROOT / 'README.md', summaries)
        if args.operation == 'results':
            report['scores'] = [{'protocol': p, 'configuration': c, 'track': t, 'seeds': n, 'summary': values}
                                for (p, c, t), (n, values) in sorted(grouped_scores(results).items())]
            if args.paired:
                report['paired_family_bootstrap'] = paired_comparisons(results)
    print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == '__main__':
    raise SystemExit(main())

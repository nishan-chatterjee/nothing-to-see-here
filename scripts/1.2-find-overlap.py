#!/usr/bin/env python
"""Compare all supplied SensDoc pairs and report tentative cleaning outcomes."""
import argparse
from pathlib import Path

from sensdoc.data import DATA, freeze_partitions, run_overlap


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, default=DATA)
    parser.add_argument('--freeze', action='store_true', help='Materialise the recorded approved policy')
    args = parser.parse_args()
    report = run_overlap(args.data_root)
    for comparison, counts in report['coverage'].items():
        print(f"{comparison}: {counts['possible_pairs']:,} possible, "
              f"{counts['exported_pairs']:,} reported")
    print(args.data_root / 'audit/overlap.json')
    if args.freeze:
        result = freeze_partitions(report, args.data_root)
        print('Frozen clean fit/validation/test:', result['approval']['clean_partition_sizes'])


if __name__ == '__main__':
    main()

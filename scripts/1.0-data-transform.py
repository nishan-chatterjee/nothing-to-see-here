#!/usr/bin/env python
"""Convert the supplied SensDoc text files to lossless JSON records."""
import argparse
from pathlib import Path

from sensdoc.data import DATA, transform_release


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, default=DATA)
    for split, counts in transform_release(parser.parse_args().data_root).items():
        print(split, ', '.join(f'{name}={value:,}' for name, value in counts.items()))


if __name__ == '__main__':
    main()

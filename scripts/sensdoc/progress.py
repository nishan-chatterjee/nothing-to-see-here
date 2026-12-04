"""Display the encoder launcher's progress in a terminal."""
import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import re
import shutil
import sys
import time

from .data import BASELINE, MODELS, SMOKE

STAGES = {
    'starting': 'Starting', 'loading': 'Loading model', 'train': 'Training',
    'validation': 'Validating', 'checkpoint': 'Saving checkpoint',
    'evaluate': 'Evaluating', 'complete': 'Finishing',
}
CONTEXT_LABELS = {
    'doc-structure-chunks': 'Structure chunks', 'semantic-chunks': 'Semantic chunks',
    'llm-chunks': 'LLM chunks', 'full-context': 'Full context', 'truncated': 'Truncated',
}


def duration(seconds):
    if seconds is None:
        return 'unknown'
    minutes, seconds = divmod(int(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    return f'{hours}h {minutes:02}m' if hours else f'{minutes}m {seconds:02}s'


def worker_line(gpu, worker):
    parts = worker['relative_path'].split('/')
    if parts[0] == 'folds':
        protocol, model, context, *rest = parts[1:]
    else:
        protocol, model, context, *rest = parts
    run = rest[-1]
    encoder = MODELS[model][2]
    seed = re.search(r'-seed-(\d+)-', run)
    stage = worker.get('stage', 'starting')
    detail = STAGES.get(stage, stage.capitalize())
    if 'epoch' in worker:
        epoch = worker['epoch']
        detail += f' | epoch {epoch}/{worker["epochs"]}' if 'epochs' in worker else f' | epoch {epoch}'
    if 'step' in worker and 'steps' in worker:
        detail += f' | batch {worker["step"]}/{worker["steps"]}'
    identity = f'{protocol.title()} / {encoder} / {CONTEXT_LABELS.get(context, context)}'
    if len(rest) == 2:
        identity += ' / '+rest[0].split('--')[0]
    if seed:
        identity += f' / seed {seed[1]}'
    return (
        f'  GPU {gpu:<3} {identity}',
        f'          {detail}  ({duration(worker["elapsed_seconds"])})',
    )


def progress_lines(snapshot, title):
    if snapshot is None:
        return [title, '', 'Waiting for the first progress snapshot…']
    phase = {'train': 'Training', 'evaluate': 'Evaluation'}.get(snapshot['phase'], snapshot['phase'])
    updated = datetime.fromisoformat(snapshot['time_utc'])
    age = (datetime.now(timezone.utc) - updated).total_seconds()
    updated_at = updated.astimezone(timezone.utc).strftime('%H:%M:%S UTC')
    timing = f'Phase ETA {duration(snapshot["eta_seconds"])}   |   GPU-hours {snapshot["allocated_gpu_hours"]:.2f}'
    lines = [f'{title}  /  {phase}', '', timing]
    lines.append(f'Last update {updated_at}' + (f' ({duration(age)} ago)' if age >= 45 else ''))
    lines.append('')
    for protocol, counts in snapshot['protocol_counts'].items():
        total = sum(counts.values())
        if not total:
            continue
        done = counts.get('complete', 0)
        filled = 16 * done // total
        bar = '#' * filled + '-' * (16 - filled)
        queued = counts.get('pending', 0) + counts.get('interrupted', 0)
        lines.append(f'  {protocol.title():<8} [{bar}] {done:>2}/{total:<2}   '
                     f'{counts.get("running", 0)} active   {queued} queued   {counts.get("failed", 0)} failed')
    lines.extend(('', 'Active workers'))
    workers = snapshot['workers']
    if not workers:
        lines.append('  No active workers in this snapshot.')
    for gpu in sorted(workers, key=int):
        lines.extend(worker_line(gpu, workers[gpu]))
    return lines


def watch(root, title, *, once, interval):
    interactive = sys.stdout.isatty() and os.environ.get('TERM') != 'dumb' and not once
    path = root/'_progress.json'
    previous, snapshot = None, None
    if interactive:
        sys.stdout.write('\x1b[2J\x1b[H\x1b[?25l')
    try:
        while True:
            try:
                snapshot = json.loads(path.read_text())
            except (FileNotFoundError, json.JSONDecodeError):
                if once and snapshot is None:
                    print(f'No progress snapshot at {path}', file=sys.stderr)
                    return 1
            lines = progress_lines(snapshot, title)
            if interactive:
                width, height = shutil.get_terminal_size((100, 25))
                # Reserve the bottom row so drawing never scrolls the terminal.
                lines = [line[:max(1, width - 1)] for line in lines[:max(1, height - 1)]]
            frame = '\n'.join(lines)
            if frame != previous:
                if interactive:
                    sys.stdout.write('\x1b[H\x1b[J')
                    if 'NO_COLOR' not in os.environ:
                        heading, newline, rest = frame.partition('\n')
                        frame_to_print = f'\x1b[1;36m{heading}\x1b[0m{newline}{rest}'
                    else:
                        frame_to_print = frame
                    sys.stdout.write(frame_to_print)
                    sys.stdout.flush()
                else:
                    print(frame, end='\n' if once else '\n\n', flush=True)
                previous = frame
            if once:
                return 0
            time.sleep(interval)
    except KeyboardInterrupt:
        return 0
    finally:
        if interactive:
            sys.stdout.write('\x1b[?25h\n')
            sys.stdout.flush()


def latest(root, *, smoke=False):
    base = list(root.glob('runs/*/_progress.json')) if smoke else [root/'_progress.json']
    scoped = root.glob('runs/*/.catalogues/*/_progress.json' if smoke else '.catalogues/*/_progress.json')
    snapshots = [path for path in [*base, *scoped] if path.is_file()]
    return max(snapshots, key=lambda path: path.stat().st_mtime_ns).parent if snapshots else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument('--root', type=Path, help='Run output directory (default: outputs/baseline)')
    source.add_argument('--smoke', action='store_true', help='Follow the most recently updated smoke run')
    parser.add_argument('--once', action='store_true', help='Print one snapshot and exit')
    parser.add_argument('--interval', type=float, default=2., help='Refresh interval in seconds')
    args = parser.parse_args()
    if not math.isfinite(args.interval) or args.interval <= 0:
        parser.error('--interval must be a positive finite number')
    requested = args.root or BASELINE
    root = latest(SMOKE, smoke=True) if args.smoke else latest(requested) or requested
    if root is None:
        parser.error('No smoke run has published progress yet')
    mode = 'Smoke' if root.resolve().is_relative_to(SMOKE) else 'Encoder baseline'
    return watch(root, f'SensDoc  |  {mode}', once=args.once, interval=args.interval)


if __name__ == '__main__':
    raise SystemExit(main())

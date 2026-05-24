#!/usr/bin/env python3
"""
backup.py — Archive current input/output/model before a new analysis run.

Copies input/, output/, and specs.txt into a timestamped folder under backup/,
then clears input/ and output/ so they are ready for a fresh dataset.

Usage:
  python backup.py                        # auto-named by timestamp
  python backup.py --label oct2024        # backup/2026-05-23_143000_oct2024/
  python backup.py --list                 # list existing backups
  python backup.py --no-clear             # back up without clearing originals
  python backup.py --backup-dir /other    # use a different backup root
"""

import os, sys, shutil, argparse
from datetime import datetime

SCRIPT_DIR   = os.path.dirname(os.path.abspath(__file__))
DEFAULT_BACK = os.path.join(SCRIPT_DIR, 'backup')


# ── Helpers ───────────────────────────────────────────────────────────────────

def _dir_nonempty(path):
    return os.path.isdir(path) and bool(os.listdir(path))


def _copy_dir(src, dst):
    """Copy src directory tree to dst (dst must not exist yet)."""
    shutil.copytree(src, dst)


def _clear_dir(path):
    """Remove all contents of path but keep the directory itself."""
    for entry in os.listdir(path):
        fp = os.path.join(path, entry)
        if os.path.isfile(fp) or os.path.islink(fp):
            os.remove(fp)
        elif os.path.isdir(fp):
            shutil.rmtree(fp)


def _human_size(path):
    """Recursively sum file sizes under path, return human-readable string."""
    total = 0
    for root, _, files in os.walk(path):
        for f in files:
            try:
                total += os.path.getsize(os.path.join(root, f))
            except OSError:
                pass
    for unit in ('B', 'KB', 'MB', 'GB'):
        if total < 1024:
            return f'{total:.0f} {unit}'
        total /= 1024
    return f'{total:.1f} GB'


# ── List backups ──────────────────────────────────────────────────────────────

def list_backups(backup_root):
    if not os.path.isdir(backup_root):
        print('No backups found (backup/ directory does not exist).')
        return
    entries = sorted(
        [e for e in os.listdir(backup_root)
         if os.path.isdir(os.path.join(backup_root, e))],
        reverse=True
    )
    if not entries:
        print('No backups found.')
        return
    print(f'Backups in {backup_root}/')
    print(f'  {"Name":<35}  {"Size":>8}  Contents')
    print('  ' + '-' * 65)
    for name in entries:
        bdir = os.path.join(backup_root, name)
        size = _human_size(bdir)
        subdirs = [e for e in os.listdir(bdir) if os.path.isdir(os.path.join(bdir, e))]
        files   = [e for e in os.listdir(bdir) if os.path.isfile(os.path.join(bdir, e))]
        contents = ', '.join(sorted(subdirs) + sorted(files))
        print(f'  {name:<35}  {size:>8}  {contents}')


# ── Run backup ────────────────────────────────────────────────────────────────

def run_backup(backup_root, label=None, clear=True):
    dt   = datetime.now()
    ms   = f'{dt.microsecond // 1000:03d}'
    ts   = dt.strftime('%Y-%m-%d_%H%M%S_') + ms
    name = f'{ts}_{label}' if label else ts
    dest = os.path.join(backup_root, name)

    os.makedirs(dest, exist_ok=True)

    results  = []   # (status, description)
    anything = False

    # ── input/ ───────────────────────────────────────────────────────────────
    input_dir = os.path.join(SCRIPT_DIR, 'input')
    dest_input = os.path.join(dest, 'input')
    if _dir_nonempty(input_dir):
        try:
            _copy_dir(input_dir, dest_input)
            if clear:
                _clear_dir(input_dir)
            results.append(('ok', f'input/          → {os.path.relpath(dest_input, SCRIPT_DIR)}'))
            anything = True
        except Exception as ex:
            results.append(('err', f'input/          FAILED: {ex}'))
    else:
        results.append(('skip', 'input/          (empty, skipped)'))

    # ── output/ ──────────────────────────────────────────────────────────────
    output_dir = os.path.join(SCRIPT_DIR, 'output')
    dest_output = os.path.join(dest, 'output')
    if _dir_nonempty(output_dir):
        try:
            _copy_dir(output_dir, dest_output)
            if clear:
                _clear_dir(output_dir)
            results.append(('ok', f'output/         → {os.path.relpath(dest_output, SCRIPT_DIR)}'))
            anything = True
        except Exception as ex:
            results.append(('err', f'output/         FAILED: {ex}'))
    else:
        results.append(('skip', 'output/         (empty, skipped)'))

    # ── specs.txt (project root) ──────────────────────────────────────────────
    specs_src = os.path.join(SCRIPT_DIR, 'specs.txt')
    if os.path.isfile(specs_src):
        try:
            shutil.copy2(specs_src, os.path.join(dest, 'specs.txt'))
            results.append(('ok', f'specs.txt       → {os.path.relpath(dest, SCRIPT_DIR)}/specs.txt'))
            anything = True
        except Exception as ex:
            results.append(('err', f'specs.txt       FAILED: {ex}'))
    else:
        results.append(('skip', 'specs.txt       (not found, skipped)'))

    # ── Print summary ─────────────────────────────────────────────────────────
    print(f'\nBackup: {name}')
    print(f'  Destination : {dest}')
    print(f'  Total size  : {_human_size(dest)}')
    print(f'  Clear after : {"yes" if clear else "no (--no-clear)"}')
    print()
    for status, msg in results:
        icon = '✓' if status == 'ok' else ('✗' if status == 'err' else '–')
        print(f'  {icon}  {msg}')

    if not anything:
        print('\n  Nothing to back up — all source directories were empty.')
        # Remove the empty backup folder we created
        try:
            os.rmdir(dest)
        except OSError:
            pass
        return None

    if clear:
        print()
        print('  input/ and output/ cleared — ready for new data.')
        print('  Place your new CSV in input/ then run plscl.py.')

    print()
    return dest


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(
        description='Back up current input/output/model before a new analysis run.'
    )
    ap.add_argument('--label', metavar='NAME',
                    help='Optional label appended to the timestamp folder name')
    ap.add_argument('--backup-dir', default=DEFAULT_BACK, metavar='DIR',
                    help=f'Backup root directory (default: {DEFAULT_BACK})')
    ap.add_argument('--no-clear', action='store_true',
                    help='Copy files to backup but do NOT clear input/ and output/')
    ap.add_argument('--list', action='store_true',
                    help='List existing backups and exit')
    args = ap.parse_args()

    if args.list:
        list_backups(args.backup_dir)
        return

    os.makedirs(args.backup_dir, exist_ok=True)
    run_backup(args.backup_dir, label=args.label, clear=not args.no_clear)


if __name__ == '__main__':
    main()

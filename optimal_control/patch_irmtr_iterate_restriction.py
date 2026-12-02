#!/usr/bin/env python3
"""Minimal, idempotent patch for optimal_control/irmtr.py.

Replaces ONLY the coarse starting point zc = R @ z. It does not touch gradient
restriction, Galerkin Hessian, recursive step, eligibility or acceptance logic.

Usage:
  python3 patch_irmtr_iterate_restriction.py --dry-run
  python3 patch_irmtr_iterate_restriction.py
"""
from __future__ import annotations

import argparse
import ast
import re
import shutil
from pathlib import Path

NEW_EXPR = 'self._iterate_restrict(ell, z) if hasattr(self, "_iterate_restrict") else R @ z'
ORIGINAL = re.compile(r'(?m)^(?P<indent>[ \t]*)zc\s*=\s*R\s*@\s*z\s*(?P<comment>\#[^\n]*)?$')
MODIFIED = re.compile(r'(?m)^\s*zc\s*=\s*\(?' + re.escape('self._iterate_restrict(ell, z)') + r'.*$')


def patch_source(src):
    # Fail safely on any source variation: no partial file changes.
    if 'zc = self._iterate_restrict(ell, z)' in src:
        return src, False
    matches = list(ORIGINAL.finditer(src))
    if len(matches) != 1:
        raise ValueError(f'Expected exactly one executable "zc = R @ z" line; found {len(matches)}. '
                         'Please share the coarse block from irmtr.py; file NOT modified.')
    m = matches[0]
    repl = m.group('indent') + 'zc = ' + NEW_EXPR + ('  ' + m.group('comment') if m.group('comment') else '')
    changed = src[:m.start()] + repl + src[m.end():]
    ast.parse(changed)
    return changed, True


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--source', type=Path, default=Path('optimal_control/irmtr.py'))
    ap.add_argument('--dry-run', action='store_true')
    args = ap.parse_args()
    if not args.source.is_file():
        ap.error(f'File not found: {args.source}')
    try:
        old = args.source.read_text(encoding='utf-8')
        new, changed = patch_source(old)
    except (ValueError, SyntaxError) as exc:
        ap.exit(2, f'Patch not applied: {exc}\n')
    if not changed:
        print('Core patch already present; no changes.')
        return
    if args.dry_run:
        print('Dry run PASS: unique coarse-iterate anchor and valid Python syntax. No changes.')
        return
    backup = args.source.with_name('irmtr.py.before_iterate_restriction.bak')
    if backup.exists():
        ap.error(f'Backup already exists: {backup}; refusing to overwrite')
    shutil.copy2(args.source, backup)
    args.source.write_text(new, encoding='utf-8')
    print(f'Updated: {args.source}\nBackup: {backup}')
    print('Only coarse iterate zc selection changed; R, P, and Bc=R Bf P untouched.')


if __name__ == '__main__':
    main()

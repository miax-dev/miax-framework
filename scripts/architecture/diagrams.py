#!/usr/bin/env python3
"""Render architecture diagrams and check that committed output is current.

  diagrams.py render --architecture DIR --package NAME=PATH [--external PREFIX] [--style PATH]
  diagrams.py check  (same arguments)

Render regenerates code-derived sources (generate.py), renders every
``diagrams/*.d2`` and ``generated/*.d2`` (files starting with ``_`` are
imports) to ``rendered/*.svg`` and writes ``rendered/MANIFEST``: a hash of
each source plus every file it imports. Check needs no D2: it fails when
generated sources differ from the code, a source changed since rendering, or
an SVG is missing or orphaned.
"""

import argparse
import hashlib
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

D2_VERSION = '0.9.0'
IMPORT = re.compile(r'\.\.\.@"?([^\s"}]+)')
HERE = Path(__file__).resolve().parent


def sources(architecture: Path, generated: Path) -> list[Path]:
    found = [*sorted((architecture / 'diagrams').glob('*.d2')), *sorted(generated.glob('*.d2'))]
    return [path for path in found if not path.name.startswith('_')]


def digest(path: Path, seen: set[Path] | None = None) -> str:
    """Hash a source and, recursively, the files it imports."""
    seen = seen if seen is not None else set()
    path = path.resolve()
    if path in seen:
        return ''
    seen.add(path)
    content = path.read_bytes()
    parts = [hashlib.sha256(content).hexdigest()]
    for target in IMPORT.findall(content.decode('utf-8')):
        imported = (path.parent / target).with_suffix('.d2') if not target.endswith('.d2') else path.parent / target
        parts.append(digest(imported, seen) if imported.exists() else 'missing:' + target)
    return hashlib.sha256('\n'.join(parts).encode()).hexdigest()


def manifest(architecture: Path, generated: Path) -> str:
    # Generated sources are hashed under their committed location so a
    # temporary check directory produces the same manifest.
    lines = []
    for path in sources(architecture, generated):
        lines.append(f'{digest(path)}  {path.stem}')
    return '\n'.join(lines) + '\n'


def generate(args, out: Path):
    command = [sys.executable, str(HERE / 'generate.py'), '--package', args.package,
               '--architecture', str(args.architecture), '--out', str(out), '--style', args.style]
    for prefix in args.external:
        command += ['--external', prefix]
    subprocess.run(command, check=True)


def render(args) -> int:
    d2 = shutil.which('d2')
    if d2 is None:
        print('d2 is not installed. Install it with: brew install d2', file=sys.stderr)
        return 1
    version = subprocess.run([d2, '--version'], capture_output=True, text=True, check=True).stdout.strip().lstrip('v')
    if version != D2_VERSION:
        print(f'd2 {D2_VERSION} is required for consistent output; found {version}.', file=sys.stderr)
        return 1
    architecture = args.architecture.resolve()
    generated = architecture / 'generated'
    rendered = architecture / 'rendered'
    rendered.mkdir(exist_ok=True)
    generate(args, generated)
    expected = set()
    failed = []
    for path in sources(architecture, generated):
        target = rendered / (path.stem + '.svg')
        expected.add(target.name)
        result = subprocess.run([d2, '--layout', 'elk', '--pad', '40', str(path), str(target)],
                                capture_output=True, text=True)
        if result.returncode != 0:
            failed.append(f'{path.name}:\n{result.stderr.strip()}')
    for orphan in rendered.glob('*.svg'):
        if orphan.name not in expected:
            orphan.unlink()
    if failed:
        print('\n\n'.join(failed), file=sys.stderr)
        return 1
    (rendered / 'MANIFEST').write_text(f'# d2 {D2_VERSION}\n' + manifest(architecture, generated), encoding='utf-8')
    print(f'Rendered {len(expected)} diagrams into {rendered}')
    return 0


def check(args) -> int:
    architecture = args.architecture.resolve()
    generated = architecture / 'generated'
    rendered = architecture / 'rendered'
    problems = []
    with tempfile.TemporaryDirectory() as temporary:
        fresh = Path(temporary)
        generate(args, fresh)
        current = {path.name: path.read_text(encoding='utf-8') for path in generated.glob('*.d2')}
        expected = {path.name: path.read_text(encoding='utf-8') for path in fresh.glob('*.d2')}
        if current != expected:
            changed = sorted(name for name in current.keys() | expected.keys() if current.get(name) != expected.get(name))
            problems.append('Code-derived diagrams are out of date: ' + ', '.join(changed))
    recorded = rendered / 'MANIFEST'
    lines = recorded.read_text(encoding='utf-8').splitlines()[1:] if recorded.exists() else []
    if '\n'.join(lines) + '\n' != manifest(architecture, generated):
        problems.append('Diagram sources changed since they were last rendered.')
    names = {path.stem for path in sources(architecture, generated)}
    svgs = {path.stem for path in rendered.glob('*.svg')}
    if names - svgs:
        problems.append('Missing SVGs: ' + ', '.join(sorted(names - svgs)))
    if svgs - names:
        problems.append('Orphaned SVGs: ' + ', '.join(sorted(svgs - names)))
    if problems:
        print('\n'.join(problems) + '\nRun scripts/render-diagrams.sh and commit the result.', file=sys.stderr)
        return 1
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('command', choices=('render', 'check'))
    parser.add_argument('--architecture', required=True, type=Path)
    parser.add_argument('--package', required=True)
    parser.add_argument('--external', action='append', default=[])
    parser.add_argument('--style', default='../diagrams/_style')
    args = parser.parse_args(argv)
    return render(args) if args.command == 'render' else check(args)


if __name__ == '__main__':
    sys.exit(main())

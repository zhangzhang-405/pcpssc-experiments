"""Portable entry point for audits and analyses of saved experiment outputs."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--audit-only', action='store_true')
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError('Choose an unused output directory.')
    # Keep output paths portable when run from the extracted package root.
    try:
        relative = output.relative_to(root)
    except ValueError as exc:
        raise ValueError('Output must be inside the extracted package.') from exc
    scripts = root / 'experiments/scripts'
    env = dict(os.environ)
    env.update(OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')

    def run(script: str, *arguments: str) -> None:
        subprocess.run([sys.executable, str(scripts / script), *arguments],
                       cwd=root, env=env, check=True)

    exact_args = []
    for path in sorted((root / 'data/raw_results').glob('exact_*.jsonl')):
        exact_args.extend(['--exact', path.relative_to(root).as_posix()])
    if not exact_args:
        raise FileNotFoundError('No saved exact-solver records found.')
    prefix = relative.as_posix()
    manifest = 'data/instances/manifest.jsonl'
    approx = 'data/raw_results/approximations_primary_20260911.jsonl'
    run('audit_results.py', manifest, approx, *exact_args,
        '--audit-output', prefix + '/audit.json',
        '--checksums-output', prefix + '/checksums.txt')
    if args.audit_only:
        return
    run('summarize_final_results.py', manifest, approx, *exact_args,
        '--output-prefix', prefix + '/final')
    run('analyze_quality_runtime.py', prefix + '/final_instances.csv',
        '--output-prefix', prefix + '/analysis')
    run('make_paper_figures.py', prefix + '/final_instances.csv', prefix + '/figures')
    run('make_paper_figures.py', prefix + '/final_instances.csv', prefix + '/figures', '--svg-only')


if __name__ == '__main__':
    main()

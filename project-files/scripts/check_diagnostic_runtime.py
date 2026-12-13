"""Fail fast when the diagnostic environment differs from the tested dependency pins."""
from __future__ import annotations

import sys
from importlib.metadata import PackageNotFoundError, version


PINNED_DISTRIBUTIONS = {
    'torch': '2.1.2',
    'numpy': '1.25.1',
    'stable-baselines3': '2.4.1',
    'gymnasium': '1.0.0',
    'mujoco': '3.8.1',
    'dm-control': '1.0.41',
    'PyYAML': '6.0.3',
    'imageio': '2.38.2',
    'imageio-ffmpeg': '0.8.1',
}


def main() -> int:
    if sys.version_info[:2] != (3, 11):
        raise RuntimeError(f'Diagnostic requires Python 3.11; found {sys.version.split()[0]}')

    mismatches = []
    actual_versions = {}
    for distribution, expected in PINNED_DISTRIBUTIONS.items():
        try:
            actual = version(distribution)
        except PackageNotFoundError:
            mismatches.append(f'{distribution} is not installed (expected {expected})')
            continue
        actual_versions[distribution] = actual
        comparable = actual.split('+', 1)[0] if distribution == 'torch' else actual
        if comparable != expected:
            mismatches.append(f'{distribution}={actual} (expected {expected})')

    if mismatches:
        raise RuntimeError('Diagnostic dependency mismatch: ' + '; '.join(mismatches))
    details = ' '.join(f'{name}={value}' for name, value in actual_versions.items())
    print(f'RUNTIME_VERSIONS=PASS python={sys.version.split()[0]} {details}', flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())

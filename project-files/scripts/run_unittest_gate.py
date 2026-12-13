"""Run the repository unit suite and fail if any test is skipped."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main() -> int:
    suite = unittest.defaultTestLoader.discover(str(ROOT / 'project-files/tests'))
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if result.testsRun == 0:
        print('UNITTEST_GATE=FAIL tests=0', file=sys.stderr)
        return 1
    if result.skipped:
        print(f'UNITTEST_GATE=FAIL skipped={len(result.skipped)}', file=sys.stderr)
        return 1
    passed = result.wasSuccessful()
    print(f'UNITTEST_GATE={"PASS" if passed else "FAIL"} tests={result.testsRun} skipped=0')
    return 0 if passed else 1


if __name__ == '__main__':
    raise SystemExit(main())

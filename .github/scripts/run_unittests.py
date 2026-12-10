"""Run the AMSDNN unit tests.

Spawn workers re-import this file. The suite stays under the name guard so a
worker does not start another copy, and so the process has a real ``__main__``
file to import. Launching the suite from stdin deadlocks the first test that
opens a spawn pool.
"""

from __future__ import annotations

import unittest


def main() -> int:
    suite = unittest.defaultTestLoader.discover(
        "src/amsdnn/tests",
        pattern="test_*.py",
        top_level_dir="src",
    )
    count = suite.countTestCases()
    print(f"Discovered {count} tests", flush=True)
    if count == 0:
        print("No tests were discovered under src/amsdnn/tests.", flush=True)
        return 1
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    raise SystemExit(main())

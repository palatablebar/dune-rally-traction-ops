"""Module runner for `python3 -m dune_rally_traction`."""

from __future__ import annotations

import sys
from typing import Sequence

from dune_rally_traction.cli import main


def resolve_exit_code(exc: BaseException) -> int:
    """Translate SystemExit or KeyboardInterrupt into a POSIX exit code."""
    if isinstance(exc, KeyboardInterrupt):
        return 130
    if isinstance(exc, SystemExit):
        code = exc.code
        return int(code) if isinstance(code, int) else 1
    return 1


def run_module_entrypoint(argv: Sequence[str] | None = None) -> int:
    """Invoke CLI main with explicit argv handling."""
    args = list(sys.argv[1:]) if argv is None else list(argv)
    try:
        return main(args)
    except (KeyboardInterrupt, SystemExit) as exc:
        return resolve_exit_code(exc)


if __name__ == "__main__":
    raise SystemExit(run_module_entrypoint())

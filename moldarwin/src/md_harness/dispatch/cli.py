"""CLI entrypoints for md-gpu, md-job, and md-subagent."""

from __future__ import annotations

import sys
from collections.abc import Sequence

from .gpu_lease import main as _gpu_main
from .job_manager import main as _job_main
from .subagent_runner import main as _subagent_main


def gpu_main(argv: Sequence[str] | None = None) -> int:
    """Entrypoint for ``md-gpu``."""
    return _gpu_main(argv)


def job_main(argv: Sequence[str] | None = None) -> int:
    """Entrypoint for ``md-job``."""
    if argv is None:
        from md_harness.dispatch.pillars import inherit_console_path

        inherit_console_path()
    return _job_main(argv)


def subagent_main(argv: Sequence[str] | None = None) -> int:
    """Entrypoint for ``md-subagent``."""
    if argv is None:
        from md_harness.dispatch.pillars import inherit_console_path

        inherit_console_path()
    return _subagent_main(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """Dispatch entrypoint routing ``gpu``, ``job``, or ``subagent``."""
    args = list(sys.argv[1:] if argv is None else argv)
    if not args or args[0] not in {"gpu", "job", "subagent"}:
        sys.stderr.write("Usage: python -m md_harness.dispatch.cli <gpu|job|subagent> ...\n")
        return 2
    target, rest = args[0], args[1:]
    if target == "gpu":
        return gpu_main(rest)
    if target == "job":
        return job_main(rest)
    return subagent_main(rest)


if __name__ == "__main__":
    sys.exit(main())

"""One-shot worker used by stage5_core.load_all_log_sources.

Each raw source is parsed in its own process so tar/gzip readers and pandas object
allocations are released by process exit before the next source is opened.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from stage5_core import (
    normalise_stage0_logs,
    parse_compute_journals,
    parse_headnode_varlog_tgz,
    parse_slurm_daemon_logs,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("source", choices=["headnode", "slurm", "compute"])
    parser.add_argument("raw_dir", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--include-syslog", action="store_true")
    args = parser.parse_args()

    if args.source == "headnode":
        frame = parse_headnode_varlog_tgz(
            args.raw_dir / "extra" / "extra_export" / "headnode_varlog.tgz",
            include_syslog=args.include_syslog,
        )
    elif args.source == "slurm":
        frame = parse_slurm_daemon_logs(args.raw_dir / "extra" / "extra_export")
    else:
        frame = parse_compute_journals(args.raw_dir / "logs")

    normalised = normalise_stage0_logs(frame)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    normalised.to_pickle(args.output)
    print(f"{args.source}: {len(normalised)} normalised rows -> {args.output}")


if __name__ == "__main__":
    main()

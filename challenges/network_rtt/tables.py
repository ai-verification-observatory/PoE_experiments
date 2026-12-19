"""Reproduce the RTT reports from the shipped rows with standard Python."""

import argparse
from pathlib import Path

from direct import tables as direct
from measurements import tables as measurements
from reports import listeners
from reports.common import check_reports

HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--check", action="store_true", help="check all published RTT tables"
    )
    group.add_argument(
        "--trial", type=Path, help="summarize one listener trial directory"
    )
    args = parser.parse_args()
    if args.trial:
        print(listeners.print_trial(listeners.check_rows(args.trial)))
        return
    listener = listeners.report()
    gpu = direct.report()
    sections = measurements.sections()
    if args.check:
        check_reports({"listeners": listener}, [HERE / "reports/listeners.md"])
        check_reports({"direct": gpu}, [HERE / "direct/README.md"])
        measurements.verify(sections)
        print("All RTT reports match the shipped rows.")
    else:
        for name, value in {**sections, "listeners": listener, "direct": gpu}.items():
            print("##", name, "\n\n" + value + "\n")


if __name__ == "__main__":
    main()

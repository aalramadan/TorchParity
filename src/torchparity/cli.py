import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import torch

from torchparity.check_program import check_program
from torchparity.child_check import resolve_builds
from torchparity.compile_configs import resolve_configs
from torchparity.finding_report import SCRIPT, write_report
from torchparity.findings import PER_GROUP, complete_reductions, group_findings, reduce_run, triage_groups
from torchparity.found_bugs import FOUND_BUGS, PRESENT, probe_states
from torchparity.fuzz import FAMILY_DEVICES, campaign, family_devices
from torchparity.program_loader import Program
from torchparity.run_folder import RunBusy, build_note, latest_records, lock_run, read_results
from torchparity.validation import print_validation, validate

RUN_COMMANDS = ("summary", "reduce", "groups", "triage")
BUILD_HELP = "NAME=PATHS: another PyTorch build, by the folders to put first on PYTHONPATH"
SUMMARY_KINDS = (("mismatch", "mismatches"), ("error", "errors"), ("crash", "crashes"), ("timeout", "timeouts"))


def main(argv: list[str] | None = None) -> int:
    """Run the torchparity command line."""
    parser = argparse.ArgumentParser(
        prog="torchparity", description="Find the PyTorch programs whose results change under torch.compile."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    fuzz = sub.add_parser("fuzz", help="generate and check programs for a number of minutes")
    fuzz.add_argument("--family", choices=("tensor", "python"), default="tensor")
    fuzz.add_argument("--out", type=Path, required=True)
    fuzz.add_argument("--minutes", type=float, default=10.0)
    fuzz.add_argument("--workers", type=int, default=4)
    fuzz.add_argument("--devices", default="cpu,cuda")
    fuzz.add_argument("--seed", type=int, default=0, help="first seed")
    fuzz.add_argument("--cuda-share", type=float, default=0.6)
    fuzz.add_argument("--max-programs", type=int)
    fuzz.add_argument(
        "--all-templates",
        action="store_true",
        help="also generate the constructs of bugs found before that the running PyTorch still has",
    )

    whole = sub.add_parser("run", help="fuzz for a number of minutes, then reduce, group, and triage the findings")
    whole.add_argument("--family", choices=("tensor", "python"), default="tensor")
    whole.add_argument("--out", type=Path, required=True)
    whole.add_argument("--minutes", type=float, default=10.0)
    whole.add_argument("--workers", type=int, default=4)
    whole.add_argument("--devices", default="cpu,cuda")
    whole.add_argument("--build", action="append", default=[], help=BUILD_HELP)

    check = sub.add_parser("check", help="check one program file")
    check.add_argument("program", type=Path)
    check.add_argument("--device", default="cpu")
    check.add_argument("--configs", default="aot_eager,inductor")
    check.add_argument(
        "--invalid-inputs",
        action="store_true",
        help="also flag a compiled run that returns where the uncompiled run raises",
    )
    check.add_argument("--json", action="store_true", help="print the verdict as JSON")

    summary = sub.add_parser("summary", help="count the outcomes of a fuzzing run")
    summary.add_argument("run", type=Path)

    reduce = sub.add_parser("reduce", help="shrink every finding of a run to a short program")
    reduce.add_argument("run", type=Path)
    reduce.add_argument("--workers", type=int, default=4)
    reduce.add_argument("--limit", type=int, help="reduce at most this many findings that have no reduction yet")
    reduce.add_argument(
        "--all", action="store_true", help="reduce every finding, not only two of each group of the same difference"
    )

    group = sub.add_parser(
        "groups", help="list the reduced findings of a run by configuration, kind, section, and calls"
    )
    group.add_argument("run", type=Path)

    val = sub.add_parser("validate", help="check the programs of fixed PyTorch issues under the installed PyTorch")
    val.add_argument("--issue", type=int, action="append", help="only this issue number")
    val.add_argument("--json", type=Path, help="also write the result to this file")

    bugs = sub.add_parser("bugs", help="list the bugs found before and whether each PyTorch build still has them")
    bugs.add_argument("--build", action="append", default=[], help=BUILD_HELP)
    bugs.add_argument("--workers", type=int, default=2)

    rep = sub.add_parser("report", help="write a Markdown draft and a standalone script for a finding or its group")
    rep.add_argument("finding", type=Path, help="a finding folder, such as RUN/findings/python-cpu-7")
    rep.add_argument("--build", action="append", default=[], help=BUILD_HELP)
    tri = sub.add_parser("triage", help="repeat, localize, and rerun the first finding of each group")
    tri.add_argument("run", type=Path)
    tri.add_argument("--workers", type=int, default=4)
    tri.add_argument("--build", action="append", default=[], help=BUILD_HELP)
    tri.add_argument("--devices", help="the devices to rerun a finding on, such as cpu or cpu,cuda; default: both")

    args = parser.parse_args(argv)
    if args.command in RUN_COMMANDS and not (args.run / "results.jsonl").is_file():
        parser.error(f"{args.run} is not a run folder with results.jsonl")
    if args.command in RUN_COMMANDS:
        note = build_note(args.run)
        if note:
            print(note, flush=True)
    try:
        return run_command(parser, args)
    except RunBusy as exc:
        print(exc, file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("interrupted; the results finished so far are saved; run the same command to continue", flush=True)
        return 130


def run_command(parser: argparse.ArgumentParser, args: argparse.Namespace) -> int:
    """Run the command that the parsed arguments name."""
    if args.command == "run":
        return run_all(parser, args)
    if args.command == "fuzz":
        requested = tuple(d for d in args.devices.split(",") if d)
        unknown = [d for d in requested if d not in ("cpu", "cuda")]
        if unknown:
            parser.error(f"unknown devices: {', '.join(unknown)}; known: cpu, cuda")
        available = tuple(d for d in requested if d != "cuda" or torch.cuda.is_available())
        if not available:
            parser.error("none of the requested devices is available")
        devices = family_devices(args.family, available)
        if not devices:
            parser.error(f"the {args.family} family runs only on {', '.join(FAMILY_DEVICES[args.family])}")
        campaign(
            args.family,
            args.out,
            args.workers,
            args.minutes,
            devices,
            args.seed,
            args.cuda_share,
            args.max_programs,
            args.all_templates,
        )
        return 0
    if args.command == "check":
        if not args.program.is_file():
            parser.error(f"no such program file: {args.program}")
        try:
            configs = resolve_configs([n for n in args.configs.split(",") if n], args.device)
        except ValueError as exc:
            parser.error(str(exc))
        verdict = check_program(
            Program.from_file(args.program),
            args.device,
            configs,
            invalid_inputs=args.invalid_inputs,
        )
        if args.json:
            print(json.dumps(verdict.to_dict(), indent=2))
        else:
            print_verdict(verdict.to_dict())
        return 1 if verdict.status == "mismatch" else 0
    if args.command == "summary":
        return print_summary(args.run)
    if args.command == "reduce":
        with lock_run(args.run, "reduce"):
            reduce_run(args.run, min(args.workers, 4), args.limit, per_group=None if args.all else PER_GROUP)
        print(f"saved reduced.py and repro.py in each reduced finding folder; next: torchparity groups {args.run}")
        return 0
    if args.command == "groups":
        return print_groups(args.run)
    if args.command == "bugs":
        try:
            builds = resolve_builds(args.build)
        except ValueError as exc:
            parser.error(str(exc))
        return print_found_bugs(builds, args.workers)
    if args.command == "validate":
        result = validate(issues=set(args.issue) if args.issue else None)
        print_validation(result, args.json)
        return 0
    if args.command == "report":
        return write_finding_report(parser, args)
    if args.command == "triage":
        try:
            builds = {name: build["paths"] for name, build in resolve_builds(args.build).items()}
        except ValueError as exc:
            parser.error(str(exc))
        devices = tuple(args.devices.split(",")) if args.devices else None
        with lock_run(args.run, "triage"):
            triage_groups(args.run, min(args.workers, 4), builds, devices=devices)
        print(f"saved triage.json in the first folder of each group and {args.run / 'groups.json'}")
        return 0
    return 2


def run_all(parser: argparse.ArgumentParser, args: argparse.Namespace) -> int:
    """Fuzz, reduce, group, and triage with other builds, then name the command that writes each new report."""
    available = tuple(d for d in args.devices.split(",") if d and (d != "cuda" or torch.cuda.is_available()))
    devices = family_devices(args.family, available)
    if not devices:
        parser.error(f"the {args.family} family runs only on {', '.join(FAMILY_DEVICES[args.family])}")
    try:
        builds = {name: build["paths"] for name, build in resolve_builds(args.build).items()}
    except ValueError as exc:
        parser.error(str(exc))
    workers = min(args.workers, 4)
    campaign(args.family, args.out, workers, args.minutes, devices, 0, 0.6, None, False)
    with lock_run(args.out, "run"):
        reduce_run(args.out, workers)
        complete_reductions(args.out, workers)
        if builds:
            triage_groups(args.out, workers, builds, devices=devices)
    new = [g for g in group_findings(args.out) if not g["bug"]]
    if not new:
        print(f"no new group in {args.out}; torchparity groups {args.out} lists the groups of bugs found before")
        return 0
    print(f"{len(new)} new groups; each command below writes the report of one:")
    for g in new:
        print(f"  {g['count']:3d}  {g['stage']} {g['kind']} {g['cause'] or '-'}")
        print(f"       torchparity report {args.out / g['folders'][0]}" + "".join(f" --build {b}" for b in args.build))
    return 0


def write_finding_report(parser: argparse.ArgumentParser, args: argparse.Namespace) -> int:
    """Write report.md and repro.py into a finding folder and name the next command."""
    if not (args.finding / "verdict.json").is_file():
        parser.error(f"{args.finding} is no finding folder; torchparity groups RUN names one for each group")
    try:
        builds = resolve_builds(args.build)
    except ValueError as exc:
        parser.error(str(exc))
    with lock_run(args.finding.parent.parent, "report"):
        report = write_report(args.finding, builds)
    print(f"saved {report} and {report.parent / SCRIPT}; next: python {report.parent / SCRIPT}")
    return 0


def print_verdict(verdict: dict) -> None:
    """Print a verdict as one line per difference, compile error, or skipped configuration."""
    print(f"{verdict['status']} on {verdict['device']} in {verdict['seconds']:.1f} s")
    if verdict.get("eager_error"):
        print(f"  the uncompiled run raised {verdict['eager_error']}")
    for finding in verdict["findings"]:
        if finding["kind"] == "error":
            print(f"  {finding['config']:<12} error  {finding['error']}")
            continue
        for m in finding["mismatches"]:
            print(f"  {finding['config']:<12} {m['path']:<18} {m['kind']:<10} {m['detail']}")
    for item in verdict.get("skipped", []):
        print(f"  {item['config']:<12} skipped  {item['reason']}")


def print_groups(run: Path) -> int:
    """Print the groups of a run, new ones first, each bug found before with its id and title."""
    complete_reductions(run)
    found = group_findings(run)
    known = [g for g in found if g["bug"]]
    for g in found:
        print(f"{g['count']:4d}  {g['stage']}  {g['kind']}  {g['cause'] or '-'}  {g['folders'][0]}")
        if g["bug"]:
            print(f"      found before: {g['bug']}, {g['title']}")
    if not found:
        print(f"no reduced finding yet; next: torchparity reduce {run}")
        return 0
    print(f"{len(known)} groups of bugs found before, {len(found) - len(known)} new")
    first = next((g for g in found if not g["bug"]), found[0])
    print(f"next: torchparity triage {run}, or torchparity report {run / first['folders'][0]}")
    return 0


def print_found_bugs(builds: dict[str, dict], workers: int) -> int:
    """Print each bug found before with its state on the running PyTorch and on each other build."""
    here, states = probe_states(workers=workers)
    columns = {f"PyTorch {here.get('torch')}": states}
    for name, build in builds.items():
        columns[f"{name} {build['torch']}"] = probe_states(python_path=build["paths"], workers=workers)[1]
    width = max(len(bug.id) for bug in FOUND_BUGS)
    print(f"{'bug':<{width}}  " + "  ".join(f"{c:<{len(c)}}" for c in columns) + "  title")
    for bug in FOUND_BUGS:
        cells = "  ".join(f"{column[bug.id]:<{len(name)}}" for name, column in columns.items())
        print(f"{bug.id:<{width}}  {cells}  {bug.title}" + (f" ({bug.issue})" if bug.issue else ""))
    counts = [
        f"{sum(s == PRESENT for s in column.values())} of {len(column)} present on {name}"
        for name, column in columns.items()
    ]
    print("; ".join(counts))
    return 0


def print_summary(run: Path) -> int:
    """Print the outcome counts of a fuzzing run and the folder of each finding, by kind."""
    records = latest_records(read_results(run))
    statuses = Counter(r["status"] for r in records)
    print(f"{len(records)} programs: " + ", ".join(f"{k} {v}" for k, v in statuses.most_common()))
    if statuses["killed"]:
        print(f"killed, likely out of memory: {statuses['killed']}; the same fuzz command checks them again")
    mismatches = [r for r in records if r["status"] == "mismatch"]
    by_config = Counter(c for r in mismatches for c in r.get("configs", []))
    if mismatches:
        print("mismatches by configuration: " + ", ".join(f"{k} {v}" for k, v in by_config.most_common()))
    for status, title in SUMMARY_KINDS:
        found = [r for r in records if r["status"] == status and r.get("folder")]
        if found:
            print(f"{title}:")
            for r in found:
                print(f"  {r['folder']}  {r.get('severity', '')}  {','.join(r.get('configs', []))}".rstrip())
    errors = Counter(r.get("error", "")[:90] for r in records if r["status"] == "invalid")
    if errors:
        print("most common errors of the uncompiled run:")
        for text, count in errors.most_common(5):
            print(f"  {count:5d}  {text}")
    if any(r.get("folder") for r in records):
        print(f"next: torchparity reduce {run}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

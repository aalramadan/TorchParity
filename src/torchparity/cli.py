import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import torch

from torchparity.check_program import check_program
from torchparity.compile_configs import CONFIGS, resolve_configs
from torchparity.findings import group_findings, reduce_run, triage_groups
from torchparity.fuzz import FAMILY_DEVICES, campaign, family_devices
from torchparity.generators import generate
from torchparity.program_loader import Program
from torchparity.validation import print_validation, validate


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
        "--configs",
        default="",
        help="compile every program under these comma-separated configurations, such as openvino,"
        " in place of the ones that each program picks",
    )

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

    program = sub.add_parser("program", help="print the program that a seed generates, as fuzz checks it")
    program.add_argument("--family", choices=("tensor", "python"), required=True, help="the family of programs")
    program.add_argument("--seed", type=int, required=True, help="the seed, as in results.jsonl")
    program.add_argument(
        "--device", choices=("cpu", "cuda"), default="cpu", help="the device that the seed ran on (default cpu)"
    )

    summary = sub.add_parser("summary", help="count the outcomes of a fuzzing run")
    summary.add_argument("run", type=Path)

    reduce = sub.add_parser("reduce", help="shrink every finding of a run to a short program")
    reduce.add_argument("run", type=Path)
    reduce.add_argument("--workers", type=int, default=4)
    reduce.add_argument("--limit", type=int, help="reduce at most this many findings that have no reduction yet")
    reduce.add_argument(
        "--per-cluster",
        type=int,
        help="reduce at most this many reproduced findings per configuration, kind, section, and value type",
    )

    group = sub.add_parser(
        "groups", help="list the reduced findings of a run by configuration, kind, section, and calls"
    )
    group.add_argument("run", type=Path)

    val = sub.add_parser("validate", help="check the programs of fixed PyTorch issues under the installed PyTorch")
    val.add_argument("--issue", type=int, action="append", help="only this issue number")
    val.add_argument("--json", type=Path, help="also write the result to this file")

    tri = sub.add_parser("triage", help="repeat, localize, and rerun the first finding of each group")
    tri.add_argument("run", type=Path)
    tri.add_argument("--workers", type=int, default=4)
    tri.add_argument(
        "--build",
        action="append",
        default=[],
        help="NAME=PATHS: another PyTorch build, by the folders to put first on PYTHONPATH",
    )

    args = parser.parse_args(argv)
    if args.command in ("summary", "reduce", "groups", "triage") and not (args.run / "results.jsonl").is_file():
        parser.error(f"{args.run} is not a run folder with results.jsonl")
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
        configs = tuple(c for c in args.configs.split(",") if c)
        unknown = [c for c in configs if c not in CONFIGS]
        if unknown:
            parser.error(f"unknown configurations: {', '.join(unknown)}; known: {', '.join(CONFIGS)}")
        usable = [c for c in configs if any(resolve_configs([c], d) for d in devices)]
        if configs and not usable:
            parser.error(f"none of the configurations {', '.join(configs)} runs on {', '.join(devices)}")
        campaign(
            args.family,
            args.out,
            args.workers,
            args.minutes,
            devices,
            args.seed,
            args.cuda_share,
            args.max_programs,
            configs,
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
    if args.command == "program":
        if not family_devices(args.family, (args.device,)):
            parser.error(f"the {args.family} family runs only on {', '.join(FAMILY_DEVICES[args.family])}")
        generated = generate(args.family, args.seed, args.device)
        print(generated.source, end="")
        configs = ",".join(generated.meta["configs"])
        print(
            f"Save the program to a file and check it with: torchparity check FILE --device {args.device} "
            f"--configs {configs}",
            file=sys.stderr,
        )
        return 0
    if args.command == "summary":
        return print_summary(args.run)
    if args.command == "reduce":
        reduce_run(args.run, args.workers, args.limit, per_cluster=args.per_cluster)
        return 0
    if args.command == "groups":
        for g in group_findings(args.run):
            print(f"{g['count']:4d}  {g['config']}  {g['kind']}  {g['section'] or '-'}  {g['folders'][0]}")
            print("      " + g["signature"].replace("\n", "\n      "))
        return 0
    if args.command == "validate":
        result = validate(issues=set(args.issue) if args.issue else None)
        print_validation(result, args.json)
        return 0
    if args.command == "triage":
        if any("=" not in item for item in args.build):
            parser.error("--build takes NAME=PATHS")
        builds = dict(item.split("=", 1) for item in args.build)
        triage_groups(args.run, args.workers, builds)
        return 0
    return 2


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


def print_summary(run: Path) -> int:
    """Print the outcome counts and the findings of a fuzzing run."""
    records = [json.loads(line) for line in (run / "results.jsonl").read_text().splitlines() if line]
    statuses = Counter(r["status"] for r in records)
    print(f"{len(records)} programs: " + ", ".join(f"{k} {v}" for k, v in statuses.most_common()))
    findings = [r for r in records if r["status"] == "mismatch"]
    by_config = Counter(c for r in findings for c in r["configs"])
    if findings:
        print("mismatches by configuration: " + ", ".join(f"{k} {v}" for k, v in by_config.most_common()))
        for r in findings:
            print(f"  {r['folder']}  {r['severity']}  {','.join(r['configs'])}")
    errors = Counter(r.get("error", "")[:90] for r in records if r["status"] == "invalid")
    if errors:
        print("most common errors of the uncompiled run:")
        for text, count in errors.most_common(5):
            print(f"  {count:5d}  {text}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

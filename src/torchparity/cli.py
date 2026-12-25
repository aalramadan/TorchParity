import argparse
import ast
import hashlib
import io
import json
import os
import re
import signal
import sys
import tempfile
import time
from collections import Counter
from collections.abc import Callable
from pathlib import Path

from torchparity import __version__
from torchparity.child_check import resolve_builds
from torchparity.compile_configs import CONFIGS, resolve_configs
from torchparity.finding_report import SCRIPT, write_report
from torchparity.findings import (
    PER_GROUP,
    complete_reductions,
    finding_folders,
    group_findings,
    reduce_run,
    reduction_of,
    triage_groups,
)
from torchparity.found_bugs import FOUND_BUGS, PRESENT, probe_states
from torchparity.fuzz import (
    FAMILY_DEVICES,
    FAMILY_TIMEOUT,
    campaign,
    counted,
    family_devices,
    recheck_command,
    save_result,
    timeout_folders,
    timeout_line,
)
from torchparity.generators import FAMILIES, generate
from torchparity.gui.gui_command import add_gui_parser, run_gui
from torchparity.inductor_options import without_options
from torchparity.preflight import (
    DEVICES,
    PreflightFailed,
    failed_pairs,
    problem_line,
    requested_devices,
    required_pairs,
    unavailable,
)
from torchparity.process_groups import stop_signals
from torchparity.run_folder import (
    RUN_RECORD,
    RunBusy,
    RunFolderUnusable,
    build_note,
    latest_records,
    lock_run,
    open_results,
    quoted,
    read_json,
    read_results,
)
from torchparity.validation import fixed_issue_programs, print_validation, validate
from torchparity.worker_pool import WorkerPool

EXIT_CODES = {
    "ok": 0,
    "mismatch": 1,
    "error": 3,
    "invalid": 4,
    "crash": 5,
    "timeout": 6,
    "nondeterministic": 7,
    "not-compiled": 8,
    "environment": 9,
    "generator-error": 10,
}
CHECK_EPILOG = """exit codes:
  0  ok: every configuration matches the uncompiled run
  1  mismatch: a configuration differs from the uncompiled run
  2  the command line is wrong
  3  error: torch.compile raised for a configuration
  4  invalid: the uncompiled run raised, so the inputs are invalid; --invalid-inputs flags a compiled run that returns
  5  crash: the check process died, for example by a segmentation fault
  6  timeout: the check ran out of time
  7  nondeterministic: two uncompiled runs differ
  8  not-compiled: Dynamo built no graph, so torch.compile ran the function unchanged
  9  environment: the machine failed the check, by a broken Inductor cache, a busy GPU, a SIGKILL when memory
     ran out, or a missing compiler, header, or package
  10 generator-error: torchparity failed to load or prepare the program"""

CAMPAIGN_EPILOG = """exit codes:
  0    the minutes or the programs ran out; the findings are saved in the run folder
  1    another command writes to the run folder
  2    the command line is wrong
  9    this machine cannot compile for a configuration that the run needs, such as without Python.h
  130  Ctrl+C stopped the command; the same command continues the run
  143  SIGTERM stopped the command, as Ctrl+C does"""
REDUCE_EPILOG = """exit codes:
  0    the findings are reduced
  1    another command writes to the run folder
  2    the command line is wrong
  130  Ctrl+C stopped the command; the same command continues
  143  SIGTERM stopped the command, as Ctrl+C does"""
VALIDATE_EPILOG = """exit codes:
  0  torchparity flags no program of a fixed issue
  1  torchparity flags a program of a fixed issue
  2  the command line is wrong"""
BUGS_EPILOG = """exit codes:
  0  the running PyTorch shows none of the bugs found before
  1  the running PyTorch still shows a bug found before
  2  the command line is wrong"""

RESUMED_COMMANDS = ("fuzz", "run", "reduce", "triage")
RUN_COMMANDS = ("summary", "reduce", "groups", "triage")
RUN_HELP = "a run folder with results.jsonl, as fuzz and run write it"
BUILD_HELP = "NAME=PATHS: another PyTorch build, by the folders to put first on PYTHONPATH"
SUMMARY_KINDS = (("mismatch", "mismatches"), ("error", "errors"), ("crash", "crashes"), ("timeout", "timeouts"))


def _number(text: str, kind: type, accepted: Callable[[float], bool], wording: str):
    try:
        value = kind(text)
    except ValueError:
        value = None
    if value is None or not accepted(value):
        raise argparse.ArgumentTypeError(f"{text} is not a {wording}")
    return value


def positive_int(text: str) -> int:
    """Return a whole number above 0 from a command line value."""
    return _number(text, int, lambda value: value > 0, "whole number above 0")


def natural_int(text: str) -> int:
    """Return a whole number of 0 or more from a command line value."""
    return _number(text, int, lambda value: value >= 0, "whole number of 0 or more")


def positive_float(text: str) -> float:
    """Return a finite number above 0 from a command line value."""
    return _number(text, float, lambda value: 0 < value < float("inf"), "number above 0")


def share(text: str) -> float:
    """Return a share from 0 to 1 from a command line value."""
    return _number(text, float, lambda value: 0 <= value <= 1, "number from 0 to 1")


def out_folder(text: str) -> Path:
    """Return the path of a run folder that is a folder or does not exist yet."""
    path = Path(text)
    if path.exists() and not path.is_dir():
        raise argparse.ArgumentTypeError(f"{text} is not a folder")
    return path


def campaign_options() -> argparse.ArgumentParser:
    """Return the parent parser of the options that fuzz and run share."""
    options = argparse.ArgumentParser(add_help=False)
    options.add_argument(
        "--family", choices=FAMILIES, default="tensor", help="the family of programs to generate (default: %(default)s)"
    )
    options.add_argument("--out", type=out_folder, required=True, help="the run folder, which a later run continues")
    options.add_argument(
        "--minutes", type=positive_float, default=10.0, help="minutes of generating and checking (default: %(default)s)"
    )
    options.add_argument(
        "--workers",
        type=positive_int,
        default=4,
        help="check processes at once; run reduces and triages with up to 4 (default: %(default)s)",
    )
    options.add_argument(
        "--devices",
        default="cpu,cuda",
        help=f"comma-separated, from: {', '.join(DEVICES)}; tpu checks torchax on a TPU against the CPU, or"
        " torchtpu where --configs names it (default: %(default)s)",
    )
    options.add_argument(
        "--seed", type=natural_int, default=0, help="first seed of a new run folder (default: %(default)s)"
    )
    options.add_argument(
        "--cuda-share", type=share, default=0.6, help="share of the seeds that run on the GPU (default: %(default)s)"
    )
    options.add_argument("--max-programs", type=positive_int, help="stop after this many programs")
    defaults = ", ".join(f"{seconds:g} for {family} programs" for family, seconds in FAMILY_TIMEOUT.items())
    options.add_argument(
        "--timeout",
        type=positive_float,
        help="seconds before a check counts as a timeout; a run waits this long for a check that hangs at its end"
        f" (default: {defaults})",
    )
    options.add_argument(
        "--configs",
        default="",
        help="compile every program under these comma-separated configurations, such as openvino,"
        " in place of the ones that each program picks; inductor-options draws a few options of Inductor for each"
        " program from its seed",
    )
    options.add_argument(
        "--all-templates",
        action="store_true",
        help="also generate the constructs of bugs found before that the running PyTorch still has",
    )
    return options


def build_parser() -> argparse.ArgumentParser:
    """Return the parser of the torchparity command line, one subparser per command."""
    parser = argparse.ArgumentParser(
        prog="torchparity", description="Find the PyTorch programs whose results change under torch.compile."
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)
    shared = campaign_options()

    sub.add_parser(
        "fuzz",
        parents=[shared],
        help="generate and check programs for a number of minutes",
        epilog=CAMPAIGN_EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    whole = sub.add_parser(
        "run",
        parents=[shared],
        help="fuzz for a number of minutes, then reduce, group, and triage the findings",
        epilog=CAMPAIGN_EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    whole.add_argument("--build", action="append", default=[], help=BUILD_HELP)
    whole.add_argument(
        "--reduce-minutes",
        type=positive_float,
        help="minutes for shrinking the findings after the fuzz minutes; without it, every chosen finding is shrunk",
    )

    check = sub.add_parser(
        "check",
        help="check one program file",
        description="Run one program file with and without torch.compile in a child process and list each difference.",
        epilog=CHECK_EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    check.add_argument("program", type=Path, help="a program file that defines fn and inputs(T)")
    check.add_argument(
        "--device", default="cpu", choices=tuple(DEVICES), help="the device of the check (default: %(default)s)"
    )
    check.add_argument(
        "--configs",
        default="aot_eager,inductor",
        help=f"comma-separated, from: {', '.join(CONFIGS)} (default: %(default)s);"
        " inductor-options:NAME=VALUE+NAME=VALUE sets the options of Inductor itself",
    )
    check.add_argument(
        "--invalid-inputs",
        action="store_true",
        help="also flag a compiled run that returns where the uncompiled run raises",
    )
    check.add_argument("--json", action="store_true", help="print the verdict as JSON")
    check.add_argument(
        "--timeout",
        type=positive_float,
        default=600.0,
        help="seconds before the check counts as a timeout (default: %(default)s)",
    )
    check.add_argument("--out", type=out_folder, help="save a finding in this folder, which reduce then shrinks")

    program = sub.add_parser(
        "program",
        help="print the program that a seed generates, as fuzz checks it",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    program.add_argument("--family", choices=FAMILIES, required=True, help="the family of programs")
    program.add_argument("--seed", type=natural_int, required=True, help="the seed, as in results.jsonl")
    program.add_argument(
        "--device", choices=tuple(DEVICES), default="cpu", help="the device that the seed ran on (default: %(default)s)"
    )

    summary = sub.add_parser(
        "summary", help="count the outcomes of a fuzzing run", formatter_class=argparse.RawDescriptionHelpFormatter
    )
    summary.add_argument("run", type=Path, help=RUN_HELP)

    reduce = sub.add_parser(
        "reduce",
        help="shrink every finding of a run to a short program",
        epilog=REDUCE_EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    reduce.add_argument("run", type=Path, help=RUN_HELP)
    reduce.add_argument(
        "--workers", type=positive_int, default=4, help="findings reduced at once, at most 4 (default: %(default)s)"
    )
    reduce.add_argument(
        "--limit", type=positive_int, help="reduce at most this many findings that have no reduction yet"
    )
    reduce.add_argument(
        "--all", action="store_true", help="reduce every finding, not only two of each group of the same difference"
    )

    group = sub.add_parser(
        "groups",
        help="list the reduced findings of a run by configuration, kind, section, and calls",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    group.add_argument("run", type=Path, help=RUN_HELP)

    val = sub.add_parser(
        "validate",
        help="check the programs of fixed PyTorch issues under the installed PyTorch",
        epilog=VALIDATE_EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    val.add_argument("--issue", type=int, action="append", help="only this issue number; may be given more than once")
    val.add_argument("--json", type=Path, help="also write the result to this file")
    val.add_argument("--verbose", action="store_true", help="also print what the checks of each issue wrote to stderr")

    bugs = sub.add_parser(
        "bugs",
        help="list the bugs found before and whether each PyTorch build still has them",
        epilog=BUGS_EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    bugs.add_argument("--build", action="append", default=[], help=BUILD_HELP)
    bugs.add_argument("--workers", type=positive_int, default=2, help="probe processes at once (default: %(default)s)")

    rep = sub.add_parser(
        "report",
        help="write a Markdown draft and a standalone script for a finding or its group",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    rep.add_argument("finding", type=Path, help="a finding folder, such as RUN/findings/python-cpu-7")
    rep.add_argument("--build", action="append", default=[], help=BUILD_HELP)

    tri = sub.add_parser(
        "triage",
        help="repeat, localize, and rerun the first finding of each group",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    tri.add_argument("run", type=Path, help=RUN_HELP)
    tri.add_argument(
        "--workers", type=positive_int, default=4, help="check processes at once, at most 4 (default: %(default)s)"
    )
    tri.add_argument("--build", action="append", default=[], help=BUILD_HELP)
    tri.add_argument(
        "--devices",
        default="cpu,cuda",
        help="the devices to rerun a finding on, where this machine has them (default: %(default)s)",
    )
    add_gui_parser(sub)
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run the torchparity command line."""
    # Inductor would start a compile process per CPU in each worker, probe, and preflight child of a command.
    os.environ.setdefault("TORCHINDUCTOR_COMPILE_THREADS", "1")
    if isinstance(sys.stdout, io.TextIOWrapper):
        # A program may raise or return text that UTF-8 cannot encode, such as half of a surrogate pair.
        sys.stdout.reconfigure(errors="backslashreplace")
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "gui":
        return run_gui(parser, args)
    if args.command in RUN_COMMANDS and not (args.run / "results.jsonl").is_file():
        parser.error(f"{args.run} is not a run folder with results.jsonl")
    if args.command in RUN_COMMANDS:
        note = build_note(args.run)
        if note:
            print(note, flush=True)
    try:
        with stop_signals():
            return run_command(parser, args)
    except (RunBusy, RunFolderUnusable) as exc:
        print(exc, file=sys.stderr)
        return 1
    except PreflightFailed as exc:
        print(f"this machine cannot run the checks:\n{exc}", file=sys.stderr)
        return EXIT_CODES["environment"]
    except KeyboardInterrupt as exc:
        saved = "; the results finished so far are saved; run the same command to continue"
        print("interrupted" + (saved if args.command in RESUMED_COMMANDS else ""), flush=True)
        return 128 + (exc.args[0] if exc.args else signal.SIGINT)


def run_command(parser: argparse.ArgumentParser, args: argparse.Namespace) -> int:
    """Run the command that the parsed arguments name."""
    if args.command == "run":
        return run_all(parser, args)
    if args.command == "fuzz":
        campaign(*campaign_arguments(parser, args))
        return 0
    if args.command == "check":
        problem = program_problem(args.program)
        if problem:
            parser.error(problem)
        names = [n for n in args.configs.split(",") if n]
        if not names:
            parser.error(f"--configs names no configuration; known: {', '.join(CONFIGS)}")
        try:
            configs = resolve_configs(names, args.device)
        except ValueError as exc:
            parser.error(str(exc))
        if not configs:
            parser.error(f"none of the configurations {', '.join(names)} runs on {args.device}")
        if not DEVICES[args.device]():
            parser.error(f"this machine lacks the requested device: {unavailable(args.device)}")
        try:
            lock = lock_run(args.out, "check") if args.out is not None else None
        except RunBusy as exc:
            parser.error(str(exc))
        try:
            return check_command(args, [c.name for c in configs])
        finally:
            if lock is not None:
                lock.close()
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
        with lock_run(args.run, "reduce"):
            reduce_run(args.run, min(args.workers, 4), args.limit, per_group=None if args.all else PER_GROUP)
        print(
            f"saved reduced.py and repro.py in each reduced finding folder; next: torchparity groups {quoted(args.run)}"
        )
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
        known = {facts["issue"] for _, facts in fixed_issue_programs()}
        unknown = sorted(set(args.issue or ()) - known)
        if unknown:
            parser.error(
                f"no program for issue {', '.join(map(str, unknown))}; known: {', '.join(map(str, sorted(known)))}"
            )
        if args.json is not None and (args.json.is_dir() or not args.json.parent.is_dir()):
            parser.error(f"--json needs a file in an existing folder; {args.json} is none")
        result = validate(issues=set(args.issue) if args.issue else None)
        print_validation(result, args.json, verbose=args.verbose)
        return 1 if any(row["flagged"] for row in result["rows"]) else 0
    if args.command == "report":
        return write_finding_report(parser, args)
    if args.command == "triage":
        try:
            builds = {name: build["paths"] for name, build in resolve_builds(args.build).items()}
        except ValueError as exc:
            parser.error(str(exc))
        devices = checked_devices(parser, args.devices)
        with lock_run(args.run, "triage"):
            triage_groups(args.run, min(args.workers, 4), builds, devices=devices)
        print(f"saved triage.json in the first folder of each group and {args.run / 'groups.json'}")
        return 0
    return 2


def campaign_arguments(parser: argparse.ArgumentParser, args: argparse.Namespace) -> tuple:
    """Return the arguments of campaign from the options that fuzz and run share, or end with a usage error."""
    devices = checked_devices(parser, args.devices, args.family)
    family = (read_json(args.out / RUN_RECORD) or {}).get("family", args.family)
    if family != args.family:
        parser.error(f"{args.out} holds a run of the {family} family; pick another --out, or --family {family}")
    configs = tuple(c for c in args.configs.split(",") if c)
    try:
        usable = [device for device in devices if resolve_configs(list(configs), device)]
    except ValueError as exc:
        parser.error(str(exc))
    if configs and not usable:
        parser.error(f"none of the configurations {', '.join(configs)} runs on {', '.join(devices)}")
    return (
        args.family,
        args.out,
        args.workers,
        args.minutes,
        devices,
        args.seed,
        args.cuda_share,
        args.max_programs,
        args.all_templates,
        configs,
        args.timeout,
    )


def checked_devices(parser: argparse.ArgumentParser, text: str, family: str | None = None) -> tuple[str, ...]:
    """Return the available devices of a --devices value that a family can use, or end with a usage error."""
    try:
        devices = requested_devices(text)
    except ValueError as exc:
        parser.error(str(exc))
    if family is None:
        return devices
    usable = family_devices(family, devices)
    if not usable:
        parser.error(f"the {family} family runs only on {', '.join(FAMILY_DEVICES[family])}")
    if "tpu" in usable and len(usable) > 1:
        parser.error("--devices takes tpu alone, since a check on a TPU also runs the program on the CPU")
    return usable


def program_problem(path: Path) -> str | None:
    """Return why a file is not a program that check can run, or None."""
    if not path.is_file():
        return f"no such program file: {path}"
    try:
        tree = ast.parse(path.read_text(), str(path))
    except OSError as exc:
        return f"cannot read {path}: {exc.strerror}"
    except UnicodeDecodeError:
        return f"{path} is not a text file in UTF-8; a program file holds Python code"
    except SyntaxError as exc:
        return f"{path} is not valid Python: {exc}"
    names = {getattr(node, "name", None) for node in tree.body}
    names |= {
        t.id for node in tree.body if isinstance(node, ast.Assign) for t in node.targets if isinstance(t, ast.Name)
    }
    if not names & {"fn", "build", "Model"}:
        return f"{path} defines no fn to check; a program file defines fn, build(), or a class Model"
    if not names & {"inputs", "scenario"}:
        return (
            f"{path} defines no inputs(T); a program file defines inputs(T), which returns the arguments of fn, "
            "as the example of the README shows"
        )
    return None


def check_command(args: argparse.Namespace, configs: list[str]) -> int:
    """Check a program file, print its verdict, save a finding under --out, and return the exit code."""
    result = check_file(args.program, args.device, configs, args.invalid_inputs, args.timeout)
    verdict = result["verdict"]
    if args.json:
        print(json.dumps(verdict, indent=2))
    else:
        print_verdict(verdict)
    problems = machine_problems(verdict)
    if problems:
        print("the machine, not the program, caused the errors:\n" + "\n".join(problems), file=sys.stderr)
        return EXIT_CODES["environment"]
    if args.out is not None:
        save_check(args.out, result)
    return EXIT_CODES.get(verdict["status"], 3)


def machine_problems(verdict: dict) -> list[str]:
    """Return a line for each configuration whose compile error a trivial program on the same device repeats."""
    failed = tuple(dict.fromkeys(f["config"] for f in verdict.get("findings", []) if f["kind"] == "error"))
    if not failed:
        return []
    failures = failed_pairs(required_pairs((verdict["device"],), failed))
    return [problem_line(key, error) for key, error in failures.items()]


def check_file(path: Path, device: str, configs: list[str], invalid_inputs: bool, timeout: float) -> dict:
    """Check a program file in a child process, which reports a hang or a crash with the run in progress."""
    source = path.read_text()
    # Programs of the same file name from different folders get their own finding folders.
    digest = hashlib.sha256(source.encode()).hexdigest()[:8]
    job = {
        "id": 0,
        "source": source,
        "name": path.stem,
        "family": "check",
        # The seed names the finding folder, which stands in shell commands and in addresses of the interface.
        "seed": f"{re.sub(r'[^A-Za-z0-9._-]+', '-', path.stem)}-{digest}",
        "device": device,
        "configs": configs,
        "invalid_inputs": invalid_inputs,
        "timeout": timeout,
    }
    results: list[dict] = []
    start = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="torchparity-check-") as folder:
        pool = WorkerPool(1, Path(folder), timeout)
        try:
            pool.run(iter([job]), results.append)
        finally:
            pool.close()
    result = results[0]
    result["verdict"].setdefault("seconds", time.perf_counter() - start)
    return result


def save_check(out: Path, result: dict) -> None:
    """Save the finding of a check in a run folder that reduce reads, or say that there is none."""
    verdict = result["verdict"]
    folder = save_result(out, result)
    if folder is None:
        print(f"nothing saved: the status {verdict['status']} is not a finding")
        return
    flagged = sorted({f["config"] for f in verdict.get("findings", []) if f["kind"] != "error"})
    record = {
        "family": result["family"],
        "seed": result["seed"],
        "device": result["device"],
        "status": verdict["status"],
        "seconds": result.get("seconds"),
        "configs": flagged,
        "severity": "gross" if any(f.get("severity") == "gross" for f in verdict["findings"]) else "",
        "folder": str(folder.relative_to(out)),
    }
    with open_results(out) as results:
        results.write(json.dumps(record) + "\n")
    if verdict["status"] == "timeout":
        print(f"saved {folder}; check it again with more time: {recheck_command(folder)}")
    else:
        print(f"saved {folder}; shrink it with: torchparity reduce {quoted(out)}")


def run_all(parser: argparse.ArgumentParser, args: argparse.Namespace) -> int:
    """Fuzz, reduce, group, and triage with other builds, then name the command that writes each new report."""
    arguments = campaign_arguments(parser, args)
    devices = arguments[4]
    try:
        builds = {name: build["paths"] for name, build in resolve_builds(args.build).items()}
    except ValueError as exc:
        parser.error(str(exc))
    workers = min(args.workers, 4)
    campaign(*arguments)
    with lock_run(args.out, "run"):
        reduce_run(args.out, workers, minutes=args.reduce_minutes)
        complete_reductions(args.out, workers)
        if builds:
            # A finding of a TPU is compared with torchax on the CPU.
            triage_groups(args.out, workers, builds, devices=("cpu", "tpu") if "tpu" in devices else devices)
    groups = group_findings(args.out)
    new = [g for g in groups if not g["bug"]]
    known = counted(len(groups) - len(new), "group")
    if len(new) < len(groups):
        print(f"{known} of bugs found before; torchparity groups {quoted(args.out)} lists every group")
    if not new:
        print(f"no new group in {args.out}")
        return 0
    print(f"{len(new)} new {'group' if len(new) == 1 else 'groups'}; each command below writes the report of one:")
    for g in new:
        print(f"  {g['count']:3d}  {g['stage']} {g['kind']} {g['cause'] or '-'}")
        folder = quoted(args.out / g["folders"][0])
        print(f"       torchparity report {folder}" + "".join(f" --build {quoted(b)}" for b in args.build))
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
        try:
            report = write_report(args.finding, builds)
        except ValueError as exc:
            parser.error(str(exc))
    print(
        f"saved {report} and {report.parent / SCRIPT}; next: PYTHONHASHSEED=0 python {quoted(report.parent / SCRIPT)}"
    )
    return 0


def print_verdict(verdict: dict) -> None:
    """Print a verdict as one line per difference, compile error, or skipped configuration."""
    print(f"{verdict['status']} on {verdict['device']} in {verdict['seconds']:.1f} s")
    if verdict["status"] in ("crash", "timeout"):
        cause = f"died with {verdict['eager_error']}" if verdict["status"] == "crash" else "ran out of time"
        print(f"  the check process {cause} during the {verdict.get('stage') or 'first'} run")
    elif verdict["status"] == "environment":
        print(f"  {verdict.get('eager_error') or 'the machine failed the check'}")
    elif verdict.get("eager_error"):
        print(f"  the uncompiled run raised {verdict['eager_error']}")
    if verdict.get("random"):
        print("  the program draws random numbers; fallback_random gives Inductor those of the uncompiled run")
    for name, parts in verdict.get("compiled", {}).items():
        graphs, breaks = parts["graphs"], parts["graph_breaks"]
        print(f"  {name:<12} compiled {counted(graphs, 'graph')} with {counted(breaks, 'graph break')}")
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
    timeouts = timeout_folders(run)
    if timeouts:
        print(timeout_line(timeouts))
    for g in found:
        print(f"{g['count']:4d}  {g['stage']}  {g['kind']}  {g['cause'] or '-'}  {g['folders'][0]}")
        if g["bug"]:
            print(f"      found before: {g['bug']}, {g['title']}")
    if not found:
        if len(finding_folders(run)) > len(timeouts) or not timeouts:
            print(f"no reduced finding yet; next: torchparity reduce {quoted(run)}")
        return 0
    print(f"{counted(len(known), 'group')} of bugs found before, {len(found) - len(known)} new")
    first = next((g for g in found if not g["bug"]), found[0])
    folder = quoted(run / first["folders"][0])
    print(f"next: torchparity triage {quoted(run)}, or torchparity report {folder}")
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
    return 1 if any(state == PRESENT for state in states.values()) else 0


def print_summary(run: Path) -> int:
    """Print the outcome counts of a fuzzing run and the folder of each finding, by kind."""
    records = latest_records(read_results(run))
    statuses = Counter(r["status"] for r in records)
    print(f"{len(records)} programs: " + ", ".join(f"{k} {v}" for k, v in statuses.most_common()))
    if statuses["environment"]:
        print(
            f"failed by the machine, such as a lack of memory: {statuses['environment']}; "
            "the same fuzz command checks them again"
        )
    mismatches = [r for r in records if r["status"] == "mismatch"]
    by_config = Counter(c for r in mismatches for c in {without_options(c) for c in r.get("configs", [])})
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
    timeouts = timeout_folders(run)
    if timeouts:
        print(timeout_line(timeouts))
    folders = [run / r["folder"] for r in records if r.get("folder") and r["status"] != "timeout"]
    if any(reduction_of(folder) is None for folder in folders):
        print(f"next: torchparity reduce {quoted(run)}")
    elif folders:
        print(f"next: torchparity groups {quoted(run)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

import re
from pathlib import Path

from torchparity.child_check import KILL_CODES, check_in_child
from torchparity.compile_configs import resolve_configs
from torchparity.reduce import CRASH, Target
from torchparity.run_folder import read_json, write_json

CRASH_CONFIGS = ("eager", "aot_eager", "aot_eager_decomp_partition", "inductor", "inductor-dynamic")
UNCOMPILED = "uncompiled"


def localize_crash(source: str, device: str, expected_exit: int | None = None) -> dict:
    """Rerun a program that crashed its worker, without compilation and under each configuration, each in a child.

    Return the outcome of each run and the first one that dies, with its signal and the innermost frames of
    the stack that the fault handler printed. A run counts as the crash only when it dies with expected_exit,
    the exit code of the worker that crashed first, when that is known.
    """
    names = [config.name for config in resolve_configs(list(CRASH_CONFIGS), device)]
    items = [{"source": source, "device": device, "config": None}]
    items += [{"source": source, "device": device, "config": name} for name in names]
    build, results = check_in_child(items)
    runs = {
        name: {k: result.get(k) for k in ("status", "signal", "exit", "frames", "detail") if result.get(k) is not None}
        for name, result in zip([UNCOMPILED, *names], results, strict=False)
    }
    first = next(
        (
            name
            for name, run in runs.items()
            if run.get("status") == "crash" and expected_exit in (None, run.get("exit"))
        ),
        None,
    )
    record = {"torch": build.get("torch"), "runs": runs, "config": first}
    if first is not None:
        record.update(signal=runs[first].get("signal", ""), exit=runs[first].get("exit"), frames=runs[first]["frames"])
    return record


def crash_record(folder: Path, device: str, worker_error: str | None = None) -> dict:
    """Return the localization of a saved crash, running it once and saving crash.json on the first call.

    A worker killed by SIGKILL ran out of memory, likely; its program is not rerun and gives no crash finding.
    """
    saved = read_json(folder / "crash.json")
    if saved is not None:
        return saved
    found = re.fullmatch(r"worker exit code (-?\d+)", worker_error or "")
    expected = int(found.group(1)) if found else None
    if expected in KILL_CODES:
        record = {"killed": True, "config": None, "detail": "killed, likely out of memory"}
    else:
        print(f"rerunning the crash {folder.name} without compilation and under each configuration", flush=True)
        record = localize_crash((folder / "program.py").read_text(), device, expected)
    write_json(folder / "crash.json", record)
    return record


def crash_target(record: dict, device: str) -> Target | None:
    """Return the target of a reduction that keeps the process dying with the same signal, or None."""
    config = record.get("config")
    if config is None or record.get("exit") is None:
        return None
    # A crash of the uncompiled run shows under every configuration; the eager backend is the cheapest.
    return Target("eager" if config == UNCOMPILED else config, device, CRASH + signal_name(record), True, "", "")


def signal_name(record: dict) -> str:
    """Return the name of the signal of a crash record, or its exit code when no signal ended it."""
    return record.get("signal") or f"exit {record.get('exit')}"

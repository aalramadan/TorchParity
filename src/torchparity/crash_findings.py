import re
from pathlib import Path

from torchparity.child_check import KILL_CODES, check_in_child
from torchparity.compile_configs import find_config, resolve_configs
from torchparity.reduce import CRASH, Target
from torchparity.run_folder import read_json, write_json
from torchparity.tensor_inputs import tensor_device

CRASH_CONFIGS = ("eager", "aot_eager", "aot_eager_decomp_partition", "inductor", "inductor-dynamic")
UNCOMPILED = "uncompiled"


def crash_configs(device: str, stage: str | None = None) -> list[str]:
    """Return the configurations that rerun a crash: those of CRASH_CONFIGS and the one that the worker ran."""
    names = list(CRASH_CONFIGS)
    if stage and find_config(stage) and stage not in names:
        names.append(stage)
    return [config.name for config in resolve_configs(names, device)]


def localize_crash(source: str, device: str, expected_exit: int | None = None, stage: str | None = None) -> dict:
    """Rerun a program that crashed its worker, without compilation and under each configuration, each in a child.

    Return the outcome of each run and the first one that dies, with its signal and the innermost frames of
    the stack that the fault handler printed. A run counts as the crash only when it dies with expected_exit,
    the exit code of the worker that crashed first, when that is known. The stage, the run that the worker
    was in, adds its configuration.
    """
    names = crash_configs(device, stage)
    items = [{"source": source, "device": tensor_device(device, names), "config": None}]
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


def crash_record(folder: Path, device: str, worker_error: str | None = None, stage: str | None = None) -> dict:
    """Return the localization of a saved crash, running it once and saving crash.json on the first call.

    A worker killed by SIGKILL ran out of memory, likely; its program is not rerun and gives no crash finding.
    A crash.json that lacks the run of a configuration to rerun, as one saved by an earlier version, is redone.
    """
    saved = read_json(folder / "crash.json")
    if saved is not None and (saved.get("killed") or set(crash_configs(device, stage)) <= set(saved.get("runs", {}))):
        return saved
    found = re.fullmatch(r"worker exit code (-?\d+)", worker_error or "")
    expected = int(found.group(1)) if found else None
    if expected in KILL_CODES:
        record = {"killed": True, "config": None, "detail": "killed, likely out of memory"}
    else:
        print(f"rerunning the crash {folder.name} without compilation and under each configuration", flush=True)
        record = localize_crash((folder / "program.py").read_text(), device, expected, stage)
    write_json(folder / "crash.json", record)
    return record


def crash_target(record: dict, device: str) -> Target | None:
    """Return the target of a reduction that keeps the process dying with the same signal, or None.

    The section of the target is uncompiled for a crash of the uncompiled run, and empty otherwise.
    """
    config = record.get("config")
    if config is None or record.get("exit") is None:
        return None
    if config == UNCOMPILED:
        # A crash of the uncompiled run shows under every configuration; the eager backend is the cheapest.
        return Target("eager", device, CRASH + signal_name(record), True, UNCOMPILED, "")
    return Target(config, device, CRASH + signal_name(record), True, "", "")


def signal_name(record: dict) -> str:
    """Return the name of the signal of a crash record, or its exit code when no signal ended it."""
    return record.get("signal") or f"exit {record.get('exit')}"

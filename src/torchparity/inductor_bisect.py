"""Names the pass, the lowering, or the option of Inductor that causes a difference, with the bisector of PyTorch."""

import os
import re
import sys
from dataclasses import asdict, replace

from torch._inductor import compiler_bisector
from torch._inductor.compiler_bisector import BisectionResult, BisectSubsystem, CompilerBisector, ConfigChange

from torchparity.check_program import check_program
from torchparity.child_check import check_in_child, config_fields, item_configs, main
from torchparity.compile_configs import Config
from torchparity.program_loader import Program
from torchparity.reduce import CRASH, Target, matching_difference

BISECT_MODULE = "torchparity.inductor_bisect"
BISECT_SECONDS = 900.0
DECOMPOSITIONS = "aot_eager_decomp_partition"
PARTS = {"lowerings": "lowering of", "decomposition": "decomposition of"}
OPERATOR = re.compile(r"<OpOverload\(op='([^']*)', overload='([^']*)'\)>")
CRASHES = "a crash ends the process that would bisect it"
NOT_REPEATED = "the difference did not repeat in the process of the bisection"
NONDETERMINISTIC = "the program is nondeterministic"
NO_SUBSYSTEM = "no pass, option, or lowering that the bisector turns off removes the difference"
UNSTABLE = "the difference does not follow the part that the bisector named"


class UnsettledError(Exception):
    """The bisection of a program cannot name a cause; the message says why."""


def bisect_backend(backends: dict[str, bool]) -> str | None:
    """Return the backend to bisect for a triaged finding, or None where Inductor does not show it first."""
    if not backends.get("inductor") or backends.get("eager") or backends.get("aot_eager"):
        return None
    return DECOMPOSITIONS if backends.get(DECOMPOSITIONS) else "inductor"


def bisect_in_child(source: str, target: Target, config: Config, backend: str, timeout: float = BISECT_SECONDS) -> dict:
    """Bisect a finding in a process of its own and return the subsystem, its number, and the text that names it.

    A result without a cause holds the reason in its field unsettled.
    """
    if target.kind.startswith(CRASH):
        return cause(unsettled=CRASHES)
    item = {
        "source": source,
        "device": target.device,
        "config": config_fields(replace(config, name=target.config)),
        "backend": backend,
        "target": asdict(target),
    }
    _, (result,) = check_in_child([item], timeout=timeout, module=BISECT_MODULE)
    if result.get("status") == "timeout":
        return cause(unsettled=f"the bisection did not end within {timeout:g} s")
    return result if "subsystem" in result else cause(unsettled=result.get("detail", "the bisection failed"))


def cause(
    subsystem: str | None = None,
    number: int | None = None,
    text: str | None = None,
    option: str | None = None,
    unsettled: str | None = None,
) -> dict:
    """Return the fields of a triage that name a cause inside Inductor, or that say why there is none."""
    return {"subsystem": subsystem, "number": number, "text": text, "option": option, "unsettled": unsettled}


def cause_text(result: dict) -> str:
    """Return the sentence part that names the cause of a finding inside Inductor, or why there is none."""
    if result.get("unsettled"):
        return f"no cause found inside Inductor: {result['unsettled']}"
    option = result.get("option")
    if result["number"] is None:
        return f"the option {option} removes the difference"
    what = PARTS.get(result["subsystem"], "pass")
    number = f"number {result['number']} of {result['subsystem']}"
    text = f"the difference starts with the {what} {result['text']} ({number})"
    return text + (f", and the option {option} removes it" if option else "")


class Bisection:
    """The bisection of one program, judged by the check of torchparity."""

    def __init__(self, item: dict):
        self.program = Program(item["source"], "program")
        self.target = Target(**{**item["target"], "clean": tuple(item["target"]["clean"])})
        (self.config,) = item_configs(item)
        self.backend = item["backend"]

    def gone(self) -> bool:
        """Check the program once and return whether the difference is gone and the program compiles."""
        invalid_inputs = self.target.kind == "accepts-invalid"
        verdict = check_program(
            self.program, self.target.device, [self.config], invalid_inputs=invalid_inputs
        ).to_dict()
        if verdict["status"] == "nondeterministic":
            raise UnsettledError(NONDETERMINISTIC)
        # A part of Inductor whose absence breaks the compilation is no cause of the difference.
        failed = any(f.get("kind") == "error" for f in verdict["findings"])
        return not failed and matching_difference(verdict, self.target) is None

    def gone_with(self, subsystem: str = "", last: int = 0) -> bool:
        """Check the program with the applications of a subsystem after the last one turned off."""
        set_bisect_variables(self.backend, subsystem, last)
        CompilerBisector.bisection_enabled = True
        CompilerBisector.reset_counters()
        return self.gone()

    def run(self) -> dict:
        """Return the cause that the bisector names, confirmed by a check with it and one without it."""
        if self.gone_with():
            raise UnsettledError(NOT_REPEATED)
        found = self.search()
        if found is None or found.subsystem is None:
            raise UnsettledError(NO_SUBSYSTEM)
        option = option_text(self.backend, found.subsystem)
        if option:
            # An option removes the difference without a name for its place, which the numbered parts give.
            compiler_bisector.BACKENDS[self.backend] = [
                s for s in compiler_bisector.BACKENDS[self.backend] if isinstance(s, BisectSubsystem)
            ]
            numbered = self.search()
            if numbered is None or numbered.subsystem is None:
                return cause(found.subsystem, option=option)
            found = numbered
        number = found.bisect_number or 0
        subsystem = found.subsystem or ""
        if self.gone_with(subsystem, number) or not self.gone_with(subsystem, number - 1):
            raise UnsettledError(UNSTABLE)
        name = OPERATOR.sub(r"\1.\2", found.debug_info or "without a name")
        return cause(subsystem, number, name, option)

    def search(self) -> BisectionResult | None:
        """Run the bisector of PyTorch on the backend that shows the difference."""
        set_bisect_variables(self.backend)
        return CompilerBisector.do_bisect(self.gone)


def set_bisect_variables(backend: str, subsystem: str = "", last: int = 0) -> None:
    """Set the variables of the bisector, which reads each of them once and keeps the value."""
    values = {"BACKEND": backend, "SUBSYSTEM": subsystem, "MAX": str(last) if subsystem else ""}
    os.environ.update({f"TORCH_BISECT_{name}": value for name, value in values.items()})
    compiler_bisector.get_env_val.cache_clear()


def option_text(backend: str, subsystem: str) -> str | None:
    """Return an option of a backend as name=value when the subsystem is such an option, or None."""
    found = CompilerBisector.get_subsystem_object(backend, subsystem)
    return f"{found.config_field}={found.config_value}" if isinstance(found, ConfigChange) else None


def bisect_item(item: dict) -> dict:
    """Bisect the program of an item and return its cause, or the reason why there is none."""
    try:
        return Bisection(item).run()
    except UnsettledError as exc:
        return cause(unsettled=str(exc))
    except Exception as exc:
        return cause(unsettled=f"the bisector raised {type(exc).__name__}: {str(exc).partition(chr(10))[0]}")


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:], bisect_item))

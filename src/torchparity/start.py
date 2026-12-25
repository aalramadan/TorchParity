"""Start the command line, which ends without a traceback when Ctrl+C comes while PyTorch still loads."""

import importlib
import signal


def main() -> int:
    """Load the command line, which imports PyTorch, and run it."""
    try:
        cli = importlib.import_module("torchparity.cli")
    except KeyboardInterrupt:
        return 128 + signal.SIGINT
    return cli.main()

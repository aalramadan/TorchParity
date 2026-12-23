from collections.abc import Collection


def jax_platforms(device: str) -> str:
    """Return the platforms that JAX may open in a process that checks programs on a device.

    JAX opens every accelerator that it finds, and a TPU serves one process at a time.
    """
    return "tpu,cpu" if device == "tpu" else "cpu"


def usable_workers(workers: int, devices: Collection[str]) -> int:
    """Return how many of the requested worker processes can check programs on the devices at once."""
    return 1 if "tpu" in devices else workers

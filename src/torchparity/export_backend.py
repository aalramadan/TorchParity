import torch


def export_backend(graph, example_inputs):
    """Run a graph of Dynamo as its exported program, lowered to the core ATen operators like a deployed model."""
    program = torch.export.export(graph, tuple(example_inputs), strict=False).run_decompositions()
    return program.module()

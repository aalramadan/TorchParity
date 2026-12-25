"""Draws options of Inductor that must not change results, and writes them into the name of a configuration."""

import ast
import random
from typing import Any

import torch._inductor.config

OPTIONS_CONFIG = "inductor-options"
MOST_OPTIONS = 4

Options = tuple[tuple[str, Any], ...]

# Options of the accuracy (numerics, use_fast_math, emulate_precision_casts) or of output strides (pad_outputs) stay
# out, as do those that need another tool (cuda_backend, cutlass) or that GCC refuses (cpp.force_inline_kernel).
SAFE_OPTIONS: dict[str, tuple] = {
    "pattern_matcher": (False,),
    "joint_graph_constant_folding": (False,),
    "constant_and_index_propagation": (False,),
    "permute_fusion": (True,),
    "aggressive_fusion": (True,),
    "max_fusion_size": (1, 4),
    "loop_ordering_after_fusion": (False,),
    "loop_index_inversion_in_fusion": (False,),
    "loop_reindexing_after_fusion": (False,),
    "expand_dimension_for_pointwise_nodes": (True,),
    "pick_loop_orders": (False,),
    "reorder_for_locality": (False,),
    "reorder_for_peak_memory": (False,),
    "inplace_buffers": (False,),
    "allow_buffer_reuse": (False,),
    "reinplace_whenever_possible": (True,),
    "layout_optimization": (False,),
    "comprehensive_padding": (False,),
    "disable_padding_cpu": (False,),
    "use_dce": (False,),
    "dce": (True,),
    "delay_realize_cheap_outputs": (False,),
    "realize_reads_threshold": (1, 100),
    "realize_opcount_threshold": (1, 1000),
    "realize_acc_reads_threshold": (1, 100),
    "split_reductions": (False,),
    "var_std_reduction_dedup": (True,),
    "optimize_scatter_upon_const_tensor": (False,),
    "always_keep_tensor_constants": (True,),
    "force_pointwise_cat": (True,),
    "max_pointwise_cat_inputs": (0, 64),
    "cat_fuse_computed_input_copies": (True,),
    "avoid_modular_indexing": (True,),
    "compute_all_bounds": (True,),
    "conv_1x1_as_mm": (True,),
    "cpp.simdlen": (1, 256),
    "cpp.enable_loop_tail_vec": (False,),
    "cpp.max_horizontal_fusion_size": (1,),
    "cpp.no_redundant_loops": (False,),
    "cpp.dynamic_threads": (True,),
    "cpp.min_chunk_size": (1,),
    "cpp.fallback_scatter_reduce_sum": (False,),
    "cpp.enable_tiling_heuristics": (False,),
    "cpp.weight_prepack": (False,),
}


def draw_options(seed: int | str) -> Options:
    """Return one to MOST_OPTIONS options with values other than the defaults, the same ones for the same seed."""
    rng = random.Random(f"{OPTIONS_CONFIG}-{seed}")
    known = torch._inductor.config.get_config_copy()
    drawn = rng.sample([name for name in SAFE_OPTIONS if name in known], rng.randint(1, MOST_OPTIONS))
    return tuple((name, rng.choice(SAFE_OPTIONS[name])) for name in sorted(drawn))


def options_name(options: Options) -> str:
    """Return the name of the configuration with these options, such as inductor-options:use_dce=False."""
    return f"{OPTIONS_CONFIG}:" + "+".join(option_texts(options))


def named_options(name: str) -> Options | None:
    """Return the options that the name of a configuration holds, or None for any other name."""
    config, _, text = name.partition(":")
    pairs = [item.partition("=") for item in text.split("+")]
    if config != OPTIONS_CONFIG or not all(option and value for option, _, value in pairs):
        return None
    return tuple((option, _value(value)) for option, _, value in pairs)


def with_drawn_options(names: list[str], seed: int | str) -> list[str]:
    """Replace the configuration that draws its options by the one that names the options drawn for a seed."""
    return [options_name(draw_options(seed)) if name == OPTIONS_CONFIG else name for name in names]


def option_texts(options: Options) -> list[str]:
    """Return each option as name=value."""
    return [f"{name}={value}" for name, value in options]


def options_text(needed: list[str]) -> str:
    """Return the sentence part that says which drawn options a difference needs."""
    if not needed:
        return "Inductor shows the difference without the drawn options too"
    return f"the difference needs the {'option' if len(needed) == 1 else 'options'} {', '.join(needed)}"


def without_options(name: str) -> str:
    """Return the name of a configuration without its drawn options."""
    return name.partition(":")[0]


def _value(text: str) -> Any:
    try:
        return ast.literal_eval(text)
    except (ValueError, SyntaxError):
        return text

from onnx_passes.passes.base import Sequential

from onnx_passes.passes import reorder
from onnx_passes.passes import fold_constants

from onnx_passes.passes.normalize import anf

from onnx_passes.passes.multithreshold import convert
from onnx_passes.passes.multithreshold import absorb
from onnx_passes.passes.multithreshold import normalize
from onnx_passes.passes.multithreshold import fuse
from onnx_passes.passes.multithreshold import decompose
from onnx_passes.passes.multithreshold import single


class ConvertToMultiThresholds_v1(Sequential):
    """Convert suitable subgraphs to MuliThreshold representation.

    The result of this pass is *not yet* a MultiThreshold custom operator, but
    rather the unnormalized/inlined representation based on ReduceSum.

    This representation is more suitable to be combined and looped with more
    generic optimizations, such as reordering and elimination passes, before
    normalizing the resulting subgraphs to MultiThreshold operators.
    """

    passes = [
        reorder,
        convert,
        absorb
    ]

    exhaustive = True


class OptimizeMultiThresholds_v1(Sequential):
    """Optimize boolean subgraphs in algebraic normal form via reordering."""

    passes = [
        anf,
        reorder,
        absorb,
        anf
    ]


class NormalizeMultiThresholds_v1(Sequential):
    """Normalize suitable subgraphs to optimized MultiThreshold operators.

    The resulting MultiThreshold operators are in their generalized form, i.e.,
    they can represent arbitrarily weighted/directed steps, as well as arbitrary
    parameter dimensions including multi-directional broadcasting.
    """

    passes = [
        normalize,
        fuse,
        reorder
    ]

    exhaustive = True


class FinalizeMultiThresholds_v1(Sequential):
    """Infer MultiThreshold operators from remaining bare unit steps.

    Single steps, e.g., from bipolar quantizers, lose their threshold reduction
    during conversion and optimization and are not picked up by normalization.
    Must run after normalization, as the single-step inference would otherwise
    also match the steps inside not yet normalized multi-threshold subgraphs.
    """

    passes = [
        single,
        # Fold the threshold parameter reshaping into the constant thresholds
        fold_constants
    ]


class CompileToMultiThresholds_v1(Sequential):
    """Compile quantized activation paths to MultiThreshold functions.

    Composes a default pass sequence covering the most common compilation flow
    of converting, optimizing and normalizing MuliThreshold operators:

    1. Threshold conversion from Round and repeated, absorbing of functions into
       comparisons and reordering to enable more absorption passes.
    2. Threshold optimization in algebraic normal form (ANF) by repeated reorder
       passes and output normalization to ANF.
    3. Threshold normalization from ANF to fused MultiThreshold custom operator
       and specific optimizations: sorting, deduplication, elimination of dead
       thresholds and parameter tensor unbroadcasting.
    4. Single-step finalization inferring MultiThreshold operators from bare
       unit steps left over after normalization, e.g., from bipolar quantizers.

    See https://arxiv.org/abs/2610.21825
    """

    passes = [
        ConvertToMultiThresholds_v1,
        OptimizeMultiThresholds_v1,
        NormalizeMultiThresholds_v1,
        FinalizeMultiThresholds_v1
    ]

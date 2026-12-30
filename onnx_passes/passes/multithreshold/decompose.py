from onnx_passes.base import Sequential
from onnx_passes.rewrite import RewriteRule
from onnx_passes.verify import Verify, tolerance

from onnx_passes.ops import DOMAIN as CUSTOM_DOMAIN

import onnx_ir as ir
import numpy as np

import math


@tolerance
class ExtractCommonMultiThresholdSign_v1(RewriteRule, Verify):
    """Extract common sign along thresholding axis from step weights."""

    @staticmethod
    def pattern(op, x, thresholds, weights):
        return op.MultiThreshold(x, thresholds, weights, _domain=CUSTOM_DOMAIN)

    @staticmethod
    def check(context, x, thresholds, weights):
        if (weights := ir.convenience.get_const_tensor(weights)) is None:
            return False

        weights = weights.numpy()

        if weights.ndim < 1:
            return False

        if np.all(weights >= 0):
            return False

        return np.all(np.abs(weights) * np.sign(weights[..., :1]) == weights)

    @staticmethod
    def rewrite(op, x, thresholds, weights):
        # Extract constant parameter tensors as NumPy arrays: according to the
        # match conditions these are never None and safe to access.
        weights = ir.convenience.get_const_tensor(weights).numpy()  # noqa

        # Separate absolute value and common sign of the step direction weights
        # and insert sign as multiplication following the threshold operator.
        sign = op.Constant(value=ir.tensor(np.sign(weights[..., 0])))
        weights = op.Constant(value=ir.tensor(np.abs(weights)))

        return op.Mul(
            op.MultiThreshold(
                x, thresholds, weights, _domain=CUSTOM_DOMAIN
            ),
            sign
        )


@tolerance
class DecomposeIntoUnitStepsMultiThresholds_v1(RewriteRule, Verify):
    """Decompose non-unit step multithreshold functions.

    Each MultiThreshold function is rewritten as a sum over positive or negative
    unit steps (zero steps are also allowed).

    To achieve this, a common factor is extracted and thresholds are replicated
    according to multiplicity.
    """

    @staticmethod
    def pattern(op, x, thresholds, weights):
        return op.MultiThreshold(x, thresholds, weights, _domain=CUSTOM_DOMAIN)

    @staticmethod
    def check(context, x, thresholds, weights):
        if (weights := ir.convenience.get_const_tensor(weights)) is not None:
            return np.any(
                (np.abs(weights.numpy()) != 1) & (np.abs(weights.numpy()) != 0)
            )

        return False

    @staticmethod
    def rewrite(op, x, thresholds, weights):
        # Extract constant parameter tensors as NumPy arrays: according to the
        # match conditions these are never None and safe to access.
        thresholds = ir.convenience.get_const_tensor(thresholds).numpy()  # noqa
        weights = ir.convenience.get_const_tensor(weights).numpy()  # noqa

        # Broadcast thresholds and weights before eliminating to make indices
        # compatible. Unbroadcasting will later remove expanded axes.
        thresholds, weights = np.broadcast_arrays(thresholds, weights)

        shape = thresholds.shape[:-1]

        thresholds_dtype = thresholds.dtype
        weights_dtype = weights.dtype

        # Collect the unique, i.e., non-repeated thresholds from flattened
        # channel dimensions
        thresholds = np.reshape(thresholds, (-1, thresholds.shape[-1]))
        weights = np.reshape(weights, (-1, weights.shape[-1]))

        unique, scales = [], []

        for ts, ws in zip(thresholds, weights):
            channel = {}

            for threshold, weight in zip(ts, ws):
                if threshold not in channel:
                    channel[threshold] = 0.0
                channel[threshold] += weight

            unique.append(channel)

            # The smallest weight sets the scale: Keep dividing this until we
            # find a unit that yields the best approximation of all steps.
            values = np.unique(np.abs(np.asarray(list(channel.values()))))
            values = values[np.nonzero(values)].reshape(-1, 1)
            scale = np.min(values)

            # To not blow up the number of steps, limit the number of divisions
            # of the smallest weight to single precision floating-point.
            steps = int(10 ** np.floor(6 + np.log10(scale)))

            # Generate all candidate fractions of the scale and select the one
            # with the smallest maximum absolute error weights reconstruction.
            s = np.asarray([float(scale) / x for x in range(1, steps)])
            index = np.abs(np.round(values / s) * s - values).max(0).argmin()
            scales.append(float(s[index]))

        for i, (channel, scale) in enumerate(zip(unique, scales)):
            for threshold, weight in channel.items():
                channel[threshold] = round(weight / scale)

            if (gcd := math.gcd(*channel.values())) > 1:
                for threshold, weight in channel.items():
                    channel[threshold] = round(weight / gcd)

                scales[i] *= gcd

        # Convert each channel to a list of (threshold, weight) pairs: Dead
        # thresholds inserted below repeat an already present threshold, which
        # cannot be represented by a dictionary keyed by the threshold
        unique = [list(channel.items()) for channel in unique]

        # Number of thresholds a channel occupies after replication below: Each
        # unit step takes one slot, as does each dead threshold
        def count_steps(channel):
            return sum(abs(weight) if weight else 1 for _, weight in channel)

        # Fill up all channels to the same number of thresholds, inserting some
        # dead thresholds to have homogeneous shapes
        max_steps = max(count_steps(channel) for channel in unique)

        for channel in unique:
            for _ in range(max_steps - count_steps(channel)):
                # Repeat dead copies of the last threshold or zeros if there is
                # no last threshold
                channel.append((channel[-1][0] if channel else 0, 0))

        # Replicate each threshold according to ..., and explicitly keep dead
        # thresholds to have homogeneous shapes
        replicates = []

        for channel in unique:
            for threshold, weight in channel:
                if weight:
                    for _ in range(int(abs(weight))):
                        replicates.append((threshold, np.sign(weight)))
                else:
                    replicates.append((threshold, 0))

        # Reconstruct the actual channel shapes of thresholds and weights and
        # recover the original datatypes
        thresholds, weights = np.split(np.asarray(replicates), 2, axis=-1)

        thresholds = thresholds.astype(thresholds_dtype)
        weights = weights.astype(weights_dtype)

        thresholds = np.reshape(thresholds, (*shape, -1))
        weights = np.reshape(weights, (*shape, -1))

        # Rearrange the common shapes to match the output shape and cast to the
        # same type as the weights (also the output type)
        scales = np.asarray(scales).astype(weights_dtype).reshape(shape)

        # Insert MultiThreshold operator with ... parameter constants back
        # into the graph and scale the output by common scales
        thresholds = op.Constant(value=ir.tensor(thresholds))
        weights = op.Constant(value=ir.tensor(weights))
        scales = op.Constant(value=ir.tensor(scales))

        return op.Mul(
            op.MultiThreshold(
                x, thresholds, weights, _domain=CUSTOM_DOMAIN
            ),
            scales
        )


@tolerance
class DecomposeIntoMonotonicMultiThresholds_v1(RewriteRule, Verify):
    """Decompose non-monotonic multithreshold functions.

    Each MultiThreshold function is rewritten as the difference of an increasing
    and a decreasing function.
    """

    @staticmethod
    def pattern(op, x, thresholds, weights):
        return op.MultiThreshold(x, thresholds, weights, _domain=CUSTOM_DOMAIN)

    @staticmethod
    def check(context, x, thresholds, weights):
        if (weights := ir.convenience.get_const_tensor(weights)) is not None:
            return np.any(weights.numpy() < 0)

        return False

    @staticmethod
    def rewrite(op, x, thresholds, weights):
        return op.Sub(
            # Function of the increasing subset of steps: Keep all weights >= 0
            # and set negative steps to zero.
            op.MultiThreshold(
                x,
                thresholds,
                op.Where(
                    op.Greater(
                        weights,
                        op.CastLike(
                            op.Constant(value_float=0.0),
                            weights
                        )
                    ),
                    weights,
                    op.CastLike(
                        op.Constant(value_float=0.0),
                        weights
                    )
                ),
                _domain=CUSTOM_DOMAIN
            ),
            # Function of the decreasing subset of steps: Flip all weights < 0
            # and set positive steps to zero.
            op.MultiThreshold(
                x,
                thresholds,
                op.Where(
                    op.Greater(
                        weights,
                        op.CastLike(
                            op.Constant(value_float=0.0),
                            weights
                        )
                    ),
                    op.CastLike(
                        op.Constant(value_float=0.0),
                        weights
                    ),
                    op.Abs(
                        weights
                    ),
                ),
                _domain=CUSTOM_DOMAIN
            ),
        )


from onnx_passes.passes import fold_constants
from onnx_passes.passes import multithreshold


class DecomposeMultiThresholds_v1(Sequential):
    """Apply multithreshold decomposition transformations."""

    passes = [
        ExtractCommonMultiThresholdSign_v1,
        DecomposeIntoUnitStepsMultiThresholds_v1,
        DecomposeIntoMonotonicMultiThresholds_v1,
        # Note: Only selected normalization passes, especially not the threshold
        # deduplication, as it might yield non-unit steps.
        multithreshold.normalize.SortMultiThreshold_v1,
        multithreshold.normalize.EliminateDeadThresholds_v1,
        multithreshold.normalize.UnbroadcastThresholds_v1,
        fold_constants,
    ]

    exhaustive = True

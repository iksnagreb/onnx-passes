from onnx_passes.base import Transformation, Configurable
from onnx_passes.analysis.range import RangeEstimates
from onnx_passes.verify import Verify, metric

from enum import auto, StrEnum
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

from onnxscript import GraphBuilder

import onnx_ir as ir
import numpy as np


class Quantizer(StrEnum):
    """Quantization operator format selectors."""

    QONNX = auto()
    QCDQ = auto()
    PASSES = auto()


class Quantization(BaseSettings, use_attribute_docstrings=True, extra="ignore"):
    """Configuration for quantization of a value."""

    bitwidth: int = 8
    """Quantization bitwidth."""

    signed: bool = True
    """Quantization signedness."""

    narrow: bool = False
    """Narrow range quantization."""

    axes: tuple[int, ...] = ()
    """Quantization granularity, i.e., axes with quantization scales."""

    quantizer: Quantizer = Quantizer.PASSES
    """Format of quantizers to insert for the value."""

    weight_only: bool = False
    """Quantize only weights, i.e., constant values."""

    activation_only: bool = False
    """Quantize only activations, i.e., non-constant values."""

    @property
    def min(self) -> int:
        """Minimum quantized value as configured by (bitwidth,signed,narrow)."""
        if self.signed:
            if self.narrow:
                return -2 ** (self.bitwidth - 1) + 1
            return -2 ** (self.bitwidth - 1)
        else:
            return 0

    @property
    def max(self) -> int:
        """Maximum quantized value as configured by (bitwidth,signed,narrow)."""
        if self.signed:
            return 2 ** (self.bitwidth - 1) - 1
        else:
            if self.narrow:
                return 2 ** self.bitwidth - 2
            return 2 ** self.bitwidth - 1


class OperatorQuantization(Quantization):
    """Quantization settings per operator (op-type or node)."""

    quantize_inputs: list[Quantization | bool] | bool = False
    """Configure quantization per node input (or enable/disable all)."""

    quantize_outputs: list[Quantization | bool] | bool = False
    """Configure quantization per node output (or enable/disable all)."""

    tied_quantizer: bool = False
    """Tied quantizer sharing scales between all quantized values."""

    multivariate_only: bool = False
    """Quantize only if there are multiple non-constant inputs."""


class QuantizationSettings(Quantization, use_attribute_docstrings=True):
    """Quantization settings: ..."""

    per_op_type: dict[str, OperatorQuantization] = {}
    """Per operator type quantization settings."""

    per_node: dict[str, OperatorQuantization] = {}
    """Per operator node quantization settings."""

    per_value: dict[str, Quantization] = {}
    """Per value quantization settings."""

    model_config = SettingsConfigDict(
        cli_kebab_case=True,
        cli_ignore_unknown_args=True,
    )


from onnx_passes.ops import DOMAIN as PASSES_DOMAIN
from onnx_passes.ops.qonnx import DOMAIN as QONNX_DOMAIN


def quantize(op, x, q, scale, zeropoint) -> tuple[ir.Value, ir.Value | None]:
    """Insert quantizer configured by q, scale and zeropoint for value x."""
    y: ir.Value | None = None
    quantized: ir.Value | None = None

    if q.quantizer == Quantizer.PASSES:
        y = op.Quant(
            x,
            # Quantization scale, zeropoint and bitwidth given
            # as constant parameters.
            op.Constant(
                value=ir.tensor(scale)
            ),
            op.Constant(
                value=ir.tensor(zeropoint)
            ),
            op.Constant(
                value=ir.tensor(q.bitwidth)
            ),
            # Signedness and narrow-range mode are flags given
            # as node attributes.
            signed=q.signed,
            narrow=q.narrow,
            # This format of the quantizer is defined in our
            # custom ONNX Passes domain.
            _domain=PASSES_DOMAIN
        )

    if q.quantizer == Quantizer.QONNX:
        y = op.Quant(
            x,
            # Quantization scale, zeropoint and bitwidth given
            # as constant parameters.
            op.Constant(
                value=ir.tensor(scale)
            ),
            op.Constant(
                value=ir.tensor(zeropoint)
            ),
            op.Constant(
                value=ir.tensor(q.bitwidth)
            ),
            # Signedness and narrow-range mode are flags given
            # as node attributes.
            signed=q.signed,
            narrow=q.narrow,
            # QONNX supports configurable rounding mode via node
            # attributes: Always set to ROUND for now...
            rounding_mode="ROUND",
            # This format of the quantizer is defined in our
            # custom QONNX domain.
            _domain=QONNX_DOMAIN
        )

    if q.quantizer == Quantizer.QCDQ:
        # Standard ONNX quantization supports at most a single
        # quantization axis
        if len(q.axes) > 1:
            raise RuntimeError(
                f"Format {q.quantizer} supports only a single "
                f"quantization axis: {q.axes}"
            )

        # > 8-bit integer quantization requires opset >= 21
        if (version := op.version) is not None:
            if version < 21 and q.bitwidth > 8:
                raise RuntimeError(
                    f"Bitwidth {q.bitwidth} not supported for quantization"
                    f" format {q.quantizer} in opset version {version}."
                )

        # > 16-bit integer quantization not supported at all
        if q.bitwidth > 16:
            raise RuntimeError(
                f"Bitwidth {q.bitwidth} not supported for quantization format"
                f" {q.quantizer} (maximum supported bitwidth is 16)."
            )

        # Select the appropriate integer datatype for the
        # quantized values depending on signedness and bitwidth.
        if q.signed:
            if q.bitwidth <= 8:
                dtype = ir.DataType.INT8
            else:
                dtype = ir.DataType.INT16
        else:
            if q.bitwidth <= 8:
                dtype = ir.DataType.UINT8
            else:
                dtype = ir.DataType.UINT16

        # Insert quantization-clip-dequantization pattern of
        # standard ONNX operators.
        quantized = op.QuantizeLinear(
            x,
            # Quantization scale and zeropoint given as constant
            # parameters squeezed to scalar or 1D tensor.
            op.Constant(
                value=ir.tensor(np.squeeze(scale))
            ),
            op.Cast(
                op.Constant(
                    value=ir.tensor(np.squeeze(zeropoint))
                ),
                to=dtype.value
            ),
            # Quantization axes are given as a node attribute
            # and match scale and zeropoint axes.
            axis=q.axes[0] if q.axes else 1
        )

        y = op.DequantizeLinear(
            op.Clip(
                quantized,
                # Minimum and maximum of the quantized integer
                # range as node inputs.
                op.Cast(
                    op.Constant(
                        value_int=q.min
                    ),
                    to=dtype.value
                ),
                op.Cast(
                    op.Constant(
                        value_int=q.max
                    ),
                    to=dtype.value
                ),
            ),
            # Quantization scale and zeropoint given as constant
            # parameters squeezed to scalar or 1D tensor.
            op.Constant(
                value=ir.tensor(np.squeeze(scale))
            ),
            op.Cast(
                op.Constant(
                    value=ir.tensor(np.squeeze(zeropoint))
                ),
                to=dtype.value
            ),
            # Quantization axes are given as a node attribute
            # and match scale and zeropoint axes.
            axis=q.axes[0] if q.axes else 1
        )

    if y is None:
        raise RuntimeError(
            f"Unsupported quantization format: {q.quantizer}"
        )

    return y, quantized


@metric
class Quantize_v1(Transformation, Configurable, Verify):
    """Apply configurable post-training quantization to the model."""

    settings_key = "quantization"
    settings = QuantizationSettings

    def call(self, model: ir.Model) -> ir.passes.PassResult:
        # Post-training quantization uses range information for each value to be
        # quantized. These are estimated from calibration inputs.
        range_estimates: RangeEstimates | None = None

        if self.config.analysis.inputs:
            inputs = []

            for file_or_value in self.config.analysis.inputs:
                if isinstance(file_or_value, Path | str):
                    file_or_value = np.load(file_or_value)
                inputs.append(file_or_value)

            range_estimates = RangeEstimates.from_eval(model, inputs)

        # Graph builder and derived OpBuilder for inserting replacement ops into
        # the existing graph
        builder = GraphBuilder(model.graph)
        op = builder.op

        modified = False

        # Quantization anchored at operator nodes, such that a value consumed
        # by multiple operators can have unique settings per consumer.
        for node in ir.traversal.RecursiveGraphIterator(model.graph):
            # Merge quantization settings from general to specific, resulting in
            # quantization settings per input/output value to be quantized.
            settings = self.config.quantization
            local_settings: OperatorQuantization | None = None

            if node.op_type in settings.per_op_type:
                local_settings = settings.per_op_type[node.op_type]

            if node.name in settings.per_node:
                local_settings = settings.per_node[node.name]

            # No settings for this operator type or node name, skip quantizing
            # the node.
            if local_settings is None:
                continue

            settings = settings.model_dump(exclude_unset=True)
            settings.update(local_settings.model_dump(exclude_unset=True))
            settings = OperatorQuantization(**settings)

            if settings.quantize_inputs:  # noqa: duplicate
                if isinstance(settings.quantize_inputs, bool):
                    settings.quantize_inputs = \
                        len(node.inputs) * [Quantization()]

                assert isinstance(settings.quantize_inputs, list)

                for index, per_input in enumerate(settings.quantize_inputs):
                    # Skip input quantization disabled explicitly
                    if not per_input:
                        continue

                    if isinstance(per_input, bool):
                        settings.quantize_inputs[index] = Quantization()
                        per_input = settings.quantize_inputs[index]

                    assert isinstance(per_input, Quantization)

                    combined = settings.model_dump(exclude_unset=True)
                    combined.update(per_input.model_dump(exclude_unset=True))

                    settings.quantize_inputs[index] = Quantization(**combined)
            else:
                settings.quantize_inputs = []

            if settings.quantize_outputs:  # noqa: duplicate
                if isinstance(settings.quantize_outputs, bool):
                    settings.quantize_outputs = \
                        len(node.outputs) * [Quantization()]

                assert isinstance(settings.quantize_outputs, list)

                for index, per_output in enumerate(settings.quantize_outputs):
                    # Skip output quantization disabled explicitly
                    if not per_output:
                        continue

                    if isinstance(per_output, bool):
                        settings.quantize_outputs[index] = Quantization()
                        per_output = settings.quantize_outputs[index]

                    assert isinstance(per_output, Quantization)

                    combined = settings.model_dump(exclude_unset=True)
                    combined.update(per_output.model_dump(exclude_unset=True))

                    settings.quantize_outputs[index] = Quantization(**combined)
            else:
                settings.quantize_outputs = []

            # Neither inputs nor outputs are marked for quantization, skip
            # quantizing this node.
            if not settings.quantize_inputs and not settings.quantize_outputs:
                continue

            # Optionally skip operators with all or only one non-constant input,
            # e.g., to allow simple scale factors to remain unquantized.
            if settings.multivariate_only:
                if len(node.inputs) > 1:
                    constants = 0

                    for x in node.inputs:
                        if x is not None:
                            if ir.convenience.get_const_tensor(x) is not None:
                                constants += 1

                    if len(node.inputs) - constants <= 1:
                        continue

                if len(node.inputs) == 1:
                    if (x := node.inputs[0]) is not None:
                        if ir.convenience.get_const_tensor(x) is not None:
                            continue

            # For each value, min/max reduce range estimates over quantization
            # axes and if tied, reduce the results over all values.
            ranges: dict[ir.Value, tuple[np.ndarray, np.ndarray]] = {}

            # Collect quantization settings per value for easier retrival when
            # iterating node input and output lists.
            per_value: dict[ir.Value, Quantization] = {}

            assert isinstance(settings.quantize_inputs, list)
            assert isinstance(settings.quantize_outputs, list)

            for x, quantization in zip(node.inputs, settings.quantize_inputs):
                if x is not None and quantization:
                    if range_estimates is None or x.name not in range_estimates:
                        raise RuntimeError(
                            f"Cannot quantize {x.name}: missing range estimates"
                        )

                    assert isinstance(quantization, Quantization)

                    if quantization.weight_only:
                        if ir.convenience.get_const_tensor(x) is None:
                            continue

                    if quantization.activation_only:
                        if ir.convenience.get_const_tensor(x) is not None:
                            continue

                    per_value[x] = quantization

                    minimum = range_estimates[x.name].min
                    maximum = range_estimates[x.name].max

                    axes = set(range(maximum.ndim))
                    quantization_axes = list(quantization.axes)

                    for index, axis in enumerate(quantization_axes):
                        if axis < 0:
                            quantization_axes[index] += len(axes)

                        if not maximum.ndim > quantization_axes[index] >= 0:
                            raise RuntimeError(
                                f"Quantization axis {axis} is out of range for"
                                f" {x.name} of shape {x.shape}."
                            )

                    ranges[x] = (
                        np.min(
                            minimum,
                            tuple(axes - set(quantization_axes)),
                            keepdims=True
                        ),
                        np.max(
                            maximum,
                            tuple(axes - set(quantization_axes)),
                            keepdims=True
                        )
                    )

            for x, quantization in zip(node.outputs, settings.quantize_outputs):
                if quantization:
                    if range_estimates is None or x.name not in range_estimates:
                        raise RuntimeError(
                            f"Cannot quantize {x.name}: missing range estimates"
                        )

                    assert isinstance(quantization, Quantization)

                    if quantization.weight_only:
                        if ir.convenience.get_const_tensor(x) is None:
                            continue

                    if quantization.activation_only:
                        if ir.convenience.get_const_tensor(x) is not None:
                            continue

                    per_value[x] = quantization

                    minimum = range_estimates[x.name].min
                    maximum = range_estimates[x.name].max

                    axes = set(range(maximum.ndim))
                    quantization_axes = list(quantization.axes)

                    for index, axis in enumerate(quantization_axes):
                        if axis < 0:
                            quantization_axes[index] += len(axes)

                        if not maximum.ndim > quantization_axes[index] >= 0:
                            raise RuntimeError(
                                f"Quantization axis {axis} is out of range for"
                                f" {x.name} of shape {x.shape}."
                            )

                    ranges[x] = (
                        np.min(
                            minimum,
                            tuple(axes - set(quantization_axes)),
                            keepdims=True
                        ),
                        np.max(
                            maximum,
                            tuple(axes - set(quantization_axes)),
                            keepdims=True
                        )
                    )

            # Check tied quantization constraints and reduce quantization range
            # over all participating values.
            #
            # If quantizers are tied over all inputs and outputs, the following
            # must hold: bitwidth, signed, narrow and shape of the range reduced
            # over the quantization axes must be the same for all values.
            if settings.tied_quantizer:
                if len(set(array.shape for array, _ in ranges.values())) != 1:
                    raise RuntimeError(
                        f"Incompatible axes for tied quantizer at {node.name}"
                    )

                if len(set(q.bitwidth for q in per_value.values())) != 1:
                    raise RuntimeError(
                        f"Tied quantizer requires the same bitwidth for all"
                        f" participating values at {node.name}"
                    )

                if len(set(q.narrow for q in per_value.values())) != 1:
                    raise RuntimeError(
                        f"Tied quantizer requires the same narrow range for all"
                        f" participating values at {node.name}"
                    )

                if len(set(q.signed for q in per_value.values())) != 1:
                    raise RuntimeError(
                        f"Tied quantizer requires the same signedness for all"
                        f" participating values at {node.name}"
                    )

                if len(ranges) > 1:
                    for value in ranges.keys():
                        ranges[value] = (
                            np.minimum(*[x for x, _ in ranges.values()]),
                            np.maximum(*[x for _, x in ranges.values()]),
                        )

            # Quantize node inputs and rewire only the corresponding input of
            # this node. Even if the node consumes the same input again, unique
            # quantizers are inserted for each.
            for index, x in enumerate(node.inputs):
                if x is not None and x in per_value:
                    # Use reduced range estimates and quantization settings to
                    # calculate the scale and zeropoint.
                    q = per_value[x]  # noqa: duplicate
                    scale = (ranges[x][1] - ranges[x][0]) / (q.max - q.min)
                    zeropoint = np.round(-ranges[x][0] / scale) + q.min

                    y, quantized = quantize(op, x, q, scale, zeropoint)

                    node.replace_input_with(index, y)
                    modified = True

            # Quantize node outputs and rewire all consumer nodes to use the
            # quantized output value.
            for index, x in enumerate(node.outputs):
                if x in per_value:
                    # Use reduced range estimates and quantization settings to
                    # calculate the scale and zeropoint.
                    q = per_value[x]  # noqa: duplicate
                    scale = (ranges[x][1] - ranges[x][0]) / (q.max - q.min)
                    zeropoint = np.round(-ranges[x][0] / scale) + q.min

                    y, quantized = quantize(op, x, q, scale, zeropoint)

                    # Each consumer of the original output must be rewired to
                    # consume the new quantizer output
                    for consumer in x.consumers():
                        # Do not construct a cycle by replacing the quantizer
                        # input with the quantizer output...
                        if consumer != y.producer():
                            if quantized is not None:
                                if consumer == quantized.producer():
                                    continue
                            # Might actually be consumed multiple times...
                            for i, value in enumerate(consumer.inputs):
                                if value == x:
                                    consumer.replace_input_with(i, y)

                    # Rewire the graph to use the quantizer output instead of
                    # the original output
                    if x in model.graph.outputs:
                        model.graph.outputs[model.graph.outputs.index(x)] = y

                    # Update range estimates, assuming the inserted quantizer
                    # does not change the range too much.
                    if range_estimates is not None:
                        range_estimates[y.name] = range_estimates[x.name]

                    modified = True

        # After quantizing individual operators and their inputs/outputs, follow
        # with per value quantization.
        value_map = ir.convenience.create_value_mapping(model.graph)

        for name, x in value_map.items():
            # Merge quantization settings from general to specific, resulting in
            # quantization settings per value to be quantized.
            settings = self.config.quantization

            if name not in settings.per_value:
                continue

            local_settings: Quantization = settings.per_value[name]

            settings = settings.model_dump(exclude_unset=True)
            settings.update(local_settings.model_dump(exclude_unset=True))
            quantization = Quantization(**settings)

            if quantization.weight_only:
                if ir.convenience.get_const_tensor(x) is None:
                    continue

            if quantization.activation_only:
                if ir.convenience.get_const_tensor(x) is not None:
                    continue

            if range_estimates is None or name not in range_estimates:
                raise RuntimeError(
                    f"Cannot quantize {name}: missing range estimates"
                )

            minimum = range_estimates[name].min
            maximum = range_estimates[name].max

            axes = set(range(maximum.ndim))
            quantization_axes = list(quantization.axes)

            for index, axis in enumerate(quantization_axes):
                if axis < 0:
                    quantization_axes[index] += len(axes)

                if not maximum.ndim > quantization_axes[index] >= 0:
                    raise RuntimeError(
                        f"Quantization axis {axis} is out of range for"
                        f" {x.name} of shape {x.shape}."
                    )

            axes = tuple(axes - set(quantization_axes))

            minimum = np.min(minimum, axes, keepdims=True)
            maximum = np.max(maximum, axes, keepdims=True)

            scale = (maximum - minimum) / (quantization.max - quantization.min)
            zeropoint = np.round(-minimum / scale) + quantization.min

            y, quantized = quantize(op, x, quantization, scale, zeropoint)

            # Each consumer of the original output must be rewired to
            # consume the new quantizer output
            for consumer in x.consumers():
                # Do not construct a cycle by replacing the quantizer
                # input with the quantizer output...
                if consumer != y.producer():
                    if quantized is not None:
                        if consumer == quantized.producer():
                            continue
                    # Might actually be consumed multiple times...
                    for i, value in enumerate(consumer.inputs):
                        if value == x:
                            consumer.replace_input_with(i, y)

            # Rewire the graph to use the quantizer output instead of
            # the original output
            if x in model.graph.outputs:
                model.graph.outputs[model.graph.outputs.index(x)] = y

            # Update range estimates, assuming the inserted quantizer
            # does not change the range too much.
            range_estimates[y.name] = range_estimates[x.name]

            modified = True

        return ir.passes.PassResult(model, modified)

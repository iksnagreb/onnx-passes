"""MultiThreshold compilation of single steps, e.g., bipolar quantizers."""

import numpy as np
import onnx
import onnx_ir as ir

from onnx import helper, numpy_helper, TensorProto
from onnx.reference import ReferenceEvaluator

from onnx_passes.passes.base import Sequential
from onnx_passes.passes.config import Config

SHAPE = [1, 4, 3, 3]


def apply(model: onnx.ModelProto, passes: list[str], inputs, tmp_path):
    """Apply the passes with verification against the reference inputs."""
    np.save(path := tmp_path / "inp.npy", inputs)

    class Pipeline_v0(Sequential):
        pass

    Pipeline_v0.passes = passes
    config = Config(verify={"inputs": [path]})
    result = Pipeline_v0(config).call(ir.from_proto(model))
    return ir.to_proto(result.model)


def evaluate(model: onnx.ModelProto, inputs):
    # Passes may rename graph inputs: Feed the single input by position
    name = model.graph.input[0].name
    return ReferenceEvaluator(model).run(None, {name: inputs})[0]


def op_types(model: onnx.ModelProto):
    return [node.op_type for node in model.graph.node]


def make_model(nodes, initializers: dict):
    graph = helper.make_graph(
        nodes,
        "step",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, SHAPE)],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, SHAPE)],
        initializer=[
            numpy_helper.from_array(np.asarray(value, np.float32), name)
            for name, value in initializers.items()
        ],
    )
    return helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", 19)]
    )


def inputs():
    x = np.random.default_rng(0).standard_normal(SHAPE).astype(np.float32)
    # Inputs exactly at the per-channel thresholds below take the upper level
    x[0, :, 0, 0] = [-0.5, 0.25, 0.0, -1.0]
    return x


def channels(*values):
    return np.array(values, np.float32).reshape(1, 4, 1, 1)


def assert_single_multithreshold(model):
    ops = op_types(model)
    assert ops.count("MultiThreshold") == 1
    # No leftover bare steps or unfolded threshold reshaping
    assert not {"GreaterOrEqual", "Where", "Cast", "Unsqueeze"} & set(ops)


def test_bipolar_step_compiles_to_multithreshold(tmp_path):
    # Bipolar quantizer as inlined from BipolarQuant: where(x >= 0, +1, -1)
    bias, scale = channels(0.5, -0.25, 0.0, 1.0), 0.75
    model = make_model(
        [
            helper.make_node("Add", ["x", "bias"], ["xb"]),
            helper.make_node("GreaterOrEqual", ["xb", "zero"], ["step"]),
            helper.make_node("Where", ["step", "one", "minus_one"], ["q"]),
            helper.make_node("Mul", ["q", "scale"], ["y"]),
        ],
        {
            "bias": bias, "zero": 0.0, "one": 1.0, "minus_one": -1.0,
            "scale": scale
        },
    )
    x = inputs()

    out = apply(model, ["canonicalize", "multithreshold"], x, tmp_path)

    assert_single_multithreshold(out)
    expected = np.where(x + bias >= 0, 1.0, -1.0) * scale
    np.testing.assert_allclose(evaluate(out, x), expected)


def test_weighted_step_compiles_to_multithreshold(tmp_path):
    # Per-channel threshold and levels, a < b yields a negative step weight
    t = channels(-0.5, 0.25, 0.0, -1.0)
    a = channels(2.0, -1.0, 0.5, 3.0)
    b = channels(-1.0, 1.5, 0.5, 0.0)
    model = make_model(
        [
            helper.make_node("GreaterOrEqual", ["x", "t"], ["step"]),
            helper.make_node("Where", ["step", "a", "b"], ["y"]),
        ],
        {"t": t, "a": a, "b": b},
    )
    x = inputs()

    out = apply(model, ["canonicalize", "multithreshold"], x, tmp_path)

    # Channel 2 selects between equal levels and may be folded away entirely,
    # thus only check the absence of bare steps, not the operator count
    assert not {"GreaterOrEqual", "Where"} & set(op_types(out))
    np.testing.assert_allclose(evaluate(out, x), np.where(x >= t, a, b))


def test_multi_step_round_still_compiles(tmp_path):
    # Single-step finalization must not interfere with regular multi-step
    # quantizers: Clipped rounding to 3 bit signed integers
    model = make_model(
        [
            helper.make_node("Max", ["x", "minimum"], ["lower"]),
            helper.make_node("Min", ["lower", "maximum"], ["clipped"]),
            helper.make_node("Round", ["clipped"], ["y"]),
        ],
        {"minimum": -4.0, "maximum": 3.0},
    )
    x = 3 * inputs()

    out = apply(model, ["canonicalize", "multithreshold"], x, tmp_path)

    assert op_types(out).count("MultiThreshold") == 1
    np.testing.assert_allclose(evaluate(out, x), np.round(np.clip(x, -4, 3)))

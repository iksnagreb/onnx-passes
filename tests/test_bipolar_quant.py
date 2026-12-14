"""Import and inlining of the QONNX/Brevitas BipolarQuant operator."""

import numpy as np
import onnx
import onnx_ir as ir
import pytest

from onnx import helper, numpy_helper, TensorProto
from onnx.reference import ReferenceEvaluator

from onnx_passes.passes.base import Sequential
from onnx_passes.passes.config import Config

QONNX_DOMAIN = "qonnx.custom_op.general"
BREVITAS_DOMAIN = "onnx.brevitas"
DOMAINS = [QONNX_DOMAIN, BREVITAS_DOMAIN]


def bipolar_quant(x, scale):
    """NumPy reference of the QONNX BipolarQuant operator."""
    return np.where(x >= 0, 1.0, -1.0).astype(np.float32) * scale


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


def activation_model(domain: str):
    """Per-channel bias followed by a per-tensor bipolar activation."""
    bias = np.array([0.5, -0.25, 0.0, 1.0], np.float32).reshape(1, 4, 1, 1)
    scale = np.array(0.75, np.float32)

    graph = helper.make_graph(
        [
            helper.make_node("Add", ["x", "bias"], ["xb"]),
            helper.make_node(
                "BipolarQuant", ["xb", "scale"], ["y"], domain=domain
            ),
        ],
        "bipolar_activation",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4, 3, 3])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4, 3, 3])],
        initializer=[
            numpy_helper.from_array(bias, "bias"),
            numpy_helper.from_array(scale, "scale"),
        ],
    )

    model = helper.make_model(graph, opset_imports=[
        helper.make_opsetid("", 19), helper.make_opsetid(domain, 1)
    ])

    return model, lambda x: bipolar_quant(x + bias, scale)


def activation_inputs():
    x = np.random.default_rng(0).standard_normal((1, 4, 3, 3))
    x = x.astype(np.float32)
    # Inputs exactly at the decision boundary x + bias = 0 map to +1
    x[0, :, 0, 0] = [-0.5, 0.25, 0.0, -1.0]
    return x


def weight_model(domain: str):
    """Bipolar weight quantizer with per-output-channel scale on a MatMul."""
    weights = np.random.default_rng(1).standard_normal((4, 3))
    weights = weights.astype(np.float32)
    scale = np.array([0.5, 1.0, 2.0], np.float32)

    graph = helper.make_graph(
        [
            helper.make_node(
                "BipolarQuant", ["W", "scale"], ["Wq"], domain=domain
            ),
            helper.make_node("MatMul", ["x", "Wq"], ["y"]),
        ],
        "bipolar_weights",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 3])],
        initializer=[
            numpy_helper.from_array(weights, "W"),
            numpy_helper.from_array(scale, "scale"),
        ],
    )

    model = helper.make_model(graph, opset_imports=[
        helper.make_opsetid("", 19), helper.make_opsetid(domain, 1)
    ])

    return model, weights, scale


@pytest.mark.parametrize("domain", DOMAINS)
def test_canonicalize_keeps_bipolar_quant(domain, tmp_path):
    # Generic function inlining must leave BipolarQuant to inline.quantizer,
    # verification executes the operator via its linked function
    model, reference = activation_model(domain)
    x = activation_inputs()

    out = apply(model, ["canonicalize"], x, tmp_path)

    assert "BipolarQuant" in op_types(out)
    np.testing.assert_allclose(evaluate(out, x), reference(x))


@pytest.mark.parametrize("domain", DOMAINS)
def test_inline_bipolar_quant(domain, tmp_path):
    model, reference = activation_model(domain)
    x = activation_inputs()

    out = apply(model, ["canonicalize", "inline.quantizer"], x, tmp_path)

    assert "BipolarQuant" not in op_types(out)
    np.testing.assert_allclose(evaluate(out, x), reference(x))


@pytest.mark.parametrize("domain", DOMAINS)
def test_bipolar_weights_keep_quantized_values(domain, tmp_path):
    model, weights, scale = weight_model(domain)
    x = np.random.default_rng(0).standard_normal((1, 4)).astype(np.float32)

    out = apply(
        model,
        ["canonicalize", "inline.quantizer", "fold_constants"],
        x,
        tmp_path
    )

    # Constant folding stops at the quantized values: The +-1 weights remain a
    # separate constant from the scale instead of being folded together
    constants = [numpy_helper.to_array(i) for i in out.graph.initializer]
    signs = np.where(weights >= 0, 1.0, -1.0).astype(np.float32)
    assert any(np.array_equal(c, signs) for c in constants)

    np.testing.assert_allclose(
        evaluate(out, x), x @ bipolar_quant(weights, scale), rtol=1e-6
    )

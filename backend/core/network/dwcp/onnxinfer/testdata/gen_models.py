"""Regenerates the tiny ONNX fixtures used by the DWCP inference tests.

Run with the `onnx` package installed:  python3 gen_models.py
The models are deterministic stand-ins with the same input/output shapes as
the trained networks; they let tests check tensor layout, output-name
discovery and denormalisation without shipping a trained model.
"""
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


def save(graph, name):
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    onnx.checker.check_model(model)
    onnx.save(model, name)


def last_step(name, steps, features, output_name):
    """Output = the first four features of the last timestep."""
    inp = helper.make_tensor_value_info("input", TensorProto.FLOAT, [None, steps, features])
    out = helper.make_tensor_value_info(output_name, TensorProto.FLOAT, [None, 4])
    inits = [
        numpy_helper.from_array(np.array(steps - 1, dtype=np.int64), "last"),
        numpy_helper.from_array(np.array([0], dtype=np.int64), "starts"),
        numpy_helper.from_array(np.array([4], dtype=np.int64), "ends"),
        numpy_helper.from_array(np.array([1], dtype=np.int64), "axes"),
    ]
    nodes = [
        helper.make_node("Gather", ["input", "last"], ["step"], axis=1),
        helper.make_node("Slice", ["step", "starts", "ends", "axes"], [output_name]),
    ]
    save(helper.make_graph(nodes, name, [inp], [out], inits), name + ".onnx")


def q_values():
    """Q = input @ 0 + bias, so action 7 always has the highest value (0.9)."""
    bias = np.linspace(0.0, 0.5, 15).astype(np.float32)
    bias[7] = 0.9
    inp = helper.make_tensor_value_info("input", TensorProto.FLOAT, [None, 20])
    out = helper.make_tensor_value_info("q_values", TensorProto.FLOAT, [None, 15])
    inits = [
        numpy_helper.from_array(np.zeros((20, 15), dtype=np.float32), "w"),
        numpy_helper.from_array(bias, "b"),
    ]
    nodes = [
        helper.make_node("MatMul", ["input", "w"], ["mm"]),
        helper.make_node("Add", ["mm", "b"], ["q_values"]),
    ]
    save(helper.make_graph(nodes, "dqn_bias_20x15", [inp], [out], inits), "dqn_bias_20x15.onnx")


if __name__ == "__main__":
    last_step("last_step_10x6", 10, 6, "output_layer")
    last_step("last_step_60x5", 60, 5, "dense_out")
    q_values()

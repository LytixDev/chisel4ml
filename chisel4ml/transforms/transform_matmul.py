import logging
from functools import reduce

import numpy as np
import onnx
from onnx.onnx_ml_pb2 import NodeProto
from qonnx.core.modelwrapper import ModelWrapper

import chisel4ml.lbir.lbir_pb2 as lbir
from chisel4ml.lbir.lbir_pb2 import DenseConfig
from chisel4ml.lbir.qtensor_pb2 import QTensor
from chisel4ml.transforms.qonnx_utils import _denseconfig_to_kwargs


def node_has_attr(node: NodeProto, attr: str) -> bool:
    for x in node.attribute:
        if x.name == attr:
            return True
    return False


def transform_matmul(model: ModelWrapper, node) -> bool:
    """
    First checks that the MatMul node has two QTensors as inputs and is followed by
    either: 1. Add node and an (optional) activation ReLU node, or 2. A direct ReLU.
    """
    model_changed = False
    b_err_str = (
        f"Could not transform node: {node.op_type}, with inputs: {node.input},"
        f" and outputs: {node.output}."
    )
    pre = model.find_direct_predecessors(node)
    if len(pre) != 2:
        logging.warning(f"{b_err_str} Because it does not have exactly 2 inputs.")
        return False
    if not (node_has_attr(pre[0], "values") or node_has_attr(pre[1], "values")):
        logging.warning(
            f"{b_err_str} Because neither of the inputs has values (weights)."
        )
        return False
    weights_node, input_node = (
        (pre[0], pre[1]) if node_has_attr(pre[0], "values") else (pre[1], pre[0])
    )
    if input_node.op_type == "QTensor":
        input_qtensor = QTensor.FromString(
            onnx.helper.get_node_attr_value(input_node, "qtensor")
        )
        input_qtensor.shape[:] = [reduce(lambda x, y: x * y, input_qtensor.shape)]
    else:
        raise ValueError(f"Input node should be QTensor, not {input_node.op_type}")
    suc = model.find_direct_successors(node)
    if len(suc) != 1:
        logging.warning(f"{b_err_str} Because it does not have exactly 1 output.")
        return False

    add_node = None
    bias_node = None 
    output_node = model.find_direct_successors(suc[0])
    if suc[0].op_type == "Add":
        add_node = suc[0]
        if add_node.input != 2:
            logging.warning(
                f"{b_err_str} Because Add node has {len(suc[0].input)} instead of 2 inputs."
            )
            return False

        temp_inp_0 = model.find_producer(add_node.input[0])
        temp_inp_1 = model.find_producer(add_node.input[1])
        bias_node = temp_inp_0 if temp_inp_0.op_type == "QTensor" else temp_inp_1

    assert output_node is not None
    if len(output_node) != 1:
        logging.warning(
            f"{b_err_str} Successor of matmul has {len(output_node)} succesors, not 1."
        )
        return False
    if not output_node[0].op_type in ("Relu", "QTensor"):
        logging.warning(
            (
                f"{b_err_str} Because successor succesor is neither an activation nor"
                f"QTensor, but {output_node.op_type}."
            )
        )
        return False
    if output_node[0].op_type == "Relu":
        activation = lbir.Activation.RELU
        sucsucsuc = model.find_direct_successors(output_node[0])
        if len(sucsucsuc) != 1:
            logging.warning(
                f"{b_err_str} Successor of activation node has no output node."
            )
            return False
        if sucsucsuc[0].op_type != "QTensor":
            logging.warning(
                f"{b_err_str} Successor of activation node has no output qtensor."
            )
            return False
        output_node = sucsucsuc[0]
        activation_node = output_node[0]
    else:
        assert output_node[0].op_type == "QTensor"
        output_node = output_node[0]
        activation_node = None
        if onnx.helper.get_node_attr_value(output_node, "quantization") == b"BINARY":
            activation = lbir.Activation.BINARY_SIGN
        else:
            activation = lbir.Activation.NO_ACTIVATION

    thresh = None
    if bias_node:
        thresh = QTensor.FromString(onnx.helper.get_node_attr_value(bias_node, "qtensor"))
        new_vals = (-np.array(thresh.values)).tolist()  # Threshold is oposite of bias
        del thresh.values[:]
        thresh.values.extend(new_vals)

    densecfg = DenseConfig(
        thresh=thresh,
        kernel=QTensor.FromString(
            onnx.helper.get_node_attr_value(weights_node, "qtensor")
        ),
        input=input_qtensor,
        output=QTensor.FromString(
            onnx.helper.get_node_attr_value(output_node, "qtensor")
        ),
        activation=activation,
    )
    for n in (node, weights_node, bias_node, add_node):
        if n:
            model.graph.node.remove(n)
    if input_node.op_type == "QTensor":
        model.graph.node.remove(input_node)
    if activation_node is not None:
        model.graph.node.remove(activation_node)
    kwargs = _denseconfig_to_kwargs(densecfg)
    new_node = onnx.helper.make_node(
        op_type="QDense",
        inputs=input_node.input,
        outputs=output_node.input,
        domain="chisel4ml",
        qdense=densecfg.SerializeToString(),
        **kwargs,
    )
    model.graph.node.extend([new_node])
    model_changed = True
    return model_changed

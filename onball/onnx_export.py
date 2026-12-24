"""Write a network as ONNX (opset 17)."""
import warnings

import onnx  # noqa: F401  torch needs it to export: without it, fail here and not after hours of training
import torch


def export(net, path):
    net = net.eval()
    axes = {n: {0: "looks" if n == "pitch" else "batch"} for n in net.inputs + net.outputs}    # looks: one in EVERY images
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        torch.onnx.export(net, tuple(torch.zeros(s) for s in net.example), str(path), input_names=list(net.inputs),
                          output_names=list(net.outputs), dynamic_axes=axes, opset_version=17, dynamo=False)

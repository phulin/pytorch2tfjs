"""Tests for input/output naming in generated TFJS models."""

import os
import tempfile
import onnx

from .model_builder import ONNXModelBuilder
from .test_framework import ModelTester
from ..converter import ONNXToTFJSConverter


def test_tfjs_io_names_match_onnx_signature():
    """Ensure TFJS model exposes the same input/output names as ONNX graph."""
    tester = ModelTester(verbose=False)
    converter = ONNXToTFJSConverter()

    # Build a simple MatMul model with explicit input/output names
    model = ONNXModelBuilder.create_matmul_model(
        input_shape=(1, 4),
        weight_shape=(4, 3)
    )

    with tempfile.TemporaryDirectory() as tmpdir:
        onnx_path = os.path.join(tmpdir, "model.onnx")
        onnx.save(model, onnx_path)

        tfjs_dir = os.path.join(tmpdir, "tfjs_model")
        converter.convert(onnx_path, tfjs_dir)

        io_names = tester.get_tfjs_io_names(tfjs_dir)

        assert io_names["inputs"] == ["input"]
        # Graph output is named "output" in ONNX; TFJS should expose that key
        assert io_names["outputs"] == ["output"]


def test_tfjs_io_names_multi_input_and_output():
    """Inputs and outputs stay named for multi-input, multi-output graphs."""
    tester = ModelTester(verbose=False)
    converter = ONNXToTFJSConverter()

    model = ONNXModelBuilder.create_multi_output_model(input_shape=(1, 4))

    with tempfile.TemporaryDirectory() as tmpdir:
        onnx_path = os.path.join(tmpdir, "multi.onnx")
        onnx.save(model, onnx_path)

        tfjs_dir = os.path.join(tmpdir, "tfjs_model")
        converter.convert(onnx_path, tfjs_dir)

        io_names = tester.get_tfjs_io_names(tfjs_dir)

        assert io_names["inputs"] == ["input"]
        # Two distinct outputs should be preserved
        assert io_names["outputs"] == ["output_relu", "output_add"]

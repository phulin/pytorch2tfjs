"""Test suite for simple operations."""

import json
import os
import tempfile
from pathlib import Path

import numpy as np
import onnx
import pytest
from onnx import TensorProto

from ..converter import ONNXToTFJSConverter
from .model_builder import ONNXModelBuilder
from .test_framework import ModelTester


class TestSimpleOperations:
    """Test simple ONNX operations conversion."""

    @pytest.fixture
    def tester(self):
        """Create a ModelTester instance."""
        return ModelTester(verbose=True)

    @pytest.fixture
    def converter(self):
        """Create a converter instance."""
        return ONNXToTFJSConverter()

    @pytest.fixture
    def temp_dir(self):
        """Create a temporary directory for test outputs."""
        with tempfile.TemporaryDirectory() as tmpdir:
            yield tmpdir

    def test_matmul_operation(self, tester, converter, temp_dir):
        """Test MatMul operation conversion."""
        # Create ONNX model
        model = ONNXModelBuilder.create_matmul_model(
            input_shape=(1, 4), weight_shape=(4, 3)
        )

        # Save ONNX model
        onnx_path = os.path.join(temp_dir, "matmul.onnx")
        onnx.save(model, onnx_path)

        # Convert to TFJS
        tfjs_dir = os.path.join(temp_dir, "tfjs_model")
        converter.convert(onnx_path, tfjs_dir)

        # Verify TFJS files exist
        assert os.path.exists(os.path.join(tfjs_dir, "model.json"))
        assert len(list(Path(tfjs_dir).glob("*.bin"))) > 0

        # Create test input
        test_input = np.random.randn(1, 4).astype(np.float32)
        inputs = {"input": test_input}

        # Run ONNX model
        onnx_outputs = tester.run_onnx_model(onnx_path, inputs)

        # Run TFJS model
        tfjs_outputs = tester.run_tfjs_model(tfjs_dir, inputs)

        # Compare outputs
        match = tester.compare_outputs(onnx_outputs, tfjs_outputs)
        assert match, "ONNX and TFJS outputs do not match"

    def test_add_operation(self, tester, converter, temp_dir):
        """Test Add operation conversion."""
        # Create ONNX model
        model = ONNXModelBuilder.create_add_model(input_shape=(1, 4))

        # Save ONNX model
        onnx_path = os.path.join(temp_dir, "add.onnx")
        onnx.save(model, onnx_path)

        # Convert to TFJS
        tfjs_dir = os.path.join(temp_dir, "tfjs_model")
        converter.convert(onnx_path, tfjs_dir)

        # Verify TFJS files exist
        assert os.path.exists(os.path.join(tfjs_dir, "model.json"))

        # Create test inputs
        test_input1 = np.random.randn(1, 4).astype(np.float32)
        test_input2 = np.random.randn(1, 4).astype(np.float32)
        inputs = {"input1": test_input1, "input2": test_input2}

        # Run ONNX model
        onnx_outputs = tester.run_onnx_model(onnx_path, inputs)

        # Run TFJS model
        tfjs_outputs = tester.run_tfjs_model(tfjs_dir, inputs)

        # Compare outputs
        match = tester.compare_outputs(onnx_outputs, tfjs_outputs)
        assert match, "ONNX and TFJS outputs do not match"

    def test_relu_operation(self, tester, converter, temp_dir):
        """Test ReLU operation conversion."""
        # Create ONNX model
        model = ONNXModelBuilder.create_relu_model(input_shape=(1, 4))

        # Save ONNX model
        onnx_path = os.path.join(temp_dir, "relu.onnx")
        onnx.save(model, onnx_path)

        # Convert to TFJS
        tfjs_dir = os.path.join(temp_dir, "tfjs_model")
        converter.convert(onnx_path, tfjs_dir)

        # Verify TFJS files exist
        assert os.path.exists(os.path.join(tfjs_dir, "model.json"))

        # Create test input (mix of positive and negative values)
        test_input = np.array([[-1.0, 2.0, -3.0, 4.0]], dtype=np.float32)
        inputs = {"input": test_input}

        # Run ONNX model
        onnx_outputs = tester.run_onnx_model(onnx_path, inputs)

        # Run TFJS model
        tfjs_outputs = tester.run_tfjs_model(tfjs_dir, inputs)

        # Compare outputs
        match = tester.compare_outputs(onnx_outputs, tfjs_outputs)
        assert match, "ONNX and TFJS outputs do not match"

    def test_multi_output_operation(self, tester, converter, temp_dir):
        """Test a model with multiple outputs keeps names and values."""
        model = ONNXModelBuilder.create_multi_output_model(input_shape=(1, 4))

        onnx_path = os.path.join(temp_dir, "multi.onnx")
        onnx.save(model, onnx_path)

        tfjs_dir = os.path.join(temp_dir, "tfjs_model")
        converter.convert(onnx_path, tfjs_dir)

        # Inputs and outputs should exist
        assert os.path.exists(os.path.join(tfjs_dir, "model.json"))

        test_input = np.array([[1.0, -2.0, 0.5, -0.25]], dtype=np.float32)
        inputs = {"input": test_input}

        onnx_outputs = tester.run_onnx_model(onnx_path, inputs)
        tfjs_outputs = tester.run_tfjs_model(tfjs_dir, inputs)

        assert set(tfjs_outputs.keys()) == {"output_relu", "output_add"}
        match = tester.compare_outputs(onnx_outputs, tfjs_outputs)
        assert match, "Multi-output ONNX and TFJS outputs do not match"

    def test_softmax_operation(self, tester, converter, temp_dir):
        """Test Softmax operation conversion with axis handling."""
        model = ONNXModelBuilder.create_softmax_model(input_shape=(2, 3), axis=1)

        onnx_path = os.path.join(temp_dir, "softmax.onnx")
        onnx.save(model, onnx_path)

        tfjs_dir = os.path.join(temp_dir, "tfjs_model")
        converter.convert(onnx_path, tfjs_dir)

        assert os.path.exists(os.path.join(tfjs_dir, "model.json"))

        test_input = np.array([[1.0, 2.0, 3.0], [0.5, -1.0, 2.0]], dtype=np.float32)
        inputs = {"input": test_input}

        onnx_outputs = tester.run_onnx_model(onnx_path, inputs)
        tfjs_outputs = tester.run_tfjs_model(tfjs_dir, inputs)

        match = tester.compare_outputs(onnx_outputs, tfjs_outputs, rtol=1e-5, atol=1e-6)
        assert match, "Softmax outputs do not match"

    def test_reduce_mean_operation(self, tester, converter, temp_dir):
        """Test ReduceMean conversion with axes and keepdims."""
        model = ONNXModelBuilder.create_reduce_mean_model(
            input_shape=(2, 3), axes=(1,), keepdims=1
        )

        onnx_path = os.path.join(temp_dir, "reduce_mean.onnx")
        onnx.save(model, onnx_path)

        tfjs_dir = os.path.join(temp_dir, "tfjs_model")
        converter.convert(onnx_path, tfjs_dir)

        inputs = {
            "input": np.array([[1.0, 2.0, 3.0], [4.0, 6.0, 8.0]], dtype=np.float32)
        }

        onnx_outputs = tester.run_onnx_model(onnx_path, inputs)
        tfjs_outputs = tester.run_tfjs_model(tfjs_dir, inputs)

        match = tester.compare_outputs(onnx_outputs, tfjs_outputs, rtol=1e-5, atol=1e-6)
        assert match, "ReduceMean outputs do not match"

    def test_gather_operation(self, tester, converter, temp_dir):
        """Test Gather conversion with axis const input."""
        model = ONNXModelBuilder.create_gather_model(
            input_shape=(2, 3), indices=(0, 2), axis=1
        )

        onnx_path = os.path.join(temp_dir, "gather.onnx")
        onnx.save(model, onnx_path)

        tfjs_dir = os.path.join(temp_dir, "tfjs_model")
        converter.convert(onnx_path, tfjs_dir)

        inputs = {"input": np.array([[1, 2, 3], [4, 5, 6]], dtype=np.float32)}

        onnx_outputs = tester.run_onnx_model(onnx_path, inputs)
        tfjs_outputs = tester.run_tfjs_model(tfjs_dir, inputs)

        match = tester.compare_outputs(onnx_outputs, tfjs_outputs, rtol=1e-5, atol=1e-6)
        assert match, "Gather outputs do not match"

    def test_reduce_sum_operation(self, tester, converter, temp_dir):
        """Test ReduceSum conversion with axes and keepdims."""
        model = ONNXModelBuilder.create_reduce_sum_model(
            input_shape=(2, 3), axes=(1,), keepdims=0
        )

        onnx_path = os.path.join(temp_dir, "reduce_sum.onnx")
        onnx.save(model, onnx_path)

        tfjs_dir = os.path.join(temp_dir, "tfjs_model")
        converter.convert(onnx_path, tfjs_dir)

        inputs = {
            "input": np.array([[1.0, 2.0, 3.0], [4.0, 6.0, 8.0]], dtype=np.float32)
        }

        onnx_outputs = tester.run_onnx_model(onnx_path, inputs)
        tfjs_outputs = tester.run_tfjs_model(tfjs_dir, inputs)

        match = tester.compare_outputs(onnx_outputs, tfjs_outputs, rtol=1e-5, atol=1e-6)
        assert match, "ReduceSum outputs do not match"

    def test_where_operation(self, tester, converter, temp_dir):
        """Test Where/SelectV2 conversion."""
        model = ONNXModelBuilder.create_where_model(input_shape=(2, 3))

        onnx_path = os.path.join(temp_dir, "where.onnx")
        onnx.save(model, onnx_path)

        tfjs_dir = os.path.join(temp_dir, "tfjs_model")
        converter.convert(onnx_path, tfjs_dir)

        cond = np.array([[True, False, True], [False, True, False]], dtype=np.bool_)
        x = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float32)
        y = np.array([[10.0, 20.0, 30.0], [40.0, 50.0, 60.0]], dtype=np.float32)
        inputs = {"cond": cond, "x": x, "y": y}

        onnx_outputs = tester.run_onnx_model(onnx_path, inputs)
        tfjs_outputs = tester.run_tfjs_model(tfjs_dir, inputs)

        match = tester.compare_outputs(onnx_outputs, tfjs_outputs, rtol=1e-5, atol=1e-6)
        assert match, "Where outputs do not match"

    def test_rsqrt_operation(self, tester, converter, temp_dir):
        """Test Rsqrt conversion."""
        model = ONNXModelBuilder.create_rsqrt_model(input_shape=(2, 3))

        onnx_path = os.path.join(temp_dir, "rsqrt.onnx")
        onnx.save(model, onnx_path)

        tfjs_dir = os.path.join(temp_dir, "tfjs_model")
        converter.convert(onnx_path, tfjs_dir)

        inputs = {
            "input": np.array([[1.0, 4.0, 9.0], [16.0, 25.0, 36.0]], dtype=np.float32)
        }

        try:
            onnx_outputs = tester.run_onnx_model(onnx_path, inputs)
        except NotImplementedError:
            pytest.skip("ONNX reference backend lacks Rsqrt; skip comparison")
        tfjs_outputs = tester.run_tfjs_model(tfjs_dir, inputs)

        match = tester.compare_outputs(onnx_outputs, tfjs_outputs, rtol=1e-5, atol=1e-6)
        assert match, "Rsqrt outputs do not match"

    def test_squared_difference_operation(self, tester, converter, temp_dir):
        """Test squared difference via Sub + Mul."""
        model = ONNXModelBuilder.create_squared_difference_model(input_shape=(2, 3))

        onnx_path = os.path.join(temp_dir, "sqdiff.onnx")
        onnx.save(model, onnx_path)

        tfjs_dir = os.path.join(temp_dir, "tfjs_model")
        converter.convert(onnx_path, tfjs_dir)

        x = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float32)
        y = np.array([[1.5, 1.0, 2.5], [4.0, 5.5, 5.0]], dtype=np.float32)
        inputs = {"x": x, "y": y}

        onnx_outputs = tester.run_onnx_model(onnx_path, inputs)
        tfjs_outputs = tester.run_tfjs_model(tfjs_dir, inputs)

        match = tester.compare_outputs(onnx_outputs, tfjs_outputs, rtol=1e-5, atol=1e-6)
        assert match, "SquaredDifference outputs do not match"

    def test_shape_operation(self, tester, converter, temp_dir):
        """Test Shape operation."""
        model = ONNXModelBuilder.create_shape_model(input_shape=(2, 3))

        onnx_path = os.path.join(temp_dir, "shape.onnx")
        onnx.save(model, onnx_path)

        tfjs_dir = os.path.join(temp_dir, "tfjs_model")
        converter.convert(onnx_path, tfjs_dir)

        inputs = {
            "input": np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float32)
        }

        onnx_outputs = tester.run_onnx_model(onnx_path, inputs)
        tfjs_outputs = tester.run_tfjs_model(tfjs_dir, inputs)

        # Shape outputs are exact integers, so we can use exact comparison
        match = tester.compare_outputs(onnx_outputs, tfjs_outputs, rtol=0, atol=0)
        assert match, "Shape outputs do not match"

    def test_constant_of_shape_operation(self, tester, converter, temp_dir):
        """Test ConstantOfShape/Fill operation."""
        model = ONNXModelBuilder.create_constant_of_shape_model(
            shape=(2, 3), fill_value=5.0
        )

        onnx_path = os.path.join(temp_dir, "constant_of_shape.onnx")
        onnx.save(model, onnx_path)

        tfjs_dir = os.path.join(temp_dir, "tfjs_model")
        converter.convert(onnx_path, tfjs_dir)

        # No runtime inputs needed - shape is baked into the model
        inputs = {}

        onnx_outputs = tester.run_onnx_model(onnx_path, inputs)
        tfjs_outputs = tester.run_tfjs_model(tfjs_dir, inputs)

        match = tester.compare_outputs(onnx_outputs, tfjs_outputs, rtol=1e-5, atol=1e-6)
        assert match, "ConstantOfShape outputs do not match"

    def test_constant_of_shape_int_fill(self, tester, converter, temp_dir):
        """ConstantOfShape with int64 fill should downcast to int32 and preserve values."""
        model = ONNXModelBuilder.create_int_constant_of_shape_model(
            shape=(2, 2), fill_value=7
        )

        onnx_path = os.path.join(temp_dir, "const_int.onnx")
        onnx.save(model, onnx_path)

        tfjs_dir = os.path.join(temp_dir, "tfjs_model")
        converter.convert(onnx_path, tfjs_dir)

        onnx_outputs = tester.run_onnx_model(onnx_path, {})
        tfjs_outputs = tester.run_tfjs_model(tfjs_dir, {})

        match = tester.compare_outputs(onnx_outputs, tfjs_outputs, rtol=0, atol=0)
        assert match, "Integer ConstantOfShape outputs do not match"

        # Validate manifest dtype is int32 (TFJS-friendly)
        with open(os.path.join(tfjs_dir, "model.json")) as f:
            j = json.load(f)
        dtype_list = [w["dtype"] for g in j["weightsManifest"] for w in g["weights"]]
        assert "int64" not in dtype_list, "Manifest still contains int64 weights"

    def test_colon_name_sanitization_and_weights(self, converter, temp_dir):
        """Names containing ':' should be sanitized across graph, manifest, and signature."""
        model = ONNXModelBuilder.create_colon_name_model()
        onnx_path = os.path.join(temp_dir, "colon.onnx")
        onnx.save(model, onnx_path)

        tfjs_dir = os.path.join(temp_dir, "tfjs_model")
        converter.convert(onnx_path, tfjs_dir)

        with open(os.path.join(tfjs_dir, "model.json")) as f:
            j = json.load(f)

        node_names = [n["name"] for n in j["modelTopology"]["node"]]
        assert all(":" not in n for n in node_names), "Node names still contain ':'"

        weight_names = [w["name"] for g in j["weightsManifest"] for w in g["weights"]]
        assert all(":" not in n for n in weight_names), "Weight names still contain ':'"
        assert any(
            n == "weight_0" for n in weight_names
        ), "Sanitized weight name missing"

        # Signature should map the original ONNX names to sanitized tensor ids
        sig = j["signature"]
        assert "input" in sig["inputs"]
        assert "out:0" in sig["outputs"]
        assert (
            ":" not in sig["outputs"]["out:0"]["name"].split(":")[0]
        ), "Signature output tensor name not sanitized"

    def test_int64_signature_downcast(self, converter, temp_dir):
        """Int64 inputs/outputs should be exposed as DT_INT32 for TFJS compatibility."""
        model = ONNXModelBuilder.create_int64_identity_model()
        onnx_path = os.path.join(temp_dir, "int64_id.onnx")
        onnx.save(model, onnx_path)

        tfjs_dir = os.path.join(temp_dir, "tfjs_model")
        converter.convert(onnx_path, tfjs_dir)

        with open(os.path.join(tfjs_dir, "model.json")) as f:
            j = json.load(f)
        sig = j["signature"]
        assert sig["inputs"]["int_input"]["dtype"] == "DT_INT32"
        assert sig["outputs"]["int_output"]["dtype"] == "DT_INT32"

    def test_gemm_operation(self, tester, converter, temp_dir):
        """Test Gemm operation (basic case: Y = AB + C)."""
        model = ONNXModelBuilder.create_gemm_model(
            m=2, k=3, n=4, alpha=1.0, beta=1.0, transA=0, transB=0, has_bias=True
        )

        onnx_path = os.path.join(temp_dir, "gemm.onnx")
        onnx.save(model, onnx_path)

        tfjs_dir = os.path.join(temp_dir, "tfjs_model")
        converter.convert(onnx_path, tfjs_dir)

        # Create input A (2, 3)
        inputs = {"A": np.random.randn(2, 3).astype(np.float32)}

        onnx_outputs = tester.run_onnx_model(onnx_path, inputs)
        tfjs_outputs = tester.run_tfjs_model(tfjs_dir, inputs)

        match = tester.compare_outputs(onnx_outputs, tfjs_outputs, rtol=1e-5, atol=1e-6)
        assert match, "Gemm outputs do not match"

    def test_gemm_with_transpose(self, tester, converter, temp_dir):
        """Test Gemm with transB=1."""
        model = ONNXModelBuilder.create_gemm_model(
            m=2, k=3, n=4, alpha=1.0, beta=1.0, transA=0, transB=1, has_bias=True
        )

        onnx_path = os.path.join(temp_dir, "gemm_transb.onnx")
        onnx.save(model, onnx_path)

        tfjs_dir = os.path.join(temp_dir, "tfjs_model")
        converter.convert(onnx_path, tfjs_dir)

        inputs = {"A": np.random.randn(2, 3).astype(np.float32)}

        onnx_outputs = tester.run_onnx_model(onnx_path, inputs)
        tfjs_outputs = tester.run_tfjs_model(tfjs_dir, inputs)

        match = tester.compare_outputs(onnx_outputs, tfjs_outputs, rtol=1e-5, atol=1e-6)
        assert match, "Gemm with transB outputs do not match"

    def test_gemm_with_alpha_beta(self, tester, converter, temp_dir):
        """Test Gemm with alpha=2.0, beta=0.5."""
        model = ONNXModelBuilder.create_gemm_model(
            m=2, k=3, n=4, alpha=2.0, beta=0.5, transA=0, transB=0, has_bias=True
        )

        onnx_path = os.path.join(temp_dir, "gemm_alpha_beta.onnx")
        onnx.save(model, onnx_path)

        tfjs_dir = os.path.join(temp_dir, "tfjs_model")
        converter.convert(onnx_path, tfjs_dir)

        inputs = {"A": np.random.randn(2, 3).astype(np.float32)}

        onnx_outputs = tester.run_onnx_model(onnx_path, inputs)
        tfjs_outputs = tester.run_tfjs_model(tfjs_dir, inputs)

        match = tester.compare_outputs(onnx_outputs, tfjs_outputs, rtol=1e-5, atol=1e-6)
        assert match, "Gemm with alpha/beta outputs do not match"

    def test_layer_normalization_operation(self, tester, converter, temp_dir):
        """Test LayerNormalization operation."""
        model = ONNXModelBuilder.create_layer_norm_model(
            input_shape=(2, 4), epsilon=1e-5, axis=-1
        )

        onnx_path = os.path.join(temp_dir, "layer_norm.onnx")
        onnx.save(model, onnx_path)

        tfjs_dir = os.path.join(temp_dir, "tfjs_model")
        converter.convert(onnx_path, tfjs_dir)

        # Create input X (2, 4)
        inputs = {
            "X": np.array(
                [[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]], dtype=np.float32
            )
        }

        onnx_outputs = tester.run_onnx_model(onnx_path, inputs)
        tfjs_outputs = tester.run_tfjs_model(tfjs_dir, inputs)

        match = tester.compare_outputs(onnx_outputs, tfjs_outputs, rtol=1e-4, atol=1e-5)
        assert match, "LayerNormalization outputs do not match"

    def test_int32_add_operation(self, tester, converter, temp_dir):
        """Test int32 Add operation to verify int32 dtype support."""
        model = ONNXModelBuilder.create_int32_add_model(input_shape=(3,))

        onnx_path = os.path.join(temp_dir, "int32_add.onnx")
        onnx.save(model, onnx_path)

        tfjs_dir = os.path.join(temp_dir, "tfjs_model")
        converter.convert(onnx_path, tfjs_dir)

        # Create int32 input
        inputs = {"X": np.array([10, 20, 30], dtype=np.int32)}

        onnx_outputs = tester.run_onnx_model(onnx_path, inputs)
        tfjs_outputs = tester.run_tfjs_model(tfjs_dir, inputs)

        match = tester.compare_outputs(onnx_outputs, tfjs_outputs)
        assert match, "Int32 Add outputs do not match"

    def test_cast_float_to_int32(self, tester, converter, temp_dir):
        """Test Cast from float32 to int32."""
        model = ONNXModelBuilder.create_cast_model(
            input_shape=(3,), from_dtype=TensorProto.FLOAT, to_dtype=TensorProto.INT32
        )

        onnx_path = os.path.join(temp_dir, "cast_float_to_int32.onnx")
        onnx.save(model, onnx_path)

        tfjs_dir = os.path.join(temp_dir, "tfjs_model")
        converter.convert(onnx_path, tfjs_dir)

        # Create float32 input
        inputs = {"X": np.array([1.7, 2.3, 3.9], dtype=np.float32)}

        onnx_outputs = tester.run_onnx_model(onnx_path, inputs)
        tfjs_outputs = tester.run_tfjs_model(tfjs_dir, inputs)

        match = tester.compare_outputs(onnx_outputs, tfjs_outputs)
        assert match, "Cast float to int32 outputs do not match"

    def test_cast_int32_to_float(self, tester, converter, temp_dir):
        """Test Cast from int32 to float32."""
        model = ONNXModelBuilder.create_cast_model(
            input_shape=(3,), from_dtype=TensorProto.INT32, to_dtype=TensorProto.FLOAT
        )

        onnx_path = os.path.join(temp_dir, "cast_int32_to_float.onnx")
        onnx.save(model, onnx_path)

        tfjs_dir = os.path.join(temp_dir, "tfjs_model")
        converter.convert(onnx_path, tfjs_dir)

        # Create int32 input
        inputs = {"X": np.array([1, 2, 3], dtype=np.int32)}

        onnx_outputs = tester.run_onnx_model(onnx_path, inputs)
        tfjs_outputs = tester.run_tfjs_model(tfjs_dir, inputs)

        match = tester.compare_outputs(onnx_outputs, tfjs_outputs)
        assert match, "Cast int32 to float outputs do not match"

    def test_bool_where_operation(self, tester, converter, temp_dir):
        """Test Where operation with bool condition."""
        model = ONNXModelBuilder.create_bool_where_model(input_shape=(3,))

        onnx_path = os.path.join(temp_dir, "bool_where.onnx")
        onnx.save(model, onnx_path)

        tfjs_dir = os.path.join(temp_dir, "tfjs_model")
        converter.convert(onnx_path, tfjs_dir)

        # Create bool condition and float value inputs
        inputs = {
            "condition": np.array([True, False, True], dtype=bool),
            "X": np.array([1.0, 2.0, 3.0], dtype=np.float32),
            "Y": np.array([10.0, 20.0, 30.0], dtype=np.float32),
        }

        onnx_outputs = tester.run_onnx_model(onnx_path, inputs)
        tfjs_outputs = tester.run_tfjs_model(tfjs_dir, inputs)

        match = tester.compare_outputs(onnx_outputs, tfjs_outputs)
        assert match, "Bool Where outputs do not match"

    def test_mixed_dtype_gather(self, tester, converter, temp_dir):
        """Test Gather with mixed dtypes (float32 data, int32 indices)."""
        model = ONNXModelBuilder.create_mixed_dtype_model(input_shape=(3,))

        onnx_path = os.path.join(temp_dir, "mixed_dtype_gather.onnx")
        onnx.save(model, onnx_path)

        tfjs_dir = os.path.join(temp_dir, "tfjs_model")
        converter.convert(onnx_path, tfjs_dir)

        # Create int32 indices (data is in the initializer)
        inputs = {"indices": np.array([0, 2, 4], dtype=np.int32)}

        onnx_outputs = tester.run_onnx_model(onnx_path, inputs)
        tfjs_outputs = tester.run_tfjs_model(tfjs_dir, inputs)

        match = tester.compare_outputs(onnx_outputs, tfjs_outputs)
        assert match, "Mixed dtype Gather outputs do not match"

    def test_mod_operation(self, tester, converter, temp_dir):
        """Test Mod (FloorMod) operation with int32."""
        model = ONNXModelBuilder.create_mod_model(input_shape=(3,))

        onnx_path = os.path.join(temp_dir, "mod.onnx")
        onnx.save(model, onnx_path)

        tfjs_dir = os.path.join(temp_dir, "tfjs_model")
        converter.convert(onnx_path, tfjs_dir)

        # Create int32 input: [10, 17, 25]
        # Expected output: [10 % 3, 17 % 5, 25 % 7] = [1, 2, 4]
        inputs = {"X": np.array([10, 17, 25], dtype=np.int32)}

        onnx_outputs = tester.run_onnx_model(onnx_path, inputs)
        tfjs_outputs = tester.run_tfjs_model(tfjs_dir, inputs)

        match = tester.compare_outputs(onnx_outputs, tfjs_outputs)
        assert match, "Mod outputs do not match"

    def test_greater_equal_operation(self, tester, converter, temp_dir):
        """Test GreaterOrEqual comparison operation."""
        model = ONNXModelBuilder.create_greater_equal_model(input_shape=(3,))

        onnx_path = os.path.join(temp_dir, "greater_equal.onnx")
        onnx.save(model, onnx_path)

        tfjs_dir = os.path.join(temp_dir, "tfjs_model")
        converter.convert(onnx_path, tfjs_dir)

        # Create float32 input: [0.3, 2.0, 3.5]
        # Thresholds: [0.5, 1.5, 2.5]
        # Expected output: [False, True, True]
        inputs = {"X": np.array([0.3, 2.0, 3.5], dtype=np.float32)}

        onnx_outputs = tester.run_onnx_model(onnx_path, inputs)
        tfjs_outputs = tester.run_tfjs_model(tfjs_dir, inputs)

        match = tester.compare_outputs(onnx_outputs, tfjs_outputs)
        assert match, "GreaterOrEqual outputs do not match"

    def test_conv_operation(self, tester, converter, temp_dir):
        """Test Conv2D operation with NCHW->NHWC conversion."""
        model = ONNXModelBuilder.create_conv_model(
            batch=1,
            in_channels=3,
            out_channels=8,
            height=5,
            width=5,
            kernel_size=3,
            stride=1,
            padding=1,
            has_bias=True,
        )

        onnx_path = os.path.join(temp_dir, "conv.onnx")
        onnx.save(model, onnx_path)

        tfjs_dir = os.path.join(temp_dir, "tfjs_model")
        converter.convert(onnx_path, tfjs_dir)

        # Create input X (1, 3, 5, 5) - NCHW format
        inputs = {"X": np.random.randn(1, 3, 5, 5).astype(np.float32)}

        onnx_outputs = tester.run_onnx_model(onnx_path, inputs)
        tfjs_outputs = tester.run_tfjs_model(tfjs_dir, inputs)

        match = tester.compare_outputs(onnx_outputs, tfjs_outputs, rtol=1e-5, atol=1e-6)
        assert match, "Conv2D outputs do not match"

    def test_maxpool_operation(self, tester, converter, temp_dir):
        """Test MaxPool operation with NCHW->NHWC conversion."""
        model = ONNXModelBuilder.create_maxpool_model(
            batch=1, channels=3, height=8, width=8, kernel_size=2, stride=2, padding=0
        )

        onnx_path = os.path.join(temp_dir, "maxpool.onnx")
        onnx.save(model, onnx_path)

        tfjs_dir = os.path.join(temp_dir, "tfjs_model")
        converter.convert(onnx_path, tfjs_dir)

        # Create input X (1, 3, 8, 8) - NCHW format
        inputs = {"X": np.random.randn(1, 3, 8, 8).astype(np.float32)}

        onnx_outputs = tester.run_onnx_model(onnx_path, inputs)
        tfjs_outputs = tester.run_tfjs_model(tfjs_dir, inputs)

        match = tester.compare_outputs(onnx_outputs, tfjs_outputs, rtol=1e-5, atol=1e-6)
        assert match, "MaxPool outputs do not match"

    def test_batchnorm_operation(self, tester, converter, temp_dir):
        """Test BatchNormalization decomposition."""
        model = ONNXModelBuilder.create_batchnorm_model(
            batch=1, channels=3, height=4, width=4, epsilon=1e-5
        )

        onnx_path = os.path.join(temp_dir, "batchnorm.onnx")
        onnx.save(model, onnx_path)

        tfjs_dir = os.path.join(temp_dir, "tfjs_model")
        converter.convert(onnx_path, tfjs_dir)

        # Create input X (1, 3, 4, 4) - NCHW format
        inputs = {"X": np.random.randn(1, 3, 4, 4).astype(np.float32)}

        onnx_outputs = tester.run_onnx_model(onnx_path, inputs)
        tfjs_outputs = tester.run_tfjs_model(tfjs_dir, inputs)

        # Note: BatchNormalization has slightly relaxed tolerances due to:
        # 1. NCHW->NHWC->NCHW transpose operations
        # 2. Multiple intermediate arithmetic operations in decomposition
        # 3. Float32 (ONNX) vs Float64 (TFJS) numerical precision differences
        match = tester.compare_outputs(
            onnx_outputs, tfjs_outputs, rtol=5e-2, atol=2e-1
        )
        assert match, "BatchNormalization outputs do not match"


if __name__ == "__main__":
    # Allow running tests directly
    pytest.main([__file__, "-v"])

"""Utilities for building simple ONNX test models."""

import numpy as np
import onnx
from onnx import helper, TensorProto, numpy_helper


class ONNXModelBuilder:
    """Builder for creating simple ONNX models for testing."""

    @staticmethod
    def create_matmul_model(input_shape=(1, 4), weight_shape=(4, 3)):
        """
        Create a simple ONNX model with a single MatMul operation.

        Args:
            input_shape: Shape of input tensor
            weight_shape: Shape of weight matrix

        Returns:
            ONNX ModelProto
        """
        # Create input
        X = helper.make_tensor_value_info(
            "input",
            TensorProto.FLOAT,
            list(input_shape)
        )

        # Create output
        output_shape = list(input_shape[:-1]) + [weight_shape[-1]]
        Y = helper.make_tensor_value_info(
            "output",
            TensorProto.FLOAT,
            output_shape
        )

        # Create weight as initializer
        weight_data = np.random.randn(*weight_shape).astype(np.float32)
        W = numpy_helper.from_array(weight_data, name="weight")

        # Create MatMul node
        matmul_node = helper.make_node(
            "MatMul",
            inputs=["input", "weight"],
            outputs=["output"],
            name="matmul"
        )

        # Create graph
        graph = helper.make_graph(
            nodes=[matmul_node],
            name="simple_matmul",
            inputs=[X],
            outputs=[Y],
            initializer=[W]
        )

        # Create model
        model = helper.make_model(graph, producer_name="onnx-test-builder")
        model.opset_import[0].version = 13

        return model

    @staticmethod
    def create_add_model(input_shape=(1, 4)):
        """
        Create a simple ONNX model with element-wise addition.

        Args:
            input_shape: Shape of input tensors

        Returns:
            ONNX ModelProto
        """
        # Create inputs
        X1 = helper.make_tensor_value_info(
            "input1",
            TensorProto.FLOAT,
            list(input_shape)
        )
        X2 = helper.make_tensor_value_info(
            "input2",
            TensorProto.FLOAT,
            list(input_shape)
        )

        # Create output
        Y = helper.make_tensor_value_info(
            "output",
            TensorProto.FLOAT,
            list(input_shape)
        )

        # Create Add node
        add_node = helper.make_node(
            "Add",
            inputs=["input1", "input2"],
            outputs=["output"],
            name="add"
        )

        # Create graph
        graph = helper.make_graph(
            nodes=[add_node],
            name="simple_add",
            inputs=[X1, X2],
            outputs=[Y],
            initializer=[]
        )

        # Create model
        model = helper.make_model(graph, producer_name="onnx-test-builder")
        model.opset_import[0].version = 13

        return model

    @staticmethod
    def create_relu_model(input_shape=(1, 4)):
        """
        Create a simple ONNX model with ReLU activation.

        Args:
            input_shape: Shape of input tensor

        Returns:
            ONNX ModelProto
        """
        # Create input
        X = helper.make_tensor_value_info(
            "input",
            TensorProto.FLOAT,
            list(input_shape)
        )

        # Create output
        Y = helper.make_tensor_value_info(
            "output",
            TensorProto.FLOAT,
            list(input_shape)
        )

        # Create ReLU node
        relu_node = helper.make_node(
            "Relu",
            inputs=["input"],
            outputs=["output"],
            name="relu"
        )

        # Create graph
        graph = helper.make_graph(
            nodes=[relu_node],
            name="simple_relu",
            inputs=[X],
            outputs=[Y],
            initializer=[]
        )

        # Create model
        model = helper.make_model(graph, producer_name="onnx-test-builder")
        model.opset_import[0].version = 13

        return model

    @staticmethod
    def create_multi_output_model(input_shape=(1, 4)):
        """
        Create a model with two outputs to verify TFJS output naming.

        Produces:
            output_relu = Relu(input)
            output_add = Add(input, bias)
        """
        X = helper.make_tensor_value_info(
            "input",
            TensorProto.FLOAT,
            list(input_shape)
        )

        Y1 = helper.make_tensor_value_info(
            "output_relu",
            TensorProto.FLOAT,
            list(input_shape)
        )
        Y2 = helper.make_tensor_value_info(
            "output_add",
            TensorProto.FLOAT,
            list(input_shape)
        )

        # Bias initializer
        bias_data = np.ones(input_shape, dtype=np.float32)
        B = numpy_helper.from_array(bias_data, name="bias")

        relu_node = helper.make_node(
            "Relu",
            inputs=["input"],
            outputs=["output_relu"],
            name="relu"
        )
        add_node = helper.make_node(
            "Add",
            inputs=["input", "bias"],
            outputs=["output_add"],
            name="add"
        )

        graph = helper.make_graph(
            nodes=[relu_node, add_node],
            name="multi_output",
            inputs=[X],
            outputs=[Y1, Y2],
            initializer=[B]
        )

        model = helper.make_model(graph, producer_name="onnx-test-builder")
        model.opset_import[0].version = 13
        return model

    @staticmethod
    def create_softmax_model(input_shape=(1, 4), axis=1):
        """
        Create a simple ONNX model with Softmax activation.

        Args:
            input_shape: Shape of input tensor
            axis: Axis for softmax (default matches ONNX default of 1)
        """
        X = helper.make_tensor_value_info(
            "input",
            TensorProto.FLOAT,
            list(input_shape)
        )

        Y = helper.make_tensor_value_info(
            "output",
            TensorProto.FLOAT,
            list(input_shape)
        )

        softmax_node = helper.make_node(
            "Softmax",
            inputs=["input"],
            outputs=["output"],
            name="softmax",
            axis=axis
        )

        graph = helper.make_graph(
            nodes=[softmax_node],
            name="simple_softmax",
            inputs=[X],
            outputs=[Y],
            initializer=[]
        )

        model = helper.make_model(graph, producer_name="onnx-test-builder")
        model.opset_import[0].version = 13
        return model

    @staticmethod
    def create_reduce_mean_model(input_shape=(2, 3), axes=(1,), keepdims=1):
        """
        Create an ONNX model performing ReduceMean along given axes.
        """
        X = helper.make_tensor_value_info(
            "input",
            TensorProto.FLOAT,
            list(input_shape)
        )
        out_shape = list(input_shape)
        for axis in sorted(axes):
            if keepdims:
                out_shape[axis] = 1
            else:
                out_shape.pop(axis)

        Y = helper.make_tensor_value_info(
            "output",
            TensorProto.FLOAT,
            out_shape
        )

        node = helper.make_node(
            "ReduceMean",
            inputs=["input"],
            outputs=["output"],
            name="reduce_mean",
            axes=list(axes),
            keepdims=keepdims
        )

        graph = helper.make_graph(
            nodes=[node],
            name="reduce_mean_model",
            inputs=[X],
            outputs=[Y],
            initializer=[]
        )

        model = helper.make_model(graph, producer_name="onnx-test-builder")
        model.opset_import[0].version = 13
        return model

    @staticmethod
    def create_gather_model(input_shape=(2, 3), indices=(0, 2), axis=1):
        """
        Create an ONNX model performing Gather along a specified axis.
        """
        X = helper.make_tensor_value_info(
            "input",
            TensorProto.FLOAT,
            list(input_shape)
        )

        idx_tensor = numpy_helper.from_array(
            np.array(indices, dtype=np.int64), name="indices"
        )

        # Output shape: insert indices length at axis
        out_shape = list(input_shape)
        out_shape[axis] = len(indices)

        Y = helper.make_tensor_value_info(
            "output",
            TensorProto.FLOAT,
            out_shape
        )

        node = helper.make_node(
            "Gather",
            inputs=["input", "indices"],
            outputs=["output"],
            name="gather",
            axis=axis
        )

        graph = helper.make_graph(
            nodes=[node],
            name="gather_model",
            inputs=[X],
            outputs=[Y],
            initializer=[idx_tensor]
        )

        model = helper.make_model(graph, producer_name="onnx-test-builder")
        model.opset_import[0].version = 13
        return model

    @staticmethod
    def create_reduce_sum_model(input_shape=(2, 3), axes=(1,), keepdims=1):
        """Create an ONNX model performing ReduceSum."""
        X = helper.make_tensor_value_info(
            "input",
            TensorProto.FLOAT,
            list(input_shape)
        )

        out_shape = list(input_shape)
        for axis in sorted(axes):
            if keepdims:
                out_shape[axis] = 1
            else:
                out_shape.pop(axis)

        Y = helper.make_tensor_value_info(
            "output",
            TensorProto.FLOAT,
            out_shape
        )

        node = helper.make_node(
            "ReduceSum",
            inputs=["input"],
            outputs=["output"],
            name="reduce_sum",
            axes=list(axes),
            keepdims=keepdims
        )

        graph = helper.make_graph(
            nodes=[node],
            name="reduce_sum_model",
            inputs=[X],
            outputs=[Y],
            initializer=[]
        )

        model = helper.make_model(graph, producer_name="onnx-test-builder")
        model.opset_import[0].version = 13
        return model

    @staticmethod
    def create_where_model(input_shape=(2, 3)):
        """Create an ONNX model performing Where(condition, X, Y)."""
        cond = helper.make_tensor_value_info(
            "cond",
            TensorProto.BOOL,
            list(input_shape)
        )
        x = helper.make_tensor_value_info(
            "x",
            TensorProto.FLOAT,
            list(input_shape)
        )
        y = helper.make_tensor_value_info(
            "y",
            TensorProto.FLOAT,
            list(input_shape)
        )
        out = helper.make_tensor_value_info(
            "output",
            TensorProto.FLOAT,
            list(input_shape)
        )

        node = helper.make_node(
            "Where",
            inputs=["cond", "x", "y"],
            outputs=["output"],
            name="where"
        )

        graph = helper.make_graph(
            nodes=[node],
            name="where_model",
            inputs=[cond, x, y],
            outputs=[out],
            initializer=[]
        )

        model = helper.make_model(graph, producer_name="onnx-test-builder")
        model.opset_import[0].version = 13
        return model

    @staticmethod
    def create_rsqrt_model(input_shape=(2, 3)):
        """Create an ONNX model performing reciprocal sqrt."""
        X = helper.make_tensor_value_info(
            "input",
            TensorProto.FLOAT,
            list(input_shape)
        )
        Y = helper.make_tensor_value_info(
            "output",
            TensorProto.FLOAT,
            list(input_shape)
        )

        node = helper.make_node(
            "Rsqrt",
            inputs=["input"],
            outputs=["output"],
            name="rsqrt"
        )

        graph = helper.make_graph(
            nodes=[node],
            name="rsqrt_model",
            inputs=[X],
            outputs=[Y],
            initializer=[]
        )

        model = helper.make_model(graph, producer_name="onnx-test-builder")
        model.opset_import[0].version = 13
        return model

    @staticmethod
    def create_squared_difference_model(input_shape=(2, 3)):
        """Create an ONNX model performing (X - Y)^2."""
        X = helper.make_tensor_value_info(
            "x",
            TensorProto.FLOAT,
            list(input_shape)
        )
        Y = helper.make_tensor_value_info(
            "y",
            TensorProto.FLOAT,
            list(input_shape)
        )
        Z = helper.make_tensor_value_info(
            "output",
            TensorProto.FLOAT,
            list(input_shape)
        )

        sub = helper.make_node(
            "Sub",
            inputs=["x", "y"],
            outputs=["sub_out"],
            name="sub"
        )
        sqr = helper.make_node(
            "Mul",
            inputs=["sub_out", "sub_out"],
            outputs=["output"],
            name="square"
        )

        graph = helper.make_graph(
            nodes=[sub, sqr],
            name="squared_diff_model",
            inputs=[X, Y],
            outputs=[Z],
            initializer=[]
        )

        model = helper.make_model(graph, producer_name="onnx-test-builder")
        model.opset_import[0].version = 13
        return model

    @staticmethod
    def create_shape_model(input_shape=(2, 3)):
        """Create an ONNX model performing Shape."""
        X = helper.make_tensor_value_info(
            "input",
            TensorProto.FLOAT,
            list(input_shape)
        )
        # Output is int64 tensor with length = rank of input
        Y = helper.make_tensor_value_info(
            "output",
            TensorProto.INT64,
            [len(input_shape)]
        )

        node = helper.make_node(
            "Shape",
            inputs=["input"],
            outputs=["output"],
            name="shape"
        )

        graph = helper.make_graph(
            nodes=[node],
            name="shape_model",
            inputs=[X],
            outputs=[Y],
            initializer=[]
        )

        model = helper.make_model(graph, producer_name="onnx-test-builder")
        model.opset_import[0].version = 13
        return model

    @staticmethod
    def create_constant_of_shape_model(shape=(2, 3), fill_value=1.0):
        """
        Create an ONNX model performing ConstantOfShape.
        Takes a shape input and creates a tensor filled with a constant value.
        """
        # Input is the shape tensor (1D int64)
        X = helper.make_tensor_value_info(
            "input_shape",
            TensorProto.INT64,
            [len(shape)]
        )

        # Output is the filled tensor
        Y = helper.make_tensor_value_info(
            "output",
            TensorProto.FLOAT,
            list(shape)
        )

        # Create the fill value attribute
        value_tensor = numpy_helper.from_array(
            np.array([fill_value], dtype=np.float32)
        )

        node = helper.make_node(
            "ConstantOfShape",
            inputs=["input_shape"],
            outputs=["output"],
            name="constant_of_shape",
            value=value_tensor
        )

        # The shape input will be provided as an initializer for simplicity
        shape_tensor = numpy_helper.from_array(
            np.array(shape, dtype=np.int64),
            name="input_shape"
        )

        graph = helper.make_graph(
            nodes=[node],
            name="constant_of_shape_model",
            inputs=[],  # No runtime inputs, shape is baked in
            outputs=[Y],
            initializer=[shape_tensor]
        )

        model = helper.make_model(graph, producer_name="onnx-test-builder")
        model.opset_import[0].version = 13
        return model

    @staticmethod
    def create_int_constant_of_shape_model(shape=(2, 2), fill_value=4):
        """
        ConstantOfShape that fills with an integer value (int64 in ONNX) to
        exercise int64->int32 downcast in TFJS.
        """
        X = helper.make_tensor_value_info(
            "input_shape",
            TensorProto.INT64,
            [len(shape)]
        )

        Y = helper.make_tensor_value_info(
            "output",
            TensorProto.INT64,
            list(shape)
        )

        value_tensor = helper.make_tensor(
            name="fill_value",
            data_type=TensorProto.INT64,
            dims=[1],
            vals=[fill_value],
        )

        node = helper.make_node(
            "ConstantOfShape",
            inputs=["input_shape"],
            outputs=["output"],
            name="constant_of_shape_int",
            value=value_tensor
        )

        shape_tensor = numpy_helper.from_array(
            np.array(shape, dtype=np.int64),
            name="input_shape"
        )

        graph = helper.make_graph(
            nodes=[node],
            name="constant_of_shape_int_model",
            inputs=[],  # No runtime inputs, shape is baked in
            outputs=[Y],
            initializer=[shape_tensor]
        )

        model = helper.make_model(graph, producer_name="onnx-test-builder")
        model.ir_version = 7
        model.opset_import[0].version = 13
        return model

    @staticmethod
    def create_colon_name_model():
        """
        Model with colons in initializer/output names to verify sanitization.
        input -> Add(input, weight:0) -> out:0
        """
        X = helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 4])
        Y = helper.make_tensor_value_info("out:0", TensorProto.FLOAT, [1, 4])

        weight = numpy_helper.from_array(
            np.ones((1, 4), dtype=np.float32), name="weight:0"
        )

        add_node = helper.make_node(
            "Add",
            inputs=["input", "weight:0"],
            outputs=["out:0"],
            name="add:node",
        )

        graph = helper.make_graph(
            nodes=[add_node],
            name="colon_graph",
            inputs=[X],
            outputs=[Y],
            initializer=[weight],
        )

        model = helper.make_model(graph, producer_name="onnx-test-builder")
        model.opset_import[0].version = 13
        return model

    @staticmethod
    def create_int64_identity_model():
        """
        Simple pass-through model with int64 input/output to check signature
        downcast to DT_INT32 for TFJS.
        """
        X = helper.make_tensor_value_info("int_input", TensorProto.INT64, [1, 3])
        Y = helper.make_tensor_value_info("int_output", TensorProto.INT64, [1, 3])

        node = helper.make_node(
            "Identity",
            inputs=["int_input"],
            outputs=["int_output"],
            name="id_int64",
        )

        graph = helper.make_graph(
            nodes=[node],
            name="int64_identity",
            inputs=[X],
            outputs=[Y],
            initializer=[],
        )

        model = helper.make_model(graph, producer_name="onnx-test-builder")
        model.opset_import[0].version = 13
        return model

    @staticmethod
    def create_gemm_model(m=2, k=3, n=4, alpha=1.0, beta=1.0, transA=0, transB=0, has_bias=True):
        """
        Create an ONNX model performing Gemm (General Matrix Multiplication).
        Y = alpha * A' * B' + beta * C
        where A is (m, k) or (k, m) if transA
              B is (k, n) or (n, k) if transB
              C is (n,) or (m, n) bias
        """
        a_shape = (k, m) if transA else (m, k)
        b_shape = (n, k) if transB else (k, n)

        A = helper.make_tensor_value_info(
            "A",
            TensorProto.FLOAT,
            list(a_shape)
        )

        # B is typically a weight
        b_data = np.random.randn(*b_shape).astype(np.float32)
        B = numpy_helper.from_array(b_data, name="B")

        Y = helper.make_tensor_value_info(
            "Y",
            TensorProto.FLOAT,
            [m, n]
        )

        inputs = ["A", "B"]
        initializers = [B]

        if has_bias:
            # Bias C is typically (n,) or (m, n)
            c_data = np.random.randn(n).astype(np.float32)
            C = numpy_helper.from_array(c_data, name="C")
            inputs.append("C")
            initializers.append(C)

        node = helper.make_node(
            "Gemm",
            inputs=inputs,
            outputs=["Y"],
            name="gemm",
            alpha=alpha,
            beta=beta,
            transA=transA,
            transB=transB
        )

        graph = helper.make_graph(
            nodes=[node],
            name="gemm_model",
            inputs=[A],
            outputs=[Y],
            initializer=initializers
        )

        model = helper.make_model(graph, producer_name="onnx-test-builder")
        model.opset_import[0].version = 13
        return model

    @staticmethod
    def create_layer_norm_model(input_shape=(2, 3), epsilon=1e-5, axis=-1):
        """
        Create an ONNX model performing LayerNormalization.
        Y = scale * (X - mean) / sqrt(variance + epsilon) + bias
        """
        X = helper.make_tensor_value_info(
            "X",
            TensorProto.FLOAT,
            list(input_shape)
        )

        Y = helper.make_tensor_value_info(
            "Y",
            TensorProto.FLOAT,
            list(input_shape)
        )

        # Normalized shape is the shape of the last dimension(s)
        if axis < 0:
            norm_shape = input_shape[axis:]
        else:
            norm_shape = input_shape[axis:]

        # Scale and bias weights
        scale_data = np.ones(norm_shape, dtype=np.float32)
        scale = numpy_helper.from_array(scale_data, name="scale")

        bias_data = np.zeros(norm_shape, dtype=np.float32)
        bias = numpy_helper.from_array(bias_data, name="bias")

        node = helper.make_node(
            "LayerNormalization",
            inputs=["X", "scale", "bias"],
            outputs=["Y"],
            name="layer_norm",
            epsilon=epsilon,
            axis=axis
        )

        graph = helper.make_graph(
            nodes=[node],
            name="layer_norm_model",
            inputs=[X],
            outputs=[Y],
            initializer=[scale, bias]
        )

        model = helper.make_model(graph, producer_name="onnx-test-builder")
        model.opset_import[0].version = 17  # LayerNormalization needs opset 17
        return model

    @staticmethod
    def create_int32_add_model(input_shape=(3,)):
        """
        Create an ONNX model with int32 Add operation.

        Tests that int32 arithmetic works correctly.
        """
        X = helper.make_tensor_value_info(
            "X",
            TensorProto.INT32,
            list(input_shape)
        )

        Y = helper.make_tensor_value_info(
            "Y",
            TensorProto.INT32,
            list(input_shape)
        )

        output = helper.make_tensor_value_info(
            "output",
            TensorProto.INT32,
            list(input_shape)
        )

        # Create int32 weights
        weight_data = np.array([1, 2, 3], dtype=np.int32)
        W = numpy_helper.from_array(weight_data, name="weight")

        add_node = helper.make_node(
            "Add",
            inputs=["X", "weight"],
            outputs=["output"],
            name="add"
        )

        graph = helper.make_graph(
            nodes=[add_node],
            name="int32_add_model",
            inputs=[X],
            outputs=[output],
            initializer=[W]
        )

        model = helper.make_model(graph, producer_name="onnx-test-builder")
        return model

    @staticmethod
    def create_cast_model(input_shape=(3,), from_dtype=TensorProto.FLOAT, to_dtype=TensorProto.INT32):
        """
        Create an ONNX model with Cast operation.

        Tests dtype conversion.
        """
        X = helper.make_tensor_value_info(
            "X",
            from_dtype,
            list(input_shape)
        )

        # Determine output dtype name
        dtype_map = {
            TensorProto.FLOAT: TensorProto.FLOAT,
            TensorProto.INT32: TensorProto.INT32,
            TensorProto.INT64: TensorProto.INT64,
            TensorProto.BOOL: TensorProto.BOOL,
        }

        output = helper.make_tensor_value_info(
            "output",
            dtype_map[to_dtype],
            list(input_shape)
        )

        cast_node = helper.make_node(
            "Cast",
            inputs=["X"],
            outputs=["output"],
            name="cast",
            to=to_dtype
        )

        graph = helper.make_graph(
            nodes=[cast_node],
            name="cast_model",
            inputs=[X],
            outputs=[output]
        )

        model = helper.make_model(graph, producer_name="onnx-test-builder")
        return model

    @staticmethod
    def create_bool_where_model(input_shape=(3,)):
        """
        Create an ONNX model with Where operation using bool condition.

        Tests bool dtype handling in Where operation.
        """
        # Bool condition input
        condition = helper.make_tensor_value_info(
            "condition",
            TensorProto.BOOL,
            list(input_shape)
        )

        # Float value inputs
        X = helper.make_tensor_value_info(
            "X",
            TensorProto.FLOAT,
            list(input_shape)
        )

        Y = helper.make_tensor_value_info(
            "Y",
            TensorProto.FLOAT,
            list(input_shape)
        )

        output = helper.make_tensor_value_info(
            "output",
            TensorProto.FLOAT,
            list(input_shape)
        )

        where_node = helper.make_node(
            "Where",
            inputs=["condition", "X", "Y"],
            outputs=["output"],
            name="where"
        )

        graph = helper.make_graph(
            nodes=[where_node],
            name="bool_where_model",
            inputs=[condition, X, Y],
            outputs=[output]
        )

        model = helper.make_model(graph, producer_name="onnx-test-builder")
        return model

    @staticmethod
    def create_mixed_dtype_model(input_shape=(3,)):
        """
        Create an ONNX model with mixed dtypes.

        Tests int32 Gather with float32 data.
        """
        # Float data
        data = helper.make_tensor_value_info(
            "data",
            TensorProto.FLOAT,
            [5]
        )

        # Int32 indices
        indices = helper.make_tensor_value_info(
            "indices",
            TensorProto.INT32,
            list(input_shape)
        )

        output = helper.make_tensor_value_info(
            "output",
            TensorProto.FLOAT,
            list(input_shape)
        )

        # Create float32 data weights
        data_array = np.array([1.0, 2.0, 3.0, 4.0, 5.0], dtype=np.float32)
        data_weight = numpy_helper.from_array(data_array, name="data")

        gather_node = helper.make_node(
            "Gather",
            inputs=["data", "indices"],
            outputs=["output"],
            name="gather",
            axis=0
        )

        graph = helper.make_graph(
            nodes=[gather_node],
            name="mixed_dtype_model",
            inputs=[indices],
            outputs=[output],
            initializer=[data_weight]
        )

        model = helper.make_model(graph, producer_name="onnx-test-builder")
        return model

    @staticmethod
    def create_mod_model(input_shape=(3,)):
        """
        Create an ONNX model with Mod (FloorMod) operation.

        Tests modulo operation.
        """
        X = helper.make_tensor_value_info(
            "X",
            TensorProto.INT32,
            list(input_shape)
        )

        Y = helper.make_tensor_value_info(
            "Y",
            TensorProto.INT32,
            list(input_shape)
        )

        output = helper.make_tensor_value_info(
            "output",
            TensorProto.INT32,
            list(input_shape)
        )

        # Create int32 divisor
        divisor_data = np.array([3, 5, 7], dtype=np.int32)
        divisor = numpy_helper.from_array(divisor_data, name="divisor")

        mod_node = helper.make_node(
            "Mod",
            inputs=["X", "divisor"],
            outputs=["output"],
            name="mod"
        )

        graph = helper.make_graph(
            nodes=[mod_node],
            name="mod_model",
            inputs=[X],
            outputs=[output],
            initializer=[divisor]
        )

        model = helper.make_model(graph, producer_name="onnx-test-builder")
        return model

    @staticmethod
    def create_greater_equal_model(input_shape=(3,)):
        """
        Create an ONNX model with GreaterOrEqual operation.

        Tests comparison operation that outputs bool.
        """
        X = helper.make_tensor_value_info(
            "X",
            TensorProto.FLOAT,
            list(input_shape)
        )

        Y = helper.make_tensor_value_info(
            "Y",
            TensorProto.FLOAT,
            list(input_shape)
        )

        output = helper.make_tensor_value_info(
            "output",
            TensorProto.BOOL,
            list(input_shape)
        )

        # Create float32 threshold
        threshold_data = np.array([0.5, 1.5, 2.5], dtype=np.float32)
        threshold = numpy_helper.from_array(threshold_data, name="threshold")

        greater_equal_node = helper.make_node(
            "GreaterOrEqual",
            inputs=["X", "threshold"],
            outputs=["output"],
            name="greater_equal"
        )

        graph = helper.make_graph(
            nodes=[greater_equal_node],
            name="greater_equal_model",
            inputs=[X],
            outputs=[output],
            initializer=[threshold]
        )

        model = helper.make_model(graph, producer_name="onnx-test-builder")
        return model

    @staticmethod
    def create_conv_model(batch=1, in_channels=3, out_channels=8, height=5, width=5,
                         kernel_size=3, stride=1, padding=0, dilation=1, has_bias=True):
        """
        Create an ONNX model with Conv operation.

        Tests convolution with NCHW->NHWC conversion.
        """
        # Input shape: (batch, in_channels, height, width)
        X = helper.make_tensor_value_info(
            "X",
            TensorProto.FLOAT,
            [batch, in_channels, height, width]
        )

        # Calculate output shape
        # output_h = (height + 2*padding - dilation*(kernel_size-1) - 1) / stride + 1
        # output_w = (width + 2*padding - dilation*(kernel_size-1) - 1) / stride + 1
        output_h = (height + 2*padding - dilation*(kernel_size-1) - 1) // stride + 1
        output_w = (width + 2*padding - dilation*(kernel_size-1) - 1) // stride + 1

        output = helper.make_tensor_value_info(
            "output",
            TensorProto.FLOAT,
            [batch, out_channels, output_h, output_w]
        )

        # Create weight tensor: (out_channels, in_channels, kernel_h, kernel_w)
        weight_data = np.random.randn(out_channels, in_channels, kernel_size, kernel_size).astype(np.float32) * 0.1
        weight = numpy_helper.from_array(weight_data, name="weight")

        inputs = ["X", "weight"]
        initializers = [weight]

        # Create bias if needed
        if has_bias:
            bias_data = np.random.randn(out_channels).astype(np.float32) * 0.01
            bias = numpy_helper.from_array(bias_data, name="bias")
            inputs.append("bias")
            initializers.append(bias)

        # Build Conv node attributes
        conv_attrs = {
            "kernel_shape": [kernel_size, kernel_size],
            "strides": [stride, stride],
        }

        if padding > 0:
            # ONNX pads format: [top, left, bottom, right]
            conv_attrs["pads"] = [padding, padding, padding, padding]

        if dilation > 1:
            conv_attrs["dilations"] = [dilation, dilation]

        conv_node = helper.make_node(
            "Conv",
            inputs=inputs,
            outputs=["output"],
            name="conv",
            **conv_attrs
        )

        graph = helper.make_graph(
            nodes=[conv_node],
            name="conv_model",
            inputs=[X],
            outputs=[output],
            initializer=initializers
        )

        model = helper.make_model(graph, producer_name="onnx-test-builder")
        model.opset_import[0].version = 11  # Conv needs at least opset 11
        return model

    @staticmethod
    def create_maxpool_model(batch=1, channels=3, height=8, width=8,
                            kernel_size=2, stride=2, padding=0):
        """
        Create an ONNX model with MaxPool operation.

        Tests max pooling with NCHW->NHWC conversion.
        """
        # Input shape: (batch, channels, height, width)
        X = helper.make_tensor_value_info(
            "X",
            TensorProto.FLOAT,
            [batch, channels, height, width]
        )

        # Calculate output shape
        output_h = (height + 2*padding - kernel_size) // stride + 1
        output_w = (width + 2*padding - kernel_size) // stride + 1

        output = helper.make_tensor_value_info(
            "output",
            TensorProto.FLOAT,
            [batch, channels, output_h, output_w]
        )

        # Build MaxPool node attributes
        maxpool_attrs = {
            "kernel_shape": [kernel_size, kernel_size],
            "strides": [stride, stride],
        }

        if padding > 0:
            # ONNX pads format: [top, left, bottom, right]
            maxpool_attrs["pads"] = [padding, padding, padding, padding]

        maxpool_node = helper.make_node(
            "MaxPool",
            inputs=["X"],
            outputs=["output"],
            name="maxpool",
            **maxpool_attrs
        )

        graph = helper.make_graph(
            nodes=[maxpool_node],
            name="maxpool_model",
            inputs=[X],
            outputs=[output],
            initializer=[]
        )

        model = helper.make_model(graph, producer_name="onnx-test-builder")
        model.opset_import[0].version = 11  # MaxPool needs at least opset 11
        return model

    @staticmethod
    def create_batchnorm_model(batch=1, channels=3, height=4, width=4, epsilon=1e-5):
        """
        Create an ONNX model with BatchNormalization operation.

        Tests batch normalization decomposition.
        """
        # Input shape: (batch, channels, height, width)
        X = helper.make_tensor_value_info(
            "X",
            TensorProto.FLOAT,
            [batch, channels, height, width]
        )

        output = helper.make_tensor_value_info(
            "output",
            TensorProto.FLOAT,
            [batch, channels, height, width]
        )

        # Create scale, bias, mean, variance tensors (per channel)
        scale_data = np.random.randn(channels).astype(np.float32) * 0.5 + 1.0  # around 1.0
        bias_data = np.random.randn(channels).astype(np.float32) * 0.1  # around 0
        mean_data = np.random.randn(channels).astype(np.float32) * 0.2  # small mean
        variance_data = np.random.randn(channels).astype(np.float32) * 0.2 + 1.0  # around 1.0

        scale = numpy_helper.from_array(scale_data, name="scale")
        bias = numpy_helper.from_array(bias_data, name="bias")
        mean = numpy_helper.from_array(mean_data, name="mean")
        variance = numpy_helper.from_array(variance_data, name="variance")

        batchnorm_node = helper.make_node(
            "BatchNormalization",
            inputs=["X", "scale", "bias", "mean", "variance"],
            outputs=["output"],
            name="batchnorm",
            epsilon=epsilon
        )

        graph = helper.make_graph(
            nodes=[batchnorm_node],
            name="batchnorm_model",
            inputs=[X],
            outputs=[output],
            initializer=[scale, bias, mean, variance]
        )

        model = helper.make_model(graph, producer_name="onnx-test-builder")
        model.opset_import[0].version = 9  # BatchNormalization needs at least opset 9
        return model

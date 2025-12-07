"""Constants for ONNX to TFJS conversion."""

from onnx import TensorProto

# ONNX to TFJS dtype mapping
ONNX_TO_TFJS_DTYPE = {
    TensorProto.FLOAT: "float32",
    TensorProto.FLOAT16: "float32",  # Convert to float32
    TensorProto.DOUBLE: "float32",   # Convert to float32
    TensorProto.INT32: "int32",
    TensorProto.INT64: "int32",      # Downcast to int32
    TensorProto.UINT8: "uint8",
    TensorProto.INT8: "int32",       # Upcast to int32
    TensorProto.UINT16: "int32",     # Upcast to int32
    TensorProto.INT16: "int32",      # Upcast to int32
    TensorProto.BOOL: "bool",
}

# ONNX to TensorFlow dtype strings
ONNX_TO_TF_DTYPE = {
    TensorProto.FLOAT: "DT_FLOAT",
    TensorProto.FLOAT16: "DT_FLOAT",
    TensorProto.DOUBLE: "DT_FLOAT",
    TensorProto.INT32: "DT_INT32",
    # TFJS integer tensors are limited to int32; downcast int64.
    TensorProto.INT64: "DT_INT32",
    TensorProto.UINT8: "DT_UINT8",
    TensorProto.INT8: "DT_INT8",
    TensorProto.UINT16: "DT_UINT16",
    TensorProto.INT16: "DT_INT16",
    TensorProto.BOOL: "DT_BOOL",
}

# Simple ONNX to TensorFlow operator mapping (1:1)
SIMPLE_OP_MAP = {
    "MatMul": "MatMul",
    "Add": "Add",
    "AddV2": "AddV2",
    "Sub": "Sub",
    "Mul": "Mul",
    "Div": "RealDiv",
    "Relu": "Relu",
    "Sigmoid": "Sigmoid",
    "Tanh": "Tanh",
    "Softmax": "Softmax",
    "Reshape": "Reshape",
    "ReduceMean": "Mean",
    "ReduceSum": "Sum",
    "Gather": "GatherV2",
    "Cast": "Cast",
    "Where": "SelectV2",
    "Mod": "FloorMod",
    "GreaterOrEqual": "GreaterEqual",
    "Rsqrt": "Rsqrt",
    "Shape": "Shape",
    "ConstantOfShape": "Fill",
    "Transpose": "Transpose",
    "SquaredDifference": "SquaredDifference",
    "Identity": "Identity",  # Pass-through operator
    # Note: Conv requires special handling for weight format and padding
    "Conv": "Conv2D",
    # Note: MaxPool requires NCHW->NHWC conversion
    "MaxPool": "MaxPool",
    # Note: BatchNormalization is decomposed into Sub, Rsqrt, Mul, Add
    "BatchNormalization": "BatchNormalization",
}

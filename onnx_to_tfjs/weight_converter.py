"""Weight extraction and conversion."""

import numpy as np
from onnx import TensorProto
from .constants import ONNX_TO_TFJS_DTYPE


class WeightConverter:
    """Extracts and converts ONNX weights to TFJS format."""

    DTYPE_MAP = {
        TensorProto.FLOAT: np.float32,
        TensorProto.FLOAT16: np.float16,
        TensorProto.DOUBLE: np.float64,
        TensorProto.INT32: np.int32,
        TensorProto.INT64: np.int64,
        TensorProto.UINT8: np.uint8,
        TensorProto.INT8: np.int8,
        TensorProto.UINT16: np.uint16,
        TensorProto.INT16: np.int16,
        TensorProto.BOOL: np.bool_,
    }

    def extract_weights(self, onnx_graph):
        """
        Extract all initializers as weight tensors.

        Args:
            onnx_graph: ONNX GraphProto

        Returns:
            List of weight dictionaries
        """
        weights = []

        for initializer in onnx_graph.initializer:
            weight = self._extract_weight(initializer)
            weights.append(weight)

        return weights

    def _extract_weight(self, initializer):
        """
        Extract a single weight tensor.

        Args:
            initializer: ONNX TensorProto

        Returns:
            Dictionary with weight data and metadata
        """
        # Get numpy dtype and tfjs dtype string
        np_dtype = self.DTYPE_MAP.get(initializer.data_type)
        if np_dtype is None:
            raise ValueError(
                f"Unsupported data type: {initializer.data_type}"
            )

        tfjs_dtype = ONNX_TO_TFJS_DTYPE[initializer.data_type]

        # Parse tensor data
        if initializer.raw_data:
            # Most common case - raw binary data
            array = np.frombuffer(initializer.raw_data, dtype=np_dtype)
        elif initializer.float_data:
            array = np.array(initializer.float_data, dtype=np_dtype)
        elif initializer.int32_data:
            array = np.array(initializer.int32_data, dtype=np_dtype)
        elif initializer.int64_data:
            array = np.array(initializer.int64_data, dtype=np_dtype)
        else:
            raise ValueError(
                f"Unknown data format for tensor: {initializer.name}"
            )

        # Reshape to correct dimensions
        shape = list(initializer.dims)
        if shape:  # Non-scalar
            array = array.reshape(shape)

        # Convert to float32 if needed
        target_dtype = {
            "float32": np.float32,
            "int32": np.int32,
            "uint8": np.uint8,
            "bool": np.bool_,
        }.get(tfjs_dtype, array.dtype)

        if array.dtype != target_dtype:
            array = array.astype(target_dtype)

        return {
            "name": initializer.name,
            "data": array,
            "shape": shape if shape else [],
            "dtype": tfjs_dtype,
        }

    def create_weights_manifest(self, weights, num_shards):
        """
        Create the weightsManifest section for model.json.

        Args:
            weights: List of weight dictionaries
            num_shards: Number of weight shard files

        Returns:
            Weights manifest list
        """
        shard_paths = [
            f"group1-shard{i+1}of{num_shards}.bin" for i in range(num_shards)
        ]

        manifest = [
            {
                "paths": shard_paths,
                "weights": [
                    {
                        "name": w["name"],
                        "shape": w["shape"],
                        "dtype": w["dtype"],
                    }
                    for w in weights
                ],
            }
        ]

        return manifest

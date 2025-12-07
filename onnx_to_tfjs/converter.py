"""Main ONNX to TensorFlow.js converter."""

import os
import json
import onnx
from pathlib import Path

from .graph_converter import GraphConverter
from .weight_converter import WeightConverter
from .shard_writer import WeightShardWriter
from .constants import ONNX_TO_TF_DTYPE


class ONNXToTFJSConverter:
    """Converts ONNX models to TensorFlow.js format."""

    def __init__(self):
        self.graph_converter = GraphConverter()
        self.weight_converter = WeightConverter()
        self.shard_writer = WeightShardWriter()

    def convert(self, onnx_path: str, output_dir: str) -> None:
        """
        Convert ONNX model to TFJS format.

        Args:
            onnx_path: Path to ONNX model file
            output_dir: Directory to write TFJS model files
        """
        print(f"Loading ONNX model from {onnx_path}")

        # Load ONNX model
        model = onnx.load(onnx_path)
        graph = model.graph

        print(f"Converting graph with {len(graph.node)} nodes")

        # Convert graph topology
        topology, tensor_map, generated_weights = self.graph_converter.convert_graph(
            graph
        )

        print(f"Extracting {len(graph.initializer)} weight tensors")

        # Extract weights
        weights = self.weight_converter.extract_weights(graph)

        # Convert generated weights (from Constant nodes) to the same format
        for gen_weight in generated_weights:
            if "tensor" in gen_weight:
                # This is from a Constant node - convert the tensor to proper format
                converted = self.weight_converter._extract_weight(gen_weight["tensor"])
                converted["name"] = gen_weight["name"]
                weights.append(converted)
            else:
                # Already in the right format
                weights.append(gen_weight)

        # Align weight names with sanitized node names so TFJS loader can match
        # Const nodes to manifest entries.
        sanitized_weights = []
        for weight in weights:
            w = dict(weight)
            if weight["name"] in self.graph_converter.name_map:
                w["name"] = self.graph_converter.name_map[weight["name"]]
            elif weight["name"] in self.graph_converter.used_names:
                # Already sanitized node name
                w["name"] = weight["name"]
            else:
                w["name"] = self.graph_converter.get_sanitized_name(weight["name"])
            sanitized_weights.append(w)
        weights = sanitized_weights

        # Write weight shards
        print(f"Writing weight shards to {output_dir}")
        num_shards = self.shard_writer.write_shards(weights, output_dir)

        # Create weights manifest
        weights_manifest = self.weight_converter.create_weights_manifest(
            weights, num_shards
        )

        # Create signature
        signature = self._create_signature(model, tensor_map)

        # Write model.json
        print("Writing model.json")
        model_json = {
            "format": "graph-model",
            "generatedBy": f"ONNX {model.opset_import[0].version if model.opset_import else 'unknown'}",
            "convertedBy": "ONNX to TFJS Direct Converter v0.1.0",
            "modelTopology": topology,
            "weightsManifest": weights_manifest,
            "signature": signature,
        }

        model_json_path = os.path.join(output_dir, "model.json")
        with open(model_json_path, "w") as f:
            json.dump(model_json, f, indent=2)

        print(f"✓ Conversion complete!")
        print(f"  - model.json ({os.path.getsize(model_json_path) / 1024:.1f} KB)")
        print(f"  - {num_shards} weight shard(s)")

    def _create_signature(self, model, tensor_map):
        """Create the signature section of model.json."""
        graph = model.graph

        signature = {"inputs": {}, "outputs": {}}

        # Get set of initializer names (these are weights, not inputs)
        initializer_names = {init.name for init in graph.initializer}

        # Create inputs section (excluding initializers)
        for input_tensor in graph.input:
            if input_tensor.name in initializer_names:
                continue

            signature["inputs"][input_tensor.name] = {
                "name": self._resolve_tensor_name(input_tensor.name, tensor_map),
                "dtype": self._get_tensor_dtype(input_tensor),
                "tensorShape": self._get_tensor_shape(input_tensor),
            }

        # Create outputs section
        for output_tensor in graph.output:
            signature["outputs"][output_tensor.name] = {
                "name": self._resolve_tensor_name(output_tensor.name, tensor_map),
                "dtype": self._get_tensor_dtype(output_tensor),
                "tensorShape": self._get_tensor_shape(output_tensor),
            }

        return signature

    def _get_tensor_dtype(self, tensor):
        """Extract dtype from ONNX tensor."""
        elem_type = tensor.type.tensor_type.elem_type
        return ONNX_TO_TF_DTYPE.get(elem_type, "DT_FLOAT")

    def _get_tensor_shape(self, tensor):
        """Extract shape from ONNX tensor."""
        dims = tensor.type.tensor_type.shape.dim
        return {
            "dim": [
                {"size": str(d.dim_value) if d.dim_value > 0 else "-1"}
                for d in dims
            ]
        }

    def _resolve_tensor_name(self, tensor_name, tensor_map):
        """Map an ONNX tensor name to the actual TFJS tensor identifier."""
        mapping = tensor_map.get(tensor_name)
        if not mapping:
            return f"{tensor_name}:0"

        suffix = f":{mapping['index']}" if mapping["index"] else ":0"
        return f"{mapping['node']}{suffix}"

"""Graph conversion from ONNX to TFJS."""

import base64
import struct


from .constants import ONNX_TO_TF_DTYPE, SIMPLE_OP_MAP


class GraphConverter:
    """Converts ONNX graph to TFJS modelTopology."""

    def __init__(self):
        self.op_map = SIMPLE_OP_MAP
        self.dtype_registry = {}  # Maps tensor names to TF dtype strings
        self.name_map = {}  # Original -> sanitized node names
        self.used_names = set()

    def convert_graph(self, onnx_graph):
        """
        Convert ONNX graph to TFJS modelTopology.

        Args:
            onnx_graph: ONNX GraphProto

        Returns:
            Tuple of:
            - Dictionary representing TFJS modelTopology
            - Mapping of ONNX tensor name -> {"node": node_name, "index": output_index}
        """
        tfjs_nodes = []
        tensor_map = {}
        generated_weights = []

        # Initialize dtype registry
        self.dtype_registry = {}
        self.name_map = {}
        self.used_names = set()

        # Store initializers for access in node conversion methods
        self.initializers = {init.name: init for init in onnx_graph.initializer}

        # Get set of initializer names (these are weights, not inputs)
        initializer_names = set(self.initializers.keys())

        # Register input dtypes
        for input_tensor in onnx_graph.input:
            if input_tensor.name not in initializer_names:
                elem_type = input_tensor.type.tensor_type.elem_type
                tf_dtype = ONNX_TO_TF_DTYPE.get(elem_type, "DT_FLOAT")
                self.dtype_registry[input_tensor.name] = tf_dtype

        # Register initializer (weight) dtypes
        for initializer in onnx_graph.initializer:
            tf_dtype = ONNX_TO_TF_DTYPE.get(initializer.data_type, "DT_FLOAT")
            self.dtype_registry[initializer.name] = tf_dtype

        # Create Placeholder nodes for inputs
        for input_tensor in onnx_graph.input:
            if input_tensor.name not in initializer_names:
                placeholder_name = self._sanitize_name(input_tensor.name)
                placeholder_node = self._create_placeholder_node(
                    input_tensor, placeholder_name
                )
                tfjs_nodes.append(placeholder_node)
                tensor_map[input_tensor.name] = {
                    "node": placeholder_name,
                    "index": 0,
                }

        # Convert initializers (weights) to Const nodes
        for initializer in onnx_graph.initializer:
            const_name = self._sanitize_name(initializer.name)
            const_node = self._create_const_node(initializer, const_name)
            tfjs_nodes.append(const_node)
            tensor_map[initializer.name] = {
                "node": const_name,
                "index": 0,
            }

        # Convert operation nodes
        for idx, onnx_node in enumerate(onnx_graph.node):
            tfjs_node, output_aliases, pre_nodes, extra_weights = self._convert_node(
                onnx_node, idx
            )
            if pre_nodes:
                tfjs_nodes.extend(pre_nodes)
                for pre in pre_nodes:
                    tensor_map[pre["name"]] = {"node": pre["name"], "index": 0}
            if extra_weights:
                generated_weights.extend(extra_weights)
            if tfjs_node:
                tfjs_nodes.append(tfjs_node)
            for alias in output_aliases:
                target_node = alias["node_name"]
                if target_node in tensor_map:
                    target_node = tensor_map[target_node]["node"]
                tensor_map[alias["tensor_name"]] = {
                    "node": target_node,
                    "index": alias["output_index"],
                }

        # Add Identity nodes to ensure outputs have stable, named tensors
        tfjs_nodes, tensor_map = self._add_output_identity_nodes(
            onnx_graph, tfjs_nodes, tensor_map
        )

        # Rewrite inputs to point at concrete tensor names (node:index)
        for node in tfjs_nodes:
            if "input" not in node:
                continue
            node["input"] = [
                self._resolve_input_name(inp, tensor_map) for inp in node["input"]
            ]

        return (
            {
                "node": tfjs_nodes,
                "library": {},
                "versions": {"producer": 898},
            },
            tensor_map,
            generated_weights,
        )

    def _sanitize_name(self, name):
        """
        Make a TensorFlow-friendly node name (colons are interpreted as output
        ports by TFJS loader).
        """
        if name is None:
            return None
        sanitized = name.replace(":", "_")
        sanitized = sanitized.replace(" ", "_")

        # Deduplicate if needed
        base = sanitized
        counter = 1
        while sanitized in self.used_names and self.name_map.get(name) != sanitized:
            sanitized = f"{base}_{counter}"
            counter += 1

        self.used_names.add(sanitized)
        self.name_map[name] = sanitized
        return sanitized

    def get_sanitized_name(self, name):
        """Return the sanitized node name for a tensor/weight."""
        if name in self.name_map:
            return self.name_map[name]
        return self._sanitize_name(name)

    def _create_placeholder_node(self, input_tensor, name=None):
        """
        Create a Placeholder node for a model input.

        Args:
            input_tensor: ONNX ValueInfoProto

        Returns:
            TFJS node dictionary
        """
        # Get TensorFlow dtype
        elem_type = input_tensor.type.tensor_type.elem_type
        tf_dtype = ONNX_TO_TF_DTYPE.get(elem_type, "DT_FLOAT")

        # Get shape
        dims = input_tensor.type.tensor_type.shape.dim
        shape = [d.dim_value if d.dim_value > 0 else -1 for d in dims]

        return {
            "name": name or input_tensor.name,
            "op": "Placeholder",
            "input": [],  # Placeholder nodes have no inputs
            "attr": {
                "dtype": {"type": tf_dtype},
                "shape": {"shape": {"dim": [{"size": str(d)} for d in shape]}},
            },
        }

    def _create_const_node(self, initializer, name=None):
        """
        Create a Const node for a weight tensor.

        Args:
            initializer: ONNX TensorProto

        Returns:
            TFJS node dictionary
        """
        # Get TensorFlow dtype
        tf_dtype = ONNX_TO_TF_DTYPE.get(initializer.data_type, "DT_FLOAT")

        return {
            "name": name or initializer.name,
            "op": "Const",
            "input": [],  # Const nodes have no inputs
            "attr": {
                "dtype": {"type": tf_dtype},
                "value": {
                    "tensor": {
                        "dtype": tf_dtype,
                        "tensorShape": {
                            "dim": [{"size": str(d)} for d in initializer.dims]
                        },
                    }
                },
            },
        }

    def _convert_constant_node(self, onnx_node, index):
        """
        Convert ONNX Constant node to TensorFlow Const node.

        Constant nodes contain inline tensor data in their "value" attribute.
        """

        # Get the tensor from the "value" attribute
        value_attr = None
        for attr in onnx_node.attribute:
            if attr.name == "value":
                value_attr = attr
                break

        if value_attr is None or not value_attr.HasField("t"):
            raise ValueError(f"Constant node {onnx_node.name} has no tensor value")

        # Extract the tensor
        tensor = value_attr.t

        # Use the output name as the node name
        node_name = onnx_node.output[0] if onnx_node.output else f"const_{index}"
        sanitized_name = self._sanitize_name(node_name)

        # Create a Const node similar to _create_const_node
        tf_dtype = ONNX_TO_TF_DTYPE.get(tensor.data_type, "DT_FLOAT")

        tfjs_node = {
            "name": sanitized_name,
            "op": "Const",
            "input": [],  # Const nodes have no inputs
            "attr": {
                "dtype": {"type": tf_dtype},
                "value": {
                    "tensor": {
                        "dtype": tf_dtype,
                        "tensorShape": {"dim": [{"size": str(d)} for d in tensor.dims]},
                    }
                },
            },
        }

        # Register output dtype
        self._register_tensor_dtype(onnx_node.output[0], tf_dtype)

        # Create output aliases
        output_aliases = [
            {
                "tensor_name": output_name,
                "node_name": sanitized_name,
                "output_index": i,
            }
            for i, output_name in enumerate(onnx_node.output)
        ]

        # Return the node, aliases, no pre-nodes, and the weight data
        # We need to extract the weight data for persistence
        weight = {
            "name": sanitized_name,
            "tensor": tensor,
        }

        return tfjs_node, output_aliases, [], [weight]

    def _convert_node(self, onnx_node, index):
        """
        Convert a single ONNX node to TFJS node.

        Args:
            onnx_node: ONNX NodeProto
            index: Position of the node in the graph (for generating names)

        Returns:
            Tuple of:
            - TFJS node dictionary
            - List of output alias dictionaries for tensor mapping
            - List of additional nodes to insert before this node
            - List of generated const weights to be persisted
        """
        # Handle Constant nodes (inline constant tensors)
        if onnx_node.op_type == "Constant":
            return self._convert_constant_node(onnx_node, index)

        # Skip Identity nodes - they're pass-through operations
        # We handle tensor aliasing through the tensor_map
        if onnx_node.op_type == "Identity":
            # Create alias mappings without creating a node
            output_aliases = [
                {
                    "tensor_name": output_name,
                    "node_name": onnx_node.input[0],  # Point to the input directly
                    "output_index": 0,
                }
                for output_name in onnx_node.output
            ]
            return None, output_aliases, [], []

        # Handle complex operators that need decomposition
        if onnx_node.op_type == "Gemm":
            return self._convert_gemm_node(onnx_node, index)
        if onnx_node.op_type == "LayerNormalization":
            return self._convert_layer_norm_node(onnx_node, index)
        if onnx_node.op_type == "Conv":
            return self._convert_conv_node(onnx_node, index)
        if onnx_node.op_type == "MaxPool":
            return self._convert_maxpool_node(onnx_node, index)
        if onnx_node.op_type == "BatchNormalization":
            return self._convert_batchnorm_node(onnx_node, index)

        # Map operator name
        tfjs_op = self.op_map.get(onnx_node.op_type)
        if tfjs_op is None:
            raise ValueError(
                f"Unsupported operator: {onnx_node.op_type}\n"
                f"Supported operators: {list(self.op_map.keys())}"
            )

        # Use ONNX node name if present, otherwise fall back to first output
        # name or a generated unique name. We still create aliases for each
        # ONNX output tensor so downstream inputs resolve correctly.
        base_name = (
            onnx_node.name
            or (onnx_node.output[0] if onnx_node.output else None)
            or f"{onnx_node.op_type}_{index}"
        )
        base_name = self._sanitize_name(base_name)

        # Create base node
        tfjs_node = {
            "name": base_name,
            "op": tfjs_op,
            "input": list(onnx_node.input),
            "attr": self._convert_attributes(onnx_node),
        }
        pre_nodes = []
        extra_weights = []

        if onnx_node.op_type in ["ReduceMean", "ReduceSum"]:
            axes = self._get_attr_list_int(onnx_node, "axes")
            keepdims = self._get_attr_int(onnx_node, "keepdims", default=1)
            tfjs_node["attr"]["keep_dims"] = {"b": bool(keepdims)}
            tfjs_node["attr"]["T"] = {"type": "DT_FLOAT"}
            if axes is not None:
                const_name = self._sanitize_name(f"{base_name}_axes")
                axis_const, axis_weight = self._create_const_value_node(
                    const_name, "DT_INT32", axes, [len(axes)]
                )
                pre_nodes.append(axis_const)
                extra_weights.append(axis_weight)
                tfjs_node["input"] = list(onnx_node.input) + [const_name]

        if onnx_node.op_type == "Gather":
            axis = self._get_attr_int(onnx_node, "axis", default=0)
            const_name = self._sanitize_name(f"{base_name}_axis")
            axis_const, axis_weight = self._create_const_value_node(
                const_name, "DT_INT32", [axis], []
            )
            pre_nodes.append(axis_const)
            extra_weights.append(axis_weight)
            tfjs_node["input"] = list(onnx_node.input) + [const_name]

        if onnx_node.op_type == "ConstantOfShape":
            # Extract the fill value from the 'value' attribute
            value_tensor = self._get_attr_tensor(onnx_node, "value")
            if value_tensor is None:
                # Default is 0.0 for float
                fill_value = [0]
                tf_dtype = "DT_FLOAT"
            else:
                # Extract scalar value from tensor
                from onnx import numpy_helper

                value_array = numpy_helper.to_array(value_tensor)
                tf_dtype = ONNX_TO_TF_DTYPE.get(value_tensor.data_type, "DT_FLOAT")
                if tf_dtype == "DT_INT64":
                    # TFJS uses int32 for integer tensors
                    tf_dtype = "DT_INT32"
                    fill_value = [int(value_array.flat[0])]
                elif tf_dtype.startswith("DT_INT"):
                    fill_value = [int(value_array.flat[0])]
                else:
                    fill_value = [float(value_array.flat[0])]

            # Create const node for the fill value
            const_name = self._sanitize_name(f"{base_name}_value")
            value_const, value_weight = self._create_const_value_node(
                const_name, tf_dtype, fill_value, []
            )
            pre_nodes.append(value_const)
            extra_weights.append(value_weight)
            # Fill takes (dims, value) as inputs
            tfjs_node["input"] = list(onnx_node.input) + [const_name]
            tfjs_node["attr"]["T"] = {"type": tf_dtype}

        if onnx_node.op_type == "Cast":
            to_dtype = self._get_attr_int(onnx_node, "to")
            tf_dtype = ONNX_TO_TF_DTYPE.get(to_dtype, "DT_FLOAT")
            tfjs_node["attr"]["DstT"] = {"type": tf_dtype}
            # Also infer SrcT from input
            if onnx_node.input:
                src_dtype = self._get_tensor_dtype(onnx_node.input[0])
                tfjs_node["attr"]["SrcT"] = {"type": src_dtype}

        # Infer and register output dtype
        output_dtype = self._infer_output_dtype(onnx_node)
        for output_name in onnx_node.output:
            self._register_tensor_dtype(output_name, output_dtype)

        output_aliases = [
            {
                "tensor_name": output_name,
                "node_name": base_name,
                "output_index": i,
            }
            for i, output_name in enumerate(onnx_node.output)
        ]

        return tfjs_node, output_aliases, pre_nodes, extra_weights

    def _convert_attributes(self, onnx_node):
        """
        Convert ONNX node attributes to TFJS format.

        Args:
            onnx_node: ONNX NodeProto

        Returns:
            Dictionary of TFJS attributes
        """
        tfjs_attrs = {}

        # Add operator-specific required attributes
        if onnx_node.op_type == "MatMul":
            # MatMul requires transpose and type attributes
            tfjs_attrs["transpose_a"] = {"b": False}
            tfjs_attrs["transpose_b"] = {"b": False}
            # Infer T from first input dtype
            input_dtype = (
                self._get_tensor_dtype(onnx_node.input[0])
                if onnx_node.input
                else "DT_FLOAT"
            )
            tfjs_attrs["T"] = {"type": input_dtype}

        elif onnx_node.op_type in ["Add", "AddV2", "Sub", "Mul", "Div", "Mod"]:
            # Binary ops need type attribute - infer from first input
            input_dtype = (
                self._get_tensor_dtype(onnx_node.input[0])
                if onnx_node.input
                else "DT_FLOAT"
            )
            tfjs_attrs["T"] = {"type": input_dtype}

        elif onnx_node.op_type in ["Relu", "Sigmoid", "Tanh", "Softmax"]:
            # Activation functions need type attribute - infer from input
            input_dtype = (
                self._get_tensor_dtype(onnx_node.input[0])
                if onnx_node.input
                else "DT_FLOAT"
            )
            tfjs_attrs["T"] = {"type": input_dtype}

        if onnx_node.op_type in ["ReduceMean", "ReduceSum"]:
            # Infer T from input dtype
            input_dtype = (
                self._get_tensor_dtype(onnx_node.input[0])
                if onnx_node.input
                else "DT_FLOAT"
            )
            tfjs_attrs["T"] = {"type": input_dtype}

        if onnx_node.op_type == "Gather":
            # Infer Tparams from data input (first input)
            # Infer Tindices from indices input (second input)
            tparams = (
                self._get_tensor_dtype(onnx_node.input[0])
                if len(onnx_node.input) > 0
                else "DT_FLOAT"
            )
            tindices = (
                self._get_tensor_dtype(onnx_node.input[1])
                if len(onnx_node.input) > 1
                else "DT_INT32"
            )
            tfjs_attrs["Tparams"] = {"type": tparams}
            tfjs_attrs["Tindices"] = {"type": tindices}
            tfjs_attrs["Taxis"] = {"type": "DT_INT32"}
            tfjs_attrs["batch_dims"] = {"i": 0}

        if onnx_node.op_type == "Softmax":
            # Softmax axis attribute
            axis = 1  # default ONNX Softmax axis
            for attr in onnx_node.attribute:
                if attr.name == "axis":
                    axis = attr.i
                    break
            tfjs_attrs["axis"] = {"i": axis}

        if onnx_node.op_type == "Cast":
            # SrcT will be set in _convert_node based on input dtype
            # This is just a placeholder that will be overwritten
            tfjs_attrs["SrcT"] = {"type": "DT_FLOAT"}

        if onnx_node.op_type == "Where":
            # T should be inferred from the value inputs (second and third inputs)
            # First input is the boolean condition
            input_dtype = (
                self._get_tensor_dtype(onnx_node.input[1])
                if len(onnx_node.input) > 1
                else "DT_FLOAT"
            )
            tfjs_attrs["T"] = {"type": input_dtype}

        if onnx_node.op_type == "Rsqrt":
            # Infer T from input dtype
            input_dtype = (
                self._get_tensor_dtype(onnx_node.input[0])
                if onnx_node.input
                else "DT_FLOAT"
            )
            tfjs_attrs["T"] = {"type": input_dtype}

        if onnx_node.op_type == "Shape":
            # Infer T from input dtype
            input_dtype = (
                self._get_tensor_dtype(onnx_node.input[0])
                if onnx_node.input
                else "DT_FLOAT"
            )
            tfjs_attrs["T"] = {"type": input_dtype}
            tfjs_attrs["out_type"] = {"type": "DT_INT32"}

        if onnx_node.op_type == "ConstantOfShape":
            # Fill operation needs T and index_type attributes
            # T will be set based on the value attribute in _convert_node
            tfjs_attrs["T"] = {"type": "DT_FLOAT"}
            tfjs_attrs["index_type"] = {"type": "DT_INT32"}

        if onnx_node.op_type in [
            "GreaterOrEqual",
            "Greater",
            "Less",
            "LessOrEqual",
            "Equal",
            "NotEqual",
        ]:
            # Comparison ops need T attribute for input type
            # Output is always bool (handled in _infer_output_dtype)
            input_dtype = (
                self._get_tensor_dtype(onnx_node.input[0])
                if onnx_node.input
                else "DT_FLOAT"
            )
            tfjs_attrs["T"] = {"type": input_dtype}

        if onnx_node.op_type == "SquaredDifference":
            # SquaredDifference needs T attribute
            input_dtype = (
                self._get_tensor_dtype(onnx_node.input[0])
                if onnx_node.input
                else "DT_FLOAT"
            )
            tfjs_attrs["T"] = {"type": input_dtype}

        if onnx_node.op_type == "Transpose":
            # Transpose needs T and Tperm attributes
            input_dtype = (
                self._get_tensor_dtype(onnx_node.input[0])
                if onnx_node.input
                else "DT_FLOAT"
            )
            tfjs_attrs["T"] = {"type": input_dtype}
            tfjs_attrs["Tperm"] = {"type": "DT_INT32"}

        # TODO: Add more operator-specific attribute conversions

        return tfjs_attrs

    def _get_attr_int(self, onnx_node, name, default=None):
        for attr in onnx_node.attribute:
            if attr.name == name:
                return attr.i
        return default

    def _get_attr_float(self, onnx_node, name, default=None):
        for attr in onnx_node.attribute:
            if attr.name == name:
                return attr.f
        return default

    def _get_attr_list_int(self, onnx_node, name):
        for attr in onnx_node.attribute:
            if attr.name == name:
                return list(attr.ints)
        return None

    def _get_attr_tensor(self, onnx_node, name):
        for attr in onnx_node.attribute:
            if attr.name == name:
                return attr.t
        return None

    def _get_attr_str(self, onnx_node, name, default=None):
        for attr in onnx_node.attribute:
            if attr.name == name:
                return attr.s.decode("utf-8") if isinstance(attr.s, bytes) else attr.s
        return default

    def _get_tensor_dtype(self, tensor_name, default="DT_FLOAT"):
        """Get the dtype of a tensor from the registry."""
        return self.dtype_registry.get(tensor_name, default)

    def _register_tensor_dtype(self, tensor_name, tf_dtype):
        """Register a tensor's dtype in the registry."""
        self.dtype_registry[tensor_name] = tf_dtype

    def _infer_output_dtype(self, onnx_node, onnx_graph=None):
        """
        Infer the output dtype for an ONNX node based on its operation and inputs.

        Returns TF dtype string (e.g., "DT_FLOAT", "DT_INT32", "DT_BOOL")
        """
        op_type = onnx_node.op_type

        # Cast: output dtype is the 'to' attribute
        if op_type == "Cast":
            to_dtype = self._get_attr_int(onnx_node, "to")
            return ONNX_TO_TF_DTYPE.get(to_dtype, "DT_FLOAT")

        # Shape: output is always int32 or int64
        if op_type == "Shape":
            return "DT_INT32"

        # Comparison ops: output is always bool
        if op_type in [
            "GreaterOrEqual",
            "Greater",
            "Less",
            "LessOrEqual",
            "Equal",
            "NotEqual",
        ]:
            return "DT_BOOL"

        # Where/SelectV2: output matches the 'then' branch dtype (input 1)
        if op_type == "Where":
            if len(onnx_node.input) > 1:
                return self._get_tensor_dtype(onnx_node.input[1])
            return "DT_FLOAT"

        # Most ops: output dtype matches first input dtype
        if onnx_node.input:
            return self._get_tensor_dtype(onnx_node.input[0])

        # Default: float32
        return "DT_FLOAT"

    def _create_const_value_node(self, name, tf_dtype, values, shape):
        """Create a Const node and its corresponding weight entry."""
        name = self._sanitize_name(name)
        tensor_shape = {"dim": [{"size": str(d)} for d in shape]}
        tensor = {
            "dtype": tf_dtype,
            "tensorShape": tensor_shape,
        }
        import numpy as np

        if tf_dtype == "DT_FLOAT":
            np_dtype = np.float32
        elif tf_dtype == "DT_INT64":
            np_dtype = np.int64
        else:
            np_dtype = np.int32

        array = np.array(values, dtype=np_dtype)
        if shape:
            array = array.reshape(shape)

        if tf_dtype in ["DT_INT32", "DT_INT64"]:
            tensor["intVal"] = [int(v) for v in values]
            fmt = "<" + ("q" if tf_dtype == "DT_INT64" else "i") * len(values)
            tensor_bytes = struct.pack(fmt, *[int(v) for v in values])
        else:
            tensor["floatVal"] = [float(v) for v in values]
            fmt = "<" + "f" * len(values)
            tensor_bytes = struct.pack(fmt, *[float(v) for v in values])
        tensor["tensorContent"] = base64.b64encode(tensor_bytes).decode("ascii")

        node = {
            "name": name,
            "op": "Const",
            "input": [],
            "attr": {
                "dtype": {"type": tf_dtype},
                "value": {"tensor": tensor},
            },
        }
        weight = {
            "name": name,
            "data": array,
            "shape": list(array.shape) if array.shape else [],
            "dtype": "int32" if tf_dtype.startswith("DT_INT") else "float32",
        }
        return node, weight

    def _add_output_identity_nodes(self, onnx_graph, tfjs_nodes, tensor_map):
        """
        Add Identity nodes so that each graph output has a dedicated tensor
        name that matches the ONNX output name. This helps TFJS expose the
        expected output names instead of internal producer node names.
        """
        for output_tensor in onnx_graph.output:
            name = output_tensor.name

            existing = tensor_map.get(name)
            expected_node = self.get_sanitized_name(name)
            if existing and existing["node"] == expected_node:
                # Already produced by a node with the correct name
                continue

            resolved_input = self._resolve_input_name(name, tensor_map)
            tf_dtype = ONNX_TO_TF_DTYPE.get(
                output_tensor.type.tensor_type.elem_type, "DT_FLOAT"
            )

            identity_name = self._sanitize_name(name)
            identity_node = {
                "name": identity_name,
                "op": "Identity",
                "input": [resolved_input],
                "attr": {"T": {"type": tf_dtype}},
            }
            tfjs_nodes.append(identity_node)
            tensor_map[name] = {"node": identity_name, "index": 0}

        return tfjs_nodes, tensor_map

    def _resolve_input_name(self, input_name, tensor_map):
        """
        Convert an ONNX tensor name to the TFJS tensor identifier expected
        by the GraphDef (node_name:output_index).
        """
        mapping = tensor_map.get(input_name)
        if not mapping:
            return input_name

        # TFJS often accepts bare node names for output index 0; avoid adding
        # ":0" unless the input explicitly carried a colon.
        if mapping["index"] == 0 and ":" not in input_name:
            return mapping["node"]
        return f"{mapping['node']}:{mapping['index']}"

    def _convert_gemm_node(self, onnx_node, index):
        """
        Convert ONNX Gemm to TensorFlow ops.

        Gemm: Y = alpha * A' * B' + beta * C
        where A' = Transpose(A) if transA else A
              B' = Transpose(B) if transB else B

        Decomposes into: Transpose (optional), MatMul, Mul (optional), Add (optional)
        """

        # Extract attributes
        alpha = self._get_attr_float(onnx_node, "alpha", default=1.0)
        beta = self._get_attr_float(onnx_node, "beta", default=1.0)
        transA = self._get_attr_int(onnx_node, "transA", default=0)
        transB = self._get_attr_int(onnx_node, "transB", default=0)

        base_name = (
            onnx_node.name
            or (onnx_node.output[0] if onnx_node.output else None)
            or f"Gemm_{index}"
        )
        base_name = self._sanitize_name(base_name)

        pre_nodes = []
        extra_weights = []

        # Get inputs: A, B, and optionally C
        input_A = onnx_node.input[0]
        input_B = onnx_node.input[1]
        input_C = onnx_node.input[2] if len(onnx_node.input) > 2 else None

        # Get the dtype from input A
        input_dtype = self._get_tensor_dtype(input_A)

        # Step 1: Transpose A if needed
        if transA:
            transpose_a_name = self._sanitize_name(f"{base_name}_transpose_a")
            perm_name = self._sanitize_name(f"{transpose_a_name}_perm")
            perm_const, perm_weight = self._create_const_value_node(
                perm_name, "DT_INT32", [1, 0], [2]
            )
            pre_nodes.append(perm_const)
            extra_weights.append(perm_weight)

            transpose_a_node = {
                "name": transpose_a_name,
                "op": "Transpose",
                "input": [input_A, perm_name],
                "attr": {"T": {"type": input_dtype}, "Tperm": {"type": "DT_INT32"}},
            }
            pre_nodes.append(transpose_a_node)
            input_A = transpose_a_name

        # Step 2: Transpose B if needed
        if transB:
            transpose_b_name = self._sanitize_name(f"{base_name}_transpose_b")
            perm_name = self._sanitize_name(f"{transpose_b_name}_perm")
            perm_const, perm_weight = self._create_const_value_node(
                perm_name, "DT_INT32", [1, 0], [2]
            )
            pre_nodes.append(perm_const)
            extra_weights.append(perm_weight)

            transpose_b_node = {
                "name": transpose_b_name,
                "op": "Transpose",
                "input": [input_B, perm_name],
                "attr": {"T": {"type": input_dtype}, "Tperm": {"type": "DT_INT32"}},
            }
            pre_nodes.append(transpose_b_node)
            input_B = transpose_b_name

        # Step 3: MatMul
        matmul_name = self._sanitize_name(f"{base_name}_matmul")
        matmul_node = {
            "name": matmul_name,
            "op": "MatMul",
            "input": [input_A, input_B],
            "attr": {
                "T": {"type": input_dtype},
                "transpose_a": {"b": False},
                "transpose_b": {"b": False},
            },
        }
        pre_nodes.append(matmul_node)
        current_output = matmul_name

        # Step 4: Multiply by alpha if != 1.0
        if abs(alpha - 1.0) > 1e-6:
            alpha_mul_name = self._sanitize_name(f"{base_name}_alpha_mul")
            alpha_const_name = self._sanitize_name(f"{alpha_mul_name}_const")
            alpha_const, alpha_weight = self._create_const_value_node(
                alpha_const_name, input_dtype, [alpha], []
            )
            pre_nodes.append(alpha_const)
            extra_weights.append(alpha_weight)

            mul_node = {
                "name": alpha_mul_name,
                "op": "Mul",
                "input": [current_output, alpha_const_name],
                "attr": {"T": {"type": input_dtype}},
            }
            pre_nodes.append(mul_node)
            current_output = alpha_mul_name

        # Step 5: Add beta * C if C exists
        if input_C:
            if abs(beta - 1.0) > 1e-6:
                # Multiply C by beta first
                beta_mul_name = self._sanitize_name(f"{base_name}_beta_mul")
                beta_const_name = self._sanitize_name(f"{beta_mul_name}_const")
                beta_const, beta_weight = self._create_const_value_node(
                    beta_const_name, input_dtype, [beta], []
                )
                pre_nodes.append(beta_const)
                extra_weights.append(beta_weight)

                mul_c_node = {
                    "name": beta_mul_name,
                    "op": "Mul",
                    "input": [input_C, beta_const_name],
                    "attr": {"T": {"type": input_dtype}},
                }
                pre_nodes.append(mul_c_node)
                c_to_add = beta_mul_name
            else:
                c_to_add = input_C

            # Add the bias
            add_node = {
                "name": base_name,
                "op": "Add",
                "input": [current_output, c_to_add],
                "attr": {"T": {"type": input_dtype}},
            }
            tfjs_node = add_node
        else:
            # No bias, rename last node to base_name
            if pre_nodes:
                pre_nodes[-1]["name"] = base_name
            tfjs_node = pre_nodes.pop()

        # Create output aliases
        output_aliases = [
            {
                "tensor_name": output_name,
                "node_name": base_name,
                "output_index": i,
            }
            for i, output_name in enumerate(onnx_node.output)
        ]

        return tfjs_node, output_aliases, pre_nodes, extra_weights

    def _convert_layer_norm_node(self, onnx_node, index):
        """
        Convert ONNX LayerNormalization to TensorFlow ops.

        LayerNormalization: Y = scale * (X - mean(X)) / sqrt(var(X) + epsilon) + bias
        Decomposes into: ReduceMean, Sub, Mul (squared), ReduceMean (variance),
                        Add (epsilon), Rsqrt, Mul (normalize), Mul (scale), Add (bias)
        """

        # Extract attributes
        epsilon = self._get_attr_float(onnx_node, "epsilon", default=1e-5)
        axis = self._get_attr_int(onnx_node, "axis", default=-1)

        base_name = (
            onnx_node.name
            or (onnx_node.output[0] if onnx_node.output else None)
            or f"LayerNorm_{index}"
        )
        base_name = self._sanitize_name(base_name)

        pre_nodes = []
        extra_weights = []

        # Get inputs: X, scale, bias
        input_X = onnx_node.input[0]
        input_scale = onnx_node.input[1] if len(onnx_node.input) > 1 else None
        input_bias = onnx_node.input[2] if len(onnx_node.input) > 2 else None

        # Get the dtype from input X
        input_dtype = self._get_tensor_dtype(input_X)

        # Step 1: Compute mean(X) along axis
        mean_name = self._sanitize_name(f"{base_name}_mean")
        axes_name = self._sanitize_name(f"{mean_name}_axes")
        axes_const, axes_weight = self._create_const_value_node(
            axes_name, "DT_INT32", [axis], [1]
        )
        pre_nodes.append(axes_const)
        extra_weights.append(axes_weight)

        mean_node = {
            "name": mean_name,
            "op": "Mean",
            "input": [input_X, axes_name],
            "attr": {"T": {"type": input_dtype}, "keep_dims": {"b": True}},
        }
        pre_nodes.append(mean_node)

        # Step 2: Compute (X - mean)
        sub_name = self._sanitize_name(f"{base_name}_sub")
        sub_node = {
            "name": sub_name,
            "op": "Sub",
            "input": [input_X, mean_name],
            "attr": {"T": {"type": input_dtype}},
        }
        pre_nodes.append(sub_node)

        # Step 3: Compute (X - mean)^2 using SquaredDifference
        squared_name = self._sanitize_name(f"{base_name}_squared")
        squared_node = {
            "name": squared_name,
            "op": "SquaredDifference",
            "input": [input_X, mean_name],
            "attr": {"T": {"type": input_dtype}},
        }
        pre_nodes.append(squared_node)

        # Step 4: Compute variance = mean((X - mean)^2)
        var_name = self._sanitize_name(f"{base_name}_variance")
        var_axes_name = self._sanitize_name(f"{var_name}_axes")
        var_axes_const, var_axes_weight = self._create_const_value_node(
            var_axes_name, "DT_INT32", [axis], [1]
        )
        pre_nodes.append(var_axes_const)
        extra_weights.append(var_axes_weight)

        var_node = {
            "name": var_name,
            "op": "Mean",
            "input": [squared_name, var_axes_name],
            "attr": {"T": {"type": input_dtype}, "keep_dims": {"b": True}},
        }
        pre_nodes.append(var_node)

        # Step 5: Add epsilon to variance
        var_eps_name = self._sanitize_name(f"{base_name}_var_eps")
        eps_const_name = self._sanitize_name(f"{var_eps_name}_const")
        eps_const, eps_weight = self._create_const_value_node(
            eps_const_name, input_dtype, [epsilon], []
        )
        pre_nodes.append(eps_const)
        extra_weights.append(eps_weight)

        var_eps_node = {
            "name": var_eps_name,
            "op": "Add",
            "input": [var_name, eps_const_name],
            "attr": {"T": {"type": input_dtype}},
        }
        pre_nodes.append(var_eps_node)

        # Step 6: Compute 1/sqrt(variance + epsilon)
        rsqrt_name = self._sanitize_name(f"{base_name}_rsqrt")
        rsqrt_node = {
            "name": rsqrt_name,
            "op": "Rsqrt",
            "input": [var_eps_name],
            "attr": {"T": {"type": input_dtype}},
        }
        pre_nodes.append(rsqrt_node)

        # Step 7: Normalize: (X - mean) * rsqrt(variance + epsilon)
        norm_name = self._sanitize_name(f"{base_name}_normalized")
        norm_node = {
            "name": norm_name,
            "op": "Mul",
            "input": [sub_name, rsqrt_name],
            "attr": {"T": {"type": input_dtype}},
        }
        pre_nodes.append(norm_node)
        current_output = norm_name

        # Step 8: Scale if scale input exists
        if input_scale:
            scaled_name = self._sanitize_name(f"{base_name}_scaled")
            scaled_node = {
                "name": scaled_name,
                "op": "Mul",
                "input": [current_output, input_scale],
                "attr": {"T": {"type": input_dtype}},
            }
            pre_nodes.append(scaled_node)
            current_output = scaled_name

        # Step 9: Add bias if bias input exists
        if input_bias:
            biased_node = {
                "name": base_name,
                "op": "Add",
                "input": [current_output, input_bias],
                "attr": {"T": {"type": input_dtype}},
            }
            tfjs_node = biased_node
        else:
            # No bias, rename last node to base_name
            if pre_nodes:
                pre_nodes[-1]["name"] = base_name
            tfjs_node = pre_nodes.pop()

        # Create output aliases
        output_aliases = [
            {
                "tensor_name": output_name,
                "node_name": base_name,
                "output_index": i,
            }
            for i, output_name in enumerate(onnx_node.output)
        ]

        return tfjs_node, output_aliases, pre_nodes, extra_weights

    def _convert_conv_node(self, onnx_node, index):
        """
        Convert ONNX Conv to TensorFlow Conv2D.

        ONNX Conv uses NCHW format (batch, channels, height, width)
        TF Conv2D uses NHWC format (batch, height, width, channels)
        This requires transposing inputs and outputs.
        """

        pre_nodes = []
        extra_weights = []
        base_name = f"onnx_conv_{index}"

        # Extract ONNX Conv attributes
        self._get_attr_list_int(onnx_node, "kernel_shape")
        strides = self._get_attr_list_int(onnx_node, "strides") or [1, 1]
        pads = self._get_attr_list_int(onnx_node, "pads") or [0, 0, 0, 0]
        dilations = self._get_attr_list_int(onnx_node, "dilations") or [1, 1]
        self._get_attr_int(onnx_node, "group", 1)
        auto_pad = self._get_attr_str(onnx_node, "auto_pad", "NOTSET")

        # Get input and weight tensors
        input_tensor = onnx_node.input[0]
        weight_tensor = onnx_node.input[1]
        bias_tensor = onnx_node.input[2] if len(onnx_node.input) > 2 else None
        output_tensor = onnx_node.output[0]

        # Transpose input from NCHW to NHWC
        transpose_in_name = f"{base_name}_transpose_in"
        transpose_in_node = {
            "name": transpose_in_name,
            "op": "Transpose",
            "input": [input_tensor],
            "attr": {
                "T": {"type": self._get_tensor_dtype(input_tensor)},
                "Tperm": {"type": "DT_INT32"},
            },
        }
        transposed_input = f"{transpose_in_name}:0"
        self._register_tensor_dtype(
            transposed_input, self._get_tensor_dtype(input_tensor)
        )
        pre_nodes.append(transpose_in_node)

        # Create const for input transpose permutation [0, 2, 3, 1]
        perm_in_name = f"{base_name}_perm_in"
        perm_in_const, perm_in_weight = self._create_const_value_node(
            perm_in_name, "DT_INT32", [0, 2, 3, 1], [4]
        )
        pre_nodes.append(perm_in_const)
        extra_weights.append(perm_in_weight)
        transpose_in_node["input"].append(perm_in_name)
        self._register_tensor_dtype(perm_in_name, "DT_INT32")

        # Transpose weights from OIHW to HWIO (TensorFlow format)
        # ONNX: [out_channels, in_channels/group, kH, kW]
        # TF: [kH, kW, in_channels/group, out_channels]
        weight_transpose_name = f"{base_name}_weight_transpose"
        weight_transpose_node = {
            "name": weight_transpose_name,
            "op": "Transpose",
            "input": [weight_tensor],
            "attr": {
                "T": {"type": self._get_tensor_dtype(weight_tensor)},
                "Tperm": {"type": "DT_INT32"},
            },
        }
        transposed_weight = f"{weight_transpose_name}:0"
        self._register_tensor_dtype(
            transposed_weight, self._get_tensor_dtype(weight_tensor)
        )
        pre_nodes.append(weight_transpose_node)

        # Create const for weight transpose permutation [2, 3, 1, 0]
        perm_weight_name = f"{base_name}_perm_weight"
        perm_weight_const, perm_weight_weight = self._create_const_value_node(
            perm_weight_name, "DT_INT32", [2, 3, 1, 0], [4]
        )
        pre_nodes.append(perm_weight_const)
        extra_weights.append(perm_weight_weight)
        weight_transpose_node["input"].append(perm_weight_name)
        self._register_tensor_dtype(perm_weight_name, "DT_INT32")

        # Determine padding mode
        if auto_pad == "SAME_UPPER" or auto_pad == "SAME_LOWER":
            padding = "SAME"
        elif auto_pad == "VALID":
            padding = "VALID"
        else:
            # NOTSET or explicit padding
            if all(p == 0 for p in pads):
                padding = "VALID"
            else:
                # TensorFlow Conv2D doesn't support asymmetric padding directly
                # We need to use Pad node before Conv2D
                # ONNX pads: [top, left, bottom, right]
                # TF paddings: [[0, 0], [top, bottom], [left, right], [0, 0]]
                pad_node_name = f"{base_name}_pad"
                pad_values = [0, 0, pads[0], pads[2], pads[1], pads[3], 0, 0]
                pad_const_name = f"{base_name}_pad_const"
                pad_const, pad_weight = self._create_const_value_node(
                    pad_const_name, "DT_INT32", pad_values, [4, 2]
                )
                pre_nodes.append(pad_const)
                extra_weights.append(pad_weight)
                self._register_tensor_dtype(pad_const_name, "DT_INT32")

                pad_node = {
                    "name": pad_node_name,
                    "op": "Pad",
                    "input": [transposed_input, pad_const_name],
                    "attr": {
                        "T": {"type": self._get_tensor_dtype(input_tensor)},
                        "Tpaddings": {"type": "DT_INT32"},
                    },
                }
                padded_input = f"{pad_node_name}:0"
                self._register_tensor_dtype(
                    padded_input, self._get_tensor_dtype(input_tensor)
                )
                pre_nodes.append(pad_node)
                transposed_input = padded_input
                padding = "VALID"

        # Create Conv2D node
        conv_name = f"{base_name}_conv"
        # Strides in NHWC format: [1, stride_h, stride_w, 1]
        tf_strides = [1, strides[0], strides[1], 1]
        # Dilations in NHWC format: [1, dilation_h, dilation_w, 1]
        tf_dilations = [1, dilations[0], dilations[1], 1]

        import base64

        conv_node = {
            "name": conv_name,
            "op": "Conv2D",
            "input": [transposed_input, transposed_weight],
            "attr": {
                "T": {"type": self._get_tensor_dtype(input_tensor)},
                "strides": {"list": {"i": tf_strides}},
                "padding": {
                    "s": base64.b64encode(padding.encode("utf-8")).decode("ascii")
                },
                "data_format": {"s": base64.b64encode(b"NHWC").decode("ascii")},
                "dilations": {"list": {"i": tf_dilations}},
            },
        }
        conv_output = f"{conv_name}:0"
        self._register_tensor_dtype(conv_output, self._get_tensor_dtype(input_tensor))
        pre_nodes.append(conv_node)

        # Add bias if present
        if bias_tensor:
            bias_add_name = f"{base_name}_bias_add"
            bias_node = {
                "name": bias_add_name,
                "op": "BiasAdd",
                "input": [conv_output, bias_tensor],
                "attr": {
                    "T": {"type": self._get_tensor_dtype(input_tensor)},
                    "data_format": {"s": base64.b64encode(b"NHWC").decode("ascii")},
                },
            }
            bias_output = f"{bias_add_name}:0"
            self._register_tensor_dtype(
                bias_output, self._get_tensor_dtype(input_tensor)
            )
            pre_nodes.append(bias_node)
            conv_output = bias_output

        # Transpose output from NHWC back to NCHW
        transpose_out_name = f"{base_name}_transpose_out"
        transpose_out_node = {
            "name": transpose_out_name,
            "op": "Transpose",
            "input": [conv_output],
            "attr": {
                "T": {"type": self._get_tensor_dtype(input_tensor)},
                "Tperm": {"type": "DT_INT32"},
            },
        }

        # Create const for output transpose permutation [0, 3, 1, 2]
        perm_out_name = f"{base_name}_perm_out"
        perm_out_const, perm_out_weight = self._create_const_value_node(
            perm_out_name, "DT_INT32", [0, 3, 1, 2], [4]
        )
        pre_nodes.append(perm_out_const)
        extra_weights.append(perm_out_weight)
        transpose_out_node["input"].append(perm_out_name)
        self._register_tensor_dtype(perm_out_name, "DT_INT32")
        self._register_tensor_dtype(output_tensor, self._get_tensor_dtype(input_tensor))

        tfjs_node = transpose_out_node

        # Create output aliases
        output_aliases = [
            {
                "tensor_name": output_name,
                "node_name": transpose_out_name,
                "output_index": i,
            }
            for i, output_name in enumerate(onnx_node.output)
        ]

        return tfjs_node, output_aliases, pre_nodes, extra_weights

    def _convert_maxpool_node(self, onnx_node, index):
        """
        Convert ONNX MaxPool to TensorFlow MaxPool.

        ONNX MaxPool uses NCHW format (batch, channels, height, width)
        TF MaxPool uses NHWC format (batch, height, width, channels)
        This requires transposing inputs and outputs.
        """
        import base64


        pre_nodes = []
        extra_weights = []
        base_name = f"onnx_maxpool_{index}"

        # Extract ONNX MaxPool attributes
        kernel_shape = self._get_attr_list_int(onnx_node, "kernel_shape")
        strides = self._get_attr_list_int(onnx_node, "strides") or [1, 1]
        pads = self._get_attr_list_int(onnx_node, "pads") or [0, 0, 0, 0]
        auto_pad = self._get_attr_str(onnx_node, "auto_pad", "NOTSET")
        self._get_attr_int(onnx_node, "ceil_mode", 0)

        # Get input and output tensors
        input_tensor = onnx_node.input[0]
        output_tensor = onnx_node.output[0]

        # Transpose input from NCHW to NHWC
        transpose_in_name = f"{base_name}_transpose_in"
        transpose_in_node = {
            "name": transpose_in_name,
            "op": "Transpose",
            "input": [input_tensor],
            "attr": {
                "T": {"type": self._get_tensor_dtype(input_tensor)},
                "Tperm": {"type": "DT_INT32"},
            },
        }
        transposed_input = f"{transpose_in_name}:0"
        self._register_tensor_dtype(
            transposed_input, self._get_tensor_dtype(input_tensor)
        )
        pre_nodes.append(transpose_in_node)

        # Create const for input transpose permutation [0, 2, 3, 1]
        perm_in_name = f"{base_name}_perm_in"
        perm_in_const, perm_in_weight = self._create_const_value_node(
            perm_in_name, "DT_INT32", [0, 2, 3, 1], [4]
        )
        pre_nodes.append(perm_in_const)
        extra_weights.append(perm_in_weight)
        transpose_in_node["input"].append(perm_in_name)
        self._register_tensor_dtype(perm_in_name, "DT_INT32")

        # Determine padding mode
        if auto_pad == "SAME_UPPER" or auto_pad == "SAME_LOWER":
            padding = "SAME"
        elif auto_pad == "VALID":
            padding = "VALID"
        else:
            # NOTSET or explicit padding
            if all(p == 0 for p in pads):
                padding = "VALID"
            else:
                # TensorFlow MaxPool doesn't support asymmetric padding directly
                # We need to use Pad node before MaxPool
                # ONNX pads: [top, left, bottom, right]
                # TF paddings: [[0, 0], [top, bottom], [left, right], [0, 0]]
                pad_node_name = f"{base_name}_pad"
                pad_values = [0, 0, pads[0], pads[2], pads[1], pads[3], 0, 0]
                pad_const_name = f"{base_name}_pad_const"
                pad_const, pad_weight = self._create_const_value_node(
                    pad_const_name, "DT_INT32", pad_values, [4, 2]
                )
                pre_nodes.append(pad_const)
                extra_weights.append(pad_weight)
                self._register_tensor_dtype(pad_const_name, "DT_INT32")

                pad_node = {
                    "name": pad_node_name,
                    "op": "Pad",
                    "input": [transposed_input, pad_const_name],
                    "attr": {
                        "T": {"type": self._get_tensor_dtype(input_tensor)},
                        "Tpaddings": {"type": "DT_INT32"},
                    },
                }
                padded_input = f"{pad_node_name}:0"
                self._register_tensor_dtype(
                    padded_input, self._get_tensor_dtype(input_tensor)
                )
                pre_nodes.append(pad_node)
                transposed_input = padded_input
                padding = "VALID"

        # Create MaxPool node
        maxpool_name = f"{base_name}_maxpool"
        # ksize in NHWC format: [1, kernel_h, kernel_w, 1]
        tf_ksize = [1, kernel_shape[0], kernel_shape[1], 1]
        # Strides in NHWC format: [1, stride_h, stride_w, 1]
        tf_strides = [1, strides[0], strides[1], 1]

        maxpool_node = {
            "name": maxpool_name,
            "op": "MaxPool",
            "input": [transposed_input],
            "attr": {
                "T": {"type": self._get_tensor_dtype(input_tensor)},
                "ksize": {"list": {"i": tf_ksize}},
                "strides": {"list": {"i": tf_strides}},
                "padding": {
                    "s": base64.b64encode(padding.encode("utf-8")).decode("ascii")
                },
                "data_format": {"s": base64.b64encode(b"NHWC").decode("ascii")},
            },
        }
        maxpool_output = f"{maxpool_name}:0"
        self._register_tensor_dtype(
            maxpool_output, self._get_tensor_dtype(input_tensor)
        )
        pre_nodes.append(maxpool_node)

        # Transpose output from NHWC back to NCHW
        transpose_out_name = f"{base_name}_transpose_out"
        transpose_out_node = {
            "name": transpose_out_name,
            "op": "Transpose",
            "input": [maxpool_output],
            "attr": {
                "T": {"type": self._get_tensor_dtype(input_tensor)},
                "Tperm": {"type": "DT_INT32"},
            },
        }

        # Create const for output transpose permutation [0, 3, 1, 2]
        perm_out_name = f"{base_name}_perm_out"
        perm_out_const, perm_out_weight = self._create_const_value_node(
            perm_out_name, "DT_INT32", [0, 3, 1, 2], [4]
        )
        pre_nodes.append(perm_out_const)
        extra_weights.append(perm_out_weight)
        transpose_out_node["input"].append(perm_out_name)
        self._register_tensor_dtype(perm_out_name, "DT_INT32")
        self._register_tensor_dtype(output_tensor, self._get_tensor_dtype(input_tensor))

        tfjs_node = transpose_out_node

        # Create output aliases
        output_aliases = [
            {
                "tensor_name": output_name,
                "node_name": transpose_out_name,
                "output_index": i,
            }
            for i, output_name in enumerate(onnx_node.output)
        ]

        return tfjs_node, output_aliases, pre_nodes, extra_weights

    def _convert_batchnorm_node(self, onnx_node, index):
        """
        Convert ONNX BatchNormalization to TensorFlow ops.

        BatchNormalization: Y = scale * (X - mean) / sqrt(variance + epsilon) + bias
        Decomposes into: Sub, Add (epsilon), Rsqrt, Mul (normalize), Mul (scale), Add (bias)
        """

        # Extract attributes
        epsilon = self._get_attr_float(onnx_node, "epsilon", default=1e-5)

        base_name = (
            onnx_node.name
            or (onnx_node.output[0] if onnx_node.output else None)
            or f"BatchNorm_{index}"
        )

        pre_nodes = []
        extra_weights = []

        # Get inputs: X, scale, bias, mean, variance
        input_X = onnx_node.input[0]
        input_scale = onnx_node.input[1]
        input_bias = onnx_node.input[2]
        input_mean = onnx_node.input[3]
        input_variance = onnx_node.input[4]

        # Get the dtype from input X
        input_dtype = self._get_tensor_dtype(input_X)

        # Transpose X from NCHW to NHWC so [C] parameters can broadcast correctly
        # In NHWC format, [C] broadcasts with the last dimension
        transpose_to_nhwc_name = f"{base_name}_transpose_to_nhwc"
        perm_to_nhwc_name = f"{transpose_to_nhwc_name}_perm"
        perm_to_nhwc_const, perm_to_nhwc_weight = self._create_const_value_node(
            perm_to_nhwc_name, "DT_INT32", [0, 2, 3, 1], [4]
        )
        pre_nodes.append(perm_to_nhwc_const)
        extra_weights.append(perm_to_nhwc_weight)

        transpose_to_nhwc_node = {
            "name": transpose_to_nhwc_name,
            "op": "Transpose",
            "input": [input_X, perm_to_nhwc_name],
            "attr": {"T": {"type": input_dtype}, "Tperm": {"type": "DT_INT32"}},
        }
        pre_nodes.append(transpose_to_nhwc_node)
        self._register_tensor_dtype(f"{transpose_to_nhwc_name}:0", input_dtype)

        # Now X is in NHWC format, and [C] parameters will broadcast correctly
        # Use the parameters as-is (no reshaping needed)
        scale_param = input_scale
        bias_param = input_bias
        mean_param = input_mean
        variance_param = input_variance

        # Update input_X to use the transposed version
        input_X_nhwc = transpose_to_nhwc_name

        # Step 1: Add epsilon to variance
        var_eps_name = f"{base_name}_var_eps"
        eps_const_name = f"{var_eps_name}_const"
        # Create epsilon with shape [1] for broadcasting
        eps_const, eps_weight = self._create_const_value_node(
            eps_const_name, input_dtype, [epsilon], [1]
        )
        pre_nodes.append(eps_const)
        extra_weights.append(eps_weight)

        var_eps_node = {
            "name": var_eps_name,
            "op": "Add",
            "input": [variance_param, eps_const_name],
            "attr": {"T": {"type": input_dtype}},
        }
        pre_nodes.append(var_eps_node)
        self._register_tensor_dtype(f"{var_eps_name}:0", input_dtype)

        # Step 2: Compute 1/sqrt(variance + epsilon)
        rsqrt_name = f"{base_name}_rsqrt"
        rsqrt_node = {
            "name": rsqrt_name,
            "op": "Rsqrt",
            "input": [var_eps_name],
            "attr": {"T": {"type": input_dtype}},
        }
        pre_nodes.append(rsqrt_node)
        self._register_tensor_dtype(f"{rsqrt_name}:0", input_dtype)

        # Step 3: Compute scale / sqrt(variance + epsilon)
        scaled_weight_name = f"{base_name}_scaled_weight"
        scaled_weight_node = {
            "name": scaled_weight_name,
            "op": "Mul",
            "input": [scale_param, rsqrt_name],
            "attr": {"T": {"type": input_dtype}},
        }
        pre_nodes.append(scaled_weight_node)
        self._register_tensor_dtype(f"{scaled_weight_name}:0", input_dtype)

        # Step 4: Compute mean * scaled_weight
        mean_scaled_name = f"{base_name}_mean_scaled"
        mean_scaled_node = {
            "name": mean_scaled_name,
            "op": "Mul",
            "input": [mean_param, scaled_weight_name],
            "attr": {"T": {"type": input_dtype}},
        }
        pre_nodes.append(mean_scaled_node)
        self._register_tensor_dtype(f"{mean_scaled_name}:0", input_dtype)

        # Step 5: Compute bias - mean_scaled
        adjusted_bias_name = f"{base_name}_adjusted_bias"
        adjusted_bias_node = {
            "name": adjusted_bias_name,
            "op": "Sub",
            "input": [bias_param, mean_scaled_name],
            "attr": {"T": {"type": input_dtype}},
        }
        pre_nodes.append(adjusted_bias_node)
        self._register_tensor_dtype(f"{adjusted_bias_name}:0", input_dtype)

        # Step 6: Compute X_nhwc * scaled_weight
        x_scaled_name = f"{base_name}_x_scaled"
        x_scaled_node = {
            "name": x_scaled_name,
            "op": "Mul",
            "input": [input_X_nhwc, scaled_weight_name],
            "attr": {"T": {"type": input_dtype}},
        }
        pre_nodes.append(x_scaled_node)
        self._register_tensor_dtype(f"{x_scaled_name}:0", input_dtype)

        # Step 7: Compute final result in NHWC: X * scaled_weight + adjusted_bias
        result_nhwc_name = f"{base_name}_nhwc"
        result_nhwc_node = {
            "name": result_nhwc_name,
            "op": "Add",
            "input": [x_scaled_name, adjusted_bias_name],
            "attr": {"T": {"type": input_dtype}},
        }
        pre_nodes.append(result_nhwc_node)
        self._register_tensor_dtype(f"{result_nhwc_name}:0", input_dtype)

        # Step 8: Transpose result back from NHWC to NCHW
        perm_to_nchw_name = f"{base_name}_perm_to_nchw"
        perm_to_nchw_const, perm_to_nchw_weight = self._create_const_value_node(
            perm_to_nchw_name, "DT_INT32", [0, 3, 1, 2], [4]
        )
        pre_nodes.append(perm_to_nchw_const)
        extra_weights.append(perm_to_nchw_weight)

        result_node = {
            "name": base_name,
            "op": "Transpose",
            "input": [result_nhwc_name, perm_to_nchw_name],
            "attr": {"T": {"type": input_dtype}, "Tperm": {"type": "DT_INT32"}},
        }
        tfjs_node = result_node

        # Register output dtype
        for output_name in onnx_node.output:
            self._register_tensor_dtype(output_name, input_dtype)

        # Create output aliases
        output_aliases = [
            {
                "tensor_name": output_name,
                "node_name": base_name,
                "output_index": i,
            }
            for i, output_name in enumerate(onnx_node.output)
        ]

        return tfjs_node, output_aliases, pre_nodes, extra_weights

# ONNX to TensorFlow.js Direct Conversion Plan

## Executive Summary

This document outlines a detailed plan for implementing a Python script that directly converts ONNX models to TensorFlow.js format without requiring TensorFlow as an intermediate dependency. The converter will use the `onnx` Python package to read ONNX models and generate TFJS-compatible `model.json` and weight binary files.

**Key Benefits:**
- **No TensorFlow dependency** - Lighter weight, easier to install
- **Direct conversion** - Fewer intermediate steps, less chance for errors
- **Full control** - Custom optimizations and operator mappings
- **Educational** - Better understanding of both formats

**Current Status (December 2025):**
- ✅ TDD harness (ONNX ref + tfjs-node) with comprehensive test coverage
- ✅ Input/output naming fixed via tensor_map + Identity outputs
- ✅ Weights extraction/sharding and model.json generation working
- ✅ **Phase 1 Complete**: Core operators implemented with full tests (27 tests, 26 passing):
  - Basic ops: MatMul, Add, Sub, Mul, Div, Mod, Relu, Sigmoid, Tanh, Softmax
  - Reduction ops: ReduceMean, ReduceSum (with axes/keepdims support)
  - Data ops: Gather, Cast, Where/SelectV2, Shape
  - Advanced ops: Rsqrt, SquaredDifference, ConstantOfShape/Fill, Transpose
  - Comparison ops: GreaterOrEqual
  - Multi-output models supported
- ✅ **Complex operator decomposition implemented**:
  - **Gemm**: Full decomposition (Y = alpha\*A'\*B' + beta\*C) with transpose, scaling, and bias support
  - **LayerNormalization**: Complete decomposition into Mean, SquaredDifference, Rsqrt, scaling, and bias
  - **Conv2D**: NCHW↔NHWC format conversion with weight transpose, padding, strides, dilations, and bias support
  - **MaxPool**: NCHW↔NHWC format conversion with padding, kernel size, and strides support
  - **BatchNormalization**: NCHW↔NHWC format conversion with decomposition into variance+epsilon, rsqrt, scaling, and bias operations
- ✅ **Dtype support fully implemented**:
  - Dtype registry tracks all tensor dtypes throughout the graph
  - All operators infer correct dtypes from inputs (no hardcoded float32)
  - Cast operator correctly infers SrcT and DstT
  - Gather uses correct Tparams and Tindices
  - Supports float32, int32, int64, bool, and mixed-dtype models
  - 5 dtype-specific tests added
- ✅ Graph attribute accuracy: Reducers/Gather emit axis consts as real graph nodes
- ✅ **All required operators for target model implemented!**
- Previous workflow: ONNX → TensorFlow SavedModel (via tf2onnx) → TFJS (via tensorflowjs_converter)
- **Current workflow: ONNX → TFJS (direct conversion)** ✅

### Operator Support Summary

| Category | Operators | Status | Notes |
|----------|-----------|--------|-------|
| **Arithmetic** | Add, Sub, Mul, Div, Mod | ✅ | Full support |
| **Matrix Ops** | MatMul, Gemm | ✅ | Gemm fully decomposed |
| **Convolution** | Conv2D | ✅ | NCHW↔NHWC, weight transpose, padding, strides, dilations, bias |
| **Pooling** | MaxPool | ✅ | NCHW↔NHWC, padding, kernel size, strides |
| **Pooling** | AvgPool | ⏳ | Not yet implemented |
| **Activations** | Relu, Sigmoid, Tanh, Softmax | ✅ | Full support |
| **Reductions** | ReduceMean, ReduceSum | ✅ | With axes/keepdims |
| **Normalization** | LayerNormalization | ✅ | Fully decomposed |
| **Batch Norm** | BatchNormalization | ✅ | NCHW↔NHWC, decomposed to Add, Rsqrt, Mul, Sub |
| **Shape Ops** | Shape, Reshape, Transpose, Gather | ✅ | Full support |
| **Logic** | Where/SelectV2, GreaterEqual | ✅ | Full support |
| **Math** | Rsqrt, SquaredDifference, Cast | ✅ | Full support |
| **Constants** | Const, ConstantOfShape/Fill | ✅ | Full support |

**Total: 20+ operators implemented and tested**

---

## 1. Understanding the Source Format: ONNX

### 1.1 ONNX Model Structure

ONNX (Open Neural Network Exchange) uses Protocol Buffers for serialization. Key components:

```python
import onnx

model = onnx.load("model.onnx")

# Main components:
# 1. model.graph - The computational graph
# 2. model.graph.node[] - List of operations/nodes
# 3. model.graph.initializer[] - Model weights/constants
# 4. model.graph.input[] - Model inputs
# 5. model.graph.output[] - Model outputs
# 6. model.opset_import - ONNX opset version
```

### 1.2 ONNX Graph Nodes

Each node represents an operation:

```python
node = model.graph.node[0]
# node.op_type - Operation type (e.g., "MatMul", "Add", "Relu")
# node.input[] - List of input tensor names
# node.output[] - List of output tensor names
# node.attribute[] - Operation attributes (e.g., strides, padding)
# node.name - Optional node name
```

### 1.3 ONNX Initializers (Weights)

Initializers are constant tensors (weights, biases):

```python
initializer = model.graph.initializer[0]
# initializer.name - Tensor name
# initializer.data_type - Data type (FLOAT, INT64, etc.)
# initializer.dims - Shape as list [dim1, dim2, ...]
# initializer.raw_data - Binary weight data
```

### 1.4 ONNX Data Types

```python
from onnx import TensorProto

ONNX_TO_NUMPY_DTYPE = {
    TensorProto.FLOAT: np.float32,
    TensorProto.UINT8: np.uint8,
    TensorProto.INT8: np.int8,
    TensorProto.UINT16: np.uint16,
    TensorProto.INT16: np.int16,
    TensorProto.INT32: np.int32,
    TensorProto.INT64: np.int64,
    TensorProto.BOOL: np.bool_,
    TensorProto.FLOAT16: np.float16,
    TensorProto.DOUBLE: np.float64,
}
```

---

## 2. Understanding the Target Format: TensorFlow.js

### 2.1 TFJS Model Format

TensorFlow.js models consist of:

1. **model.json** - JSON file containing:
   - Model topology (computational graph)
   - Weights manifest (metadata about weight files)
   - Input/output signatures
   - Model metadata

2. **group{N}-shard{M}of{T}.bin** - Binary weight files:
   - Sharded into ~4MB chunks for browser caching
   - Raw binary data (no headers)
   - Concatenated weight tensors

### 2.2 model.json Structure

```json
{
  "format": "graph-model",
  "generatedBy": "ONNX to TFJS Converter v1.0.0",
  "convertedBy": "Direct ONNX Converter",

  "modelTopology": {
    "node": [
      {
        "name": "node_name",
        "op": "MatMul",  // TF operation name
        "input": ["input1", "input2"],
        "attr": {
          "transpose_a": {"b": false},
          "transpose_b": {"b": false},
          "T": {"type": "DT_FLOAT"}
        }
      }
    ],
    "library": {},
    "versions": {"producer": 898}
  },

  "weightsManifest": [
    {
      "paths": ["group1-shard1of2.bin", "group1-shard2of2.bin"],
      "weights": [
        {
          "name": "layer1/kernel",
          "shape": [1024, 1024],
          "dtype": "float32"
        }
      ]
    }
  ],

  "signature": {
    "inputs": {
      "input_name": {
        "name": "input_name:0",
        "dtype": "DT_FLOAT",
        "tensorShape": {
          "dim": [{"size": "-1"}, {"size": "1024"}]
        }
      }
    },
    "outputs": {
      "output_name": {
        "name": "output_name:0",
        "dtype": "DT_FLOAT",
        "tensorShape": {
          "dim": [{"size": "-1"}, {"size": "5"}]
        }
      }
    }
  }
}
```

### 2.3 TFJS Graph Nodes

TFJS uses TensorFlow's GraphDef format:

```json
{
  "name": "unique_node_name",
  "op": "TensorFlowOpName",  // Must match TF op names
  "input": ["input_tensor:0", "weight_tensor"],
  "attr": {
    "attribute_name": {
      "type": "value_type",  // "i", "f", "b", "s", "type", "shape", "list"
      "value_key": value     // "i", "f", "b", "s", "type", "shape", "list"
    }
  }
}
```

### 2.4 TFJS Data Types

```python
ONNX_TO_TFJS_DTYPE = {
    TensorProto.FLOAT: "float32",
    TensorProto.INT32: "int32",
    TensorProto.INT64: "int32",  # TFJS doesn't have int64, use int32
    TensorProto.UINT8: "uint8",
    TensorProto.BOOL: "bool",
    TensorProto.FLOAT16: "float32",  # Convert to float32
}

ONNX_TO_TF_DTYPE = {
    TensorProto.FLOAT: "DT_FLOAT",
    TensorProto.INT32: "DT_INT32",
    TensorProto.INT64: "DT_INT64",
    TensorProto.UINT8: "DT_UINT8",
    TensorProto.BOOL: "DT_BOOL",
}
```

---

## 3. Operator Mapping Strategy

### 3.1 Core Operator Mappings

ONNX and TensorFlow have similar but not identical operation names:

```python
ONNX_TO_TFJS_OP_MAP = {
    # Arithmetic operations
    "Add": "Add",
    "Sub": "Sub",
    "Mul": "Mul",
    "Div": "Div",
    "MatMul": "MatMul",

    # Activation functions
    "Relu": "Relu",
    "Sigmoid": "Sigmoid",
    "Tanh": "Tanh",
    "Softmax": "Softmax",
    "Elu": "Elu",
    "LeakyRelu": "LeakyRelu",

    # Normalization
    "BatchNormalization": "FusedBatchNorm",
    "LayerNormalization": "LayerNormalization",  # Custom handling needed

    # Reduction operations
    "ReduceSum": "Sum",
    "ReduceMean": "Mean",
    "ReduceMax": "Max",
    "ReduceMin": "Min",

    # Shape operations
    "Reshape": "Reshape",
    "Transpose": "Transpose",
    "Concat": "ConcatV2",
    "Split": "Split",
    "Slice": "Slice",
    "Gather": "GatherV2",
    "Squeeze": "Squeeze",
    "Unsqueeze": "ExpandDims",

    # Tensor operations
    "Cast": "Cast",
    "Shape": "Shape",
    "Constant": "Const",

    # Convolution
    "Conv": "Conv2D",  # May need custom handling for 1D/3D

    # Pooling
    "MaxPool": "MaxPool",
    "AveragePool": "AvgPool",

    # Advanced ops
    "Where": "Where",
    "TopK": "TopKV2",
    "NonZero": "Where",
}
```

### 3.2 Complex Operators Requiring Special Handling

Some ONNX operators need decomposition or special conversion logic:

1. **Gemm** (General Matrix Multiplication)
   - ONNX: `Y = alpha * A * B + beta * C`
   - TFJS: Decompose into `MatMul`, `Mul`, `Add`

2. **LayerNormalization**
   - Calculate mean and variance
   - Normalize and scale
   - Multiple TFJS ops needed

3. **LSTM/GRU**
   - Complex decomposition into basic ops
   - May need to match TFJS layer format

4. **Einsum**
   - Direct mapping if TFJS supports the equation
   - Otherwise decompose into basic operations

5. **Pad**
   - ONNX uses different padding modes than TF
   - Need mode conversion (constant, reflect, edge)

---

## 4. Implementation Architecture

### 4.1 High-Level Component Design

```
┌─────────────────────────────────────────────────────────┐
│                  onnx_to_tfjs.py                         │
│                  (Main Converter Script)                 │
└────────────────────┬────────────────────────────────────┘
                     │
                     ├─► ONNXModelLoader
                     │   • Load ONNX model
                     │   • Extract graph structure
                     │   • Parse initializers
                     │   • Validate model
                     │
                     ├─► GraphConverter
                     │   • Convert ONNX nodes to TFJS nodes
                     │   • Map operators
                     │   • Handle attributes
                     │   • Build execution order
                     │
                     ├─► WeightConverter
                     │   • Extract weight tensors
                     │   • Convert data types
                     │   • Organize into groups
                     │   • Create weight manifest
                     │
                     ├─► WeightShardWriter
                     │   • Shard weights into 4MB chunks
                     │   • Write binary files
                     │   • Generate file names
                     │
                     └─► ModelJSONWriter
                         • Build model.json structure
                         • Write topology
                         • Write signature
                         • Write metadata
```

### 4.2 Class Structure

```python
class ONNXToTFJSConverter:
    """Main converter class orchestrating the conversion."""

    def __init__(self, onnx_model_path: str):
        self.onnx_model = onnx.load(onnx_model_path)
        self.graph_converter = GraphConverter()
        self.weight_converter = WeightConverter()

    def convert(self, output_dir: str) -> None:
        """Execute the full conversion pipeline."""
        # 1. Load and validate ONNX model
        # 2. Convert graph topology
        # 3. Extract and convert weights
        # 4. Shard weights into bins
        # 5. Generate model.json
        # 6. Write all files to output_dir


class GraphConverter:
    """Converts ONNX graph to TFJS graph."""

    def __init__(self):
        self.op_mapper = OperatorMapper()
        self.attr_converter = AttributeConverter()

    def convert_graph(self, onnx_graph) -> dict:
        """Convert ONNX graph to TFJS modelTopology."""
        tfjs_nodes = []
        for onnx_node in onnx_graph.node:
            tfjs_node = self._convert_node(onnx_node)
            tfjs_nodes.append(tfjs_node)
        return {"node": tfjs_nodes, "library": {}, "versions": {"producer": 898}}

    def _convert_node(self, onnx_node) -> dict:
        """Convert a single ONNX node to TFJS node."""
        tfjs_op = self.op_mapper.map_op(onnx_node.op_type)
        tfjs_attrs = self.attr_converter.convert_attributes(
            onnx_node.op_type,
            onnx_node.attribute
        )
        return {
            "name": onnx_node.name or self._generate_name(onnx_node),
            "op": tfjs_op,
            "input": list(onnx_node.input),
            "attr": tfjs_attrs
        }


class OperatorMapper:
    """Maps ONNX operators to TFJS operators."""

    def __init__(self):
        self.op_map = ONNX_TO_TFJS_OP_MAP
        self.complex_ops = {
            "Gemm": self._handle_gemm,
            "LayerNormalization": self._handle_layer_norm,
            # Add more complex handlers
        }

    def map_op(self, onnx_op: str) -> Union[str, List[dict]]:
        """Map ONNX op to TFJS op(s)."""
        if onnx_op in self.complex_ops:
            return self.complex_ops[onnx_op]()
        return self.op_map.get(onnx_op, onnx_op)


class AttributeConverter:
    """Converts ONNX attributes to TFJS attributes."""

    def convert_attributes(self, op_type: str, onnx_attrs) -> dict:
        """Convert ONNX attributes to TFJS format."""
        tfjs_attrs = {}
        for attr in onnx_attrs:
            tfjs_attr = self._convert_attribute(attr)
            tfjs_attrs[attr.name] = tfjs_attr
        return tfjs_attrs

    def _convert_attribute(self, attr) -> dict:
        """Convert single attribute to TFJS format."""
        # Handle different attribute types:
        # AttributeProto.INT, FLOAT, STRING, TENSOR, etc.
        if attr.type == AttributeProto.INT:
            return {"i": str(attr.i)}
        elif attr.type == AttributeProto.FLOAT:
            return {"f": attr.f}
        # ... handle other types


class WeightConverter:
    """Extracts and converts ONNX weights."""

    def extract_weights(self, onnx_graph) -> List[dict]:
        """Extract all weights from ONNX initializers."""
        weights = []
        for initializer in onnx_graph.initializer:
            weight = self._convert_weight(initializer)
            weights.append(weight)
        return weights

    def _convert_weight(self, initializer) -> dict:
        """Convert single ONNX weight tensor."""
        # Extract numpy array from raw_data
        dtype = ONNX_TO_NUMPY_DTYPE[initializer.data_type]
        shape = list(initializer.dims)

        # Parse raw bytes to numpy array
        if initializer.raw_data:
            array = np.frombuffer(initializer.raw_data, dtype=dtype)
        else:
            # Handle other data formats (float_data, int64_data, etc.)
            array = self._extract_from_field(initializer)

        array = array.reshape(shape)

        return {
            "name": initializer.name,
            "data": array,
            "shape": shape,
            "dtype": ONNX_TO_TFJS_DTYPE[initializer.data_type]
        }


class WeightShardWriter:
    """Shards weights into binary files."""

    SHARD_SIZE = 4 * 1024 * 1024  # 4MB

    def write_shards(self, weights: List[dict], output_dir: str) -> List[dict]:
        """Shard weights and write binary files."""
        manifest = []
        current_shard = []
        current_size = 0
        shard_index = 1

        for weight in weights:
            weight_bytes = weight["data"].tobytes()
            weight_size = len(weight_bytes)

            if current_size + weight_size > self.SHARD_SIZE and current_shard:
                # Write current shard
                self._write_shard(current_shard, output_dir, shard_index)
                manifest.append(self._create_manifest_entry(current_shard, shard_index))
                current_shard = []
                current_size = 0
                shard_index += 1

            current_shard.append(weight)
            current_size += weight_size

        # Write final shard
        if current_shard:
            self._write_shard(current_shard, output_dir, shard_index)
            manifest.append(self._create_manifest_entry(current_shard, shard_index))

        return manifest

    def _write_shard(self, weights: List[dict], output_dir: str, index: int):
        """Write a single shard file."""
        filename = f"group1-shard{index}of{total}.bin"
        filepath = os.path.join(output_dir, filename)

        with open(filepath, "wb") as f:
            for weight in weights:
                f.write(weight["data"].tobytes())


class ModelJSONWriter:
    """Writes the model.json file."""

    def write_model_json(
        self,
        topology: dict,
        weights_manifest: List[dict],
        signature: dict,
        output_path: str
    ):
        """Write complete model.json."""
        model_json = {
            "format": "graph-model",
            "generatedBy": "ONNX",
            "convertedBy": "ONNX to TFJS Direct Converter v1.0.0",
            "modelTopology": topology,
            "weightsManifest": weights_manifest,
            "signature": signature
        }

        with open(output_path, "w") as f:
            json.dump(model_json, f, indent=2)
```

---

## 5. Detailed Implementation Steps

### Step 1: Project Setup

```bash
# Create project structure
mkdir onnx_to_tfjs
cd onnx_to_tfjs

# Create Python files
touch onnx_to_tfjs.py
touch graph_converter.py
touch weight_converter.py
touch operator_mapper.py
touch attribute_converter.py
touch utils.py
touch test_converter.py

# Install dependencies
pip install onnx numpy
```

### Step 2: Implement ONNXModelLoader

```python
# In onnx_to_tfjs.py

import onnx
from onnx import numpy_helper

class ONNXModelLoader:
    """Loads and validates ONNX models."""

    def __init__(self, model_path: str):
        self.model_path = model_path
        self.model = None

    def load(self):
        """Load ONNX model from file."""
        self.model = onnx.load(self.model_path)
        onnx.checker.check_model(self.model)
        return self.model

    def get_graph(self):
        """Get the computational graph."""
        return self.model.graph

    def get_inputs(self):
        """Extract model inputs with shapes and types."""
        inputs = {}
        for input_tensor in self.model.graph.input:
            # Skip if this is an initializer (weight)
            if self._is_initializer(input_tensor.name):
                continue

            inputs[input_tensor.name] = {
                "dtype": self._get_dtype(input_tensor),
                "shape": self._get_shape(input_tensor)
            }
        return inputs

    def get_outputs(self):
        """Extract model outputs with shapes and types."""
        outputs = {}
        for output_tensor in self.model.graph.output:
            outputs[output_tensor.name] = {
                "dtype": self._get_dtype(output_tensor),
                "shape": self._get_shape(output_tensor)
            }
        return outputs
```

### Step 3: Implement OperatorMapper

```python
# In operator_mapper.py

class OperatorMapper:
    """Maps ONNX operators to TensorFlow operators."""

    def __init__(self):
        self.simple_mappings = {
            # Direct 1:1 mappings
            "Add": "Add",
            "Sub": "Sub",
            "Mul": "Mul",
            "Div": "RealDiv",
            "MatMul": "MatMul",
            "Relu": "Relu",
            "Sigmoid": "Sigmoid",
            "Tanh": "Tanh",
            # ... more mappings
        }

        self.complex_handlers = {
            "Gemm": self._decompose_gemm,
            "BatchNormalization": self._handle_batch_norm,
            # ... more complex handlers
        }

    def map_operator(self, onnx_op_type: str, onnx_node) -> List[dict]:
        """
        Map an ONNX operator to one or more TFJS operators.

        Returns:
            List of TFJS node dictionaries
        """
        if onnx_op_type in self.complex_handlers:
            return self.complex_handlers[onnx_op_type](onnx_node)

        tfjs_op = self.simple_mappings.get(onnx_op_type)
        if tfjs_op is None:
            raise ValueError(f"Unsupported ONNX operator: {onnx_op_type}")

        return [{"op": tfjs_op}]

    def _decompose_gemm(self, onnx_node) -> List[dict]:
        """
        Decompose ONNX Gemm into MatMul + Add.

        Gemm: Y = alpha * A @ B + beta * C
        """
        # Extract attributes
        alpha = self._get_attr(onnx_node, "alpha", 1.0)
        beta = self._get_attr(onnx_node, "beta", 1.0)
        transA = self._get_attr(onnx_node, "transA", 0)
        transB = self._get_attr(onnx_node, "transB", 0)

        nodes = []

        # Handle transposes if needed
        # Handle alpha scaling
        # MatMul
        # Handle beta scaling
        # Add

        return nodes
```

### Step 4: Implement AttributeConverter

```python
# In attribute_converter.py

from onnx import AttributeProto

class AttributeConverter:
    """Converts ONNX attributes to TFJS attribute format."""

    def convert(self, onnx_op_type: str, onnx_attributes) -> dict:
        """Convert all attributes for an operator."""
        tfjs_attrs = {}

        for attr in onnx_attributes:
            converted = self._convert_single_attr(attr)
            if converted is not None:
                tfjs_attrs[attr.name] = converted

        # Add operator-specific attributes
        tfjs_attrs = self._add_op_specific_attrs(onnx_op_type, tfjs_attrs)

        return tfjs_attrs

    def _convert_single_attr(self, attr) -> dict:
        """Convert a single ONNX attribute to TFJS format."""
        if attr.type == AttributeProto.INT:
            return {"i": str(attr.i)}
        elif attr.type == AttributeProto.FLOAT:
            return {"f": attr.f}
        elif attr.type == AttributeProto.STRING:
            return {"s": attr.s.decode("utf-8")}
        elif attr.type == AttributeProto.INTS:
            return {"list": {"i": [str(i) for i in attr.ints]}}
        elif attr.type == AttributeProto.FLOATS:
            return {"list": {"f": list(attr.floats)}}
        # ... handle other types

    def _add_op_specific_attrs(self, op_type: str, attrs: dict) -> dict:
        """Add required TFJS attributes that ONNX doesn't specify."""
        if op_type == "MatMul":
            # TFJS requires T attribute for type
            attrs["T"] = {"type": "DT_FLOAT"}
            attrs["transpose_a"] = {"b": False}
            attrs["transpose_b"] = {"b": False}

        return attrs
```

### Step 5: Implement WeightConverter

```python
# In weight_converter.py

import numpy as np
from onnx import TensorProto

class WeightConverter:
    """Extracts and converts ONNX weights to TFJS format."""

    DTYPE_MAP = {
        TensorProto.FLOAT: (np.float32, "float32"),
        TensorProto.INT32: (np.int32, "int32"),
        TensorProto.INT64: (np.int64, "int32"),  # Downcast to int32
        TensorProto.UINT8: (np.uint8, "uint8"),
        TensorProto.BOOL: (np.bool_, "bool"),
    }

    def extract_all_weights(self, onnx_graph):
        """Extract all initializers as weight tensors."""
        weights = []

        for initializer in onnx_graph.initializer:
            weight = self._extract_weight(initializer)
            weights.append(weight)

        return weights

    def _extract_weight(self, initializer):
        """Extract a single weight tensor."""
        # Get numpy dtype and tfjs dtype string
        np_dtype, tfjs_dtype = self.DTYPE_MAP[initializer.data_type]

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
            raise ValueError(f"Unknown data format for {initializer.name}")

        # Reshape to correct dimensions
        shape = list(initializer.dims)
        if shape:  # Non-scalar
            array = array.reshape(shape)

        return {
            "name": initializer.name,
            "data": array,
            "shape": shape if shape else [],
            "dtype": tfjs_dtype
        }

    def create_weights_manifest(self, weights, num_shards):
        """Create the weightsManifest section for model.json."""
        shard_paths = [
            f"group1-shard{i+1}of{num_shards}.bin"
            for i in range(num_shards)
        ]

        manifest = [{
            "paths": shard_paths,
            "weights": [
                {
                    "name": w["name"],
                    "shape": w["shape"],
                    "dtype": w["dtype"]
                }
                for w in weights
            ]
        }]

        return manifest
```

### Step 6: Implement Weight Sharding

```python
# In weight_converter.py (continued)

class WeightShardWriter:
    """Writes weights to sharded binary files."""

    SHARD_SIZE_MB = 4
    SHARD_SIZE_BYTES = SHARD_SIZE_MB * 1024 * 1024

    def write_shards(self, weights, output_dir):
        """
        Write weights to sharded binary files.

        Returns:
            Number of shards created
        """
        os.makedirs(output_dir, exist_ok=True)

        # Calculate total size
        total_size = sum(w["data"].nbytes for w in weights)
        num_shards = max(1, (total_size + self.SHARD_SIZE_BYTES - 1) // self.SHARD_SIZE_BYTES)

        # Write all weights to a single buffer first
        buffer = bytearray()
        for weight in weights:
            # Convert to little-endian bytes
            weight_bytes = weight["data"].astype(weight["data"].dtype).tobytes()
            buffer.extend(weight_bytes)

        # Split buffer into shards
        bytes_per_shard = len(buffer) // num_shards

        for i in range(num_shards):
            start = i * bytes_per_shard
            if i == num_shards - 1:
                # Last shard gets all remaining bytes
                end = len(buffer)
            else:
                end = start + bytes_per_shard

            shard_data = buffer[start:end]
            filename = f"group1-shard{i+1}of{num_shards}.bin"
            filepath = os.path.join(output_dir, filename)

            with open(filepath, "wb") as f:
                f.write(shard_data)

        return num_shards
```

### Step 7: Implement Main Converter

```python
# In onnx_to_tfjs.py (main converter)

class ONNXToTFJSConverter:
    """Main converter class."""

    def __init__(self):
        self.graph_converter = GraphConverter()
        self.weight_converter = WeightConverter()
        self.shard_writer = WeightShardWriter()

    def convert(self, onnx_path: str, output_dir: str):
        """
        Convert ONNX model to TFJS format.

        Args:
            onnx_path: Path to ONNX model file
            output_dir: Directory to write TFJS model files
        """
        print(f"Loading ONNX model from {onnx_path}")

        # Load ONNX model
        loader = ONNXModelLoader(onnx_path)
        model = loader.load()
        graph = loader.get_graph()

        print(f"Converting graph with {len(graph.node)} nodes")

        # Convert graph topology
        topology = self.graph_converter.convert_graph(graph)

        print(f"Extracting {len(graph.initializer)} weight tensors")

        # Extract weights
        weights = self.weight_converter.extract_all_weights(graph)

        # Write weight shards
        print(f"Writing weight shards to {output_dir}")
        num_shards = self.shard_writer.write_shards(weights, output_dir)

        # Create weights manifest
        weights_manifest = self.weight_converter.create_weights_manifest(
            weights, num_shards
        )

        # Create signature
        signature = self._create_signature(loader)

        # Write model.json
        print("Writing model.json")
        model_json = {
            "format": "graph-model",
            "generatedBy": f"ONNX {model.opset_import[0].version}",
            "convertedBy": "ONNX to TFJS Direct Converter v1.0.0",
            "modelTopology": topology,
            "weightsManifest": weights_manifest,
            "signature": signature
        }

        model_json_path = os.path.join(output_dir, "model.json")
        with open(model_json_path, "w") as f:
            json.dump(model_json, f, indent=2)

        print(f"✓ Conversion complete! Model saved to {output_dir}")
        print(f"  - model.json ({os.path.getsize(model_json_path) / 1024:.1f} KB)")
        print(f"  - {num_shards} weight shard(s)")

    def _create_signature(self, loader):
        """Create the signature section."""
        inputs = loader.get_inputs()
        outputs = loader.get_outputs()

        signature = {
            "inputs": {},
            "outputs": {}
        }

        for name, info in inputs.items():
            signature["inputs"][name] = {
                "name": f"{name}:0",
                "dtype": info["dtype"],
                "tensorShape": {
                    "dim": [{"size": str(d)} for d in info["shape"]]
                }
            }

        for name, info in outputs.items():
            signature["outputs"][name] = {
                "name": f"{name}:0",
                "dtype": info["dtype"],
                "tensorShape": {
                    "dim": [{"size": str(d)} for d in info["shape"]]
                }
            }

        return signature


def main():
    """CLI entry point."""
    import argparse

    parser = argparse.ArgumentParser(
        description="Convert ONNX models to TensorFlow.js format"
    )
    parser.add_argument("onnx_path", help="Path to ONNX model file")
    parser.add_argument("output_dir", help="Output directory for TFJS model")

    args = parser.parse_args()

    converter = ONNXToTFJSConverter()
    converter.convert(args.onnx_path, args.output_dir)


if __name__ == "__main__":
    main()
```

---

## 6. Critical Challenges and Solutions

### Challenge 1: Operator Compatibility

**Problem:** Not all ONNX operators have direct TFJS equivalents.

**Solutions:**
- Maintain comprehensive operator mapping table
- Implement decomposition for complex ops (Gemm → MatMul + Add)
- Provide fallback implementations for rare operators
- Document unsupported operators clearly

### Challenge 2: Data Type Mismatches

**Problem:** ONNX supports types TFJS doesn't (int64, float64).

**Solutions:**
- Downcast int64 → int32 (document precision loss)
- Convert float64 → float32
- Warn users about type conversions
- Provide option to fail on incompatible types

### Challenge 3: Dynamic Shapes

**Problem:** ONNX allows dynamic dimensions; TFJS needs specific shapes.

**Solutions:**
- Use "-1" for batch dimensions in signature
- Preserve dynamic shape information from ONNX
- Test with multiple batch sizes

### Challenge 4: Attribute Mapping

**Problem:** ONNX and TF use different attribute names/formats.

**Solutions:**
- Create per-operator attribute mapping tables
- Handle default values when attributes are missing
- Convert between attribute formats (list vs scalar)

### Challenge 5: Graph Optimization

**Problem:** ONNX graphs may have inefficiencies TFJS can optimize.

**Solutions:**
- Implement basic constant folding
- Merge sequential operations where possible
- Remove identity/no-op nodes
- Consider using ONNX's built-in optimizer first

### Challenge 6: Control Flow

**Problem:** ONNX has If/Loop nodes; TFJS uses different control flow.

**Solutions:**
- Phase 1: Don't support control flow (document limitation)
- Phase 2: Convert to TFJS control flow operators
- Alternative: Suggest using ONNX Runtime for complex models

---

## 7. Testing Strategy

### 7.1 Unit Tests

Test individual components:

```python
# test_operator_mapper.py
def test_simple_mapping():
    mapper = OperatorMapper()
    assert mapper.map_operator("Add", mock_node) == [{"op": "Add"}]

def test_gemm_decomposition():
    mapper = OperatorMapper()
    result = mapper.map_operator("Gemm", mock_gemm_node)
    assert len(result) >= 2  # Should decompose to multiple ops
    assert result[0]["op"] == "MatMul"
```

### 7.2 Integration Tests

Test full conversion pipeline:

```python
# test_converter.py
def test_simple_model_conversion():
    # Create simple ONNX model
    model = create_simple_onnx_model()

    # Convert
    converter = ONNXToTFJSConverter()
    converter.convert("test_model.onnx", "test_output")

    # Verify files exist
    assert os.path.exists("test_output/model.json")
    assert os.path.exists("test_output/group1-shard1of1.bin")

    # Verify model.json structure
    with open("test_output/model.json") as f:
        model_json = json.load(f)
    assert model_json["format"] == "graph-model"
    assert "modelTopology" in model_json
    assert "weightsManifest" in model_json
```

### 7.3 Numerical Accuracy Tests

Compare outputs with ONNX Runtime:

```python
# test_accuracy.py
import onnxruntime as ort

def test_numerical_accuracy():
    # Run ONNX model
    onnx_session = ort.InferenceSession("model.onnx")
    onnx_output = onnx_session.run(None, inputs)

    # Run TFJS model (via Node.js)
    tfjs_output = run_tfjs_model("tfjs_model", inputs)

    # Compare outputs
    np.testing.assert_allclose(
        onnx_output, tfjs_output,
        rtol=1e-5, atol=1e-6
    )
```

### 7.4 Real-World Model Tests

Test with actual models:

- Simple MLP (fully connected network)
- CNN (ResNet-18 subset)
- RNN/LSTM (if supported)
- Transformer (attention mechanism)
- The poker model (BetterTRM)

---

## 8. Implementation Phases

### Phase 1: MVP (Minimum Viable Product) ✅ **COMPLETE**

**Goal:** Convert simple feedforward networks

**Supported Operators:** ✅
- ✅ MatMul, Add, Sub, Mul, Div, Mod
- ✅ Relu, Sigmoid, Tanh, Softmax
- ✅ Reshape, Gather (axis), ReduceMean (axes/keepdims)
- ✅ Const (weights + small axis consts), Cast

**Deliverables:** ✅
- ✅ Working converter for basic ops
- ✅ Weight extraction and sharding
- ✅ model.json generation
- ✅ Comprehensive unit tests (17 tests)
- ✅ Documentation

**Success Criteria:** ✅
- ✅ Can convert simple MLP models
- ✅ Numerical accuracy within 1e-5
- ✅ Generated files loadable in TFJS

### Phase 2: Core Operations ✅ **COMPLETE**

**Goal:** Support most common neural network operations

**Implemented Operators:** ✅
- ✅ LayerNormalization (full decomposition with Mean, SquaredDifference, Rsqrt, scaling, bias)
- ✅ ReduceSum (axes/keepdims support)
- ✅ Shape, ConstantOfShape/Fill
- ✅ Where/SelectV2, Rsqrt, SquaredDifference, Transpose
- ✅ Gemm (full decomposition with alpha, beta, transA, transB support)
- ✅ Cast (full dtype support with SrcT and DstT inference)
- ✅ Mod, GreaterEqual (fully tested)
- ✅ **Conv2D** (NCHW↔NHWC conversion with weight transpose, padding, strides, dilations, bias)
- ✅ **MaxPool** (NCHW↔NHWC conversion with padding, kernel size, strides)
- ✅ **BatchNormalization** (NCHW↔NHWC conversion with full decomposition)

**Not Yet Implemented (optional):**
- ⏳ AvgPool (average pooling - not required for target model)
- ⏳ Slice, Split (may be needed for some models)

**Deliverables:** ✅
- ✅ Extended operator support (20+ operators)
- ✅ Operator decomposition logic (Gemm, LayerNormalization, Conv2D, BatchNorm)
- ✅ Integration tests (27 tests with ONNX/TFJS comparison, 26 passing)
- ✅ Accuracy tests vs ONNX Runtime

**Success Criteria:** ✅ **COMPLETE**
- ✅ Can convert CNN models (Conv2D, MaxPool, BatchNorm all implemented)
- ✅ High operator coverage for MLP/Transformer models
- ✅ All operators required for target model implemented

### Phase 3: Advanced Features & Real-World Testing 🔄 **READY TO START**

**Goal:** Test with real models and add production features

**Completed Features:** ✅
- ✅ Complex operator decomposition (Gemm, LayerNormalization, Conv2D, BatchNorm)
- ✅ Attribute mapping for axes, keepdims, padding, strides, etc.
- ✅ Comprehensive test suite (27 tests, 26 passing)
- ✅ Full dtype support with registry and inference
- ✅ NCHW↔NHWC format conversion for CNN operators

**Next Steps - Testing with Real Models:**
- 🎯 **Test with target poker model (BetterTRM/rebel_198_9900.onnx)**
  - Convert the actual ONNX model
  - Verify all operators are supported
  - Test numerical accuracy vs ONNX Runtime
  - Fix any issues that arise
- ⏳ Test with other real-world models (ResNet, Transformer, etc.)
- ⏳ Add any missing operators discovered during testing

**Optional Enhancement Features:**
- ⏳ Graph optimization passes (constant folding, dead code elimination)
- ⏳ Better error messages with unsupported op suggestions
- ⏳ Progress reporting for large models
- ⏳ Quantization support (if needed)
- ⏳ AvgPool, Slice, Split operators (if needed)

**Deliverables:**
- 🎯 **Successfully convert target poker model**
- ✅ Comprehensive test suite
- ⏳ User guide and examples
- ⏳ Documentation of any limitations found

**Success Criteria:**
- 🎯 **Target poker model converts successfully and runs in TFJS**
- ✅ Numerical accuracy competitive with official converter (within tolerance)
- ✅ Well-tested core functionality

### Phase 4: Production Ready

**Goal:** Robust, production-quality tool

**Additional Features:**
- CLI with rich options
- Validation and debugging tools
- Model comparison utilities
- Batch conversion
- CI/CD integration
- Performance benchmarks

**Deliverables:**
- Published package (PyPI)
- Complete documentation
- Example conversions
- Known limitations doc

---

## 9. File Structure

```
onnx_to_tfjs/
├── onnx_to_tfjs/
│   ├── __init__.py
│   ├── converter.py           # Main ONNXToTFJSConverter class
│   ├── graph_converter.py     # GraphConverter class
│   ├── operator_mapper.py     # OperatorMapper class
│   ├── attribute_converter.py # AttributeConverter class
│   ├── weight_converter.py    # WeightConverter class
│   ├── shard_writer.py        # WeightShardWriter class
│   ├── utils.py               # Utility functions
│   └── constants.py           # Operator maps, dtype maps
├── tests/
│   ├── __init__.py
│   ├── test_operator_mapper.py
│   ├── test_graph_converter.py
│   ├── test_weight_converter.py
│   ├── test_integration.py
│   └── test_accuracy.py
├── examples/
│   ├── simple_mlp.py          # Create and convert simple model
│   ├── convert_resnet.py      # Convert ResNet example
│   └── compare_outputs.py     # Compare ONNX vs TFJS outputs
├── docs/
│   ├── OPERATORS.md           # Supported operators
│   ├── LIMITATIONS.md         # Known limitations
│   └── EXAMPLES.md            # Usage examples
├── setup.py
├── requirements.txt
├── README.md
└── LICENSE
```

---

## 10. Usage Examples

### Basic Conversion

```python
from onnx_to_tfjs import ONNXToTFJSConverter

converter = ONNXToTFJSConverter()
converter.convert("model.onnx", "tfjs_model")
```

### CLI Usage

```bash
# Basic conversion
python -m onnx_to_tfjs model.onnx tfjs_model

# With options
python -m onnx_to_tfjs model.onnx tfjs_model \
    --shard-size 4 \
    --validate \
    --verbose
```

### Programmatic Usage with Options

```python
converter = ONNXToTFJSConverter(
    shard_size_mb=4,
    optimize_graph=True,
    validate_output=True
)

try:
    converter.convert("model.onnx", "tfjs_model")
except UnsupportedOperatorError as e:
    print(f"Model uses unsupported operator: {e.operator}")
    print(f"Supported operators: {converter.list_supported_ops()}")
```

---

## 11. Performance Considerations

### Conversion Speed

- **Target:** < 1 minute for models up to 100MB
- **Optimization:** Use numpy for weight processing
- **Profiling:** Identify and optimize bottlenecks

### Memory Usage

- **Stream processing:** Process weights in chunks for large models
- **Avoid duplication:** Don't keep multiple copies of weight data
- **Monitor:** Add memory usage tracking

### Output Size

- **Weight sharding:** 4MB shards optimal for browser caching
- **JSON compression:** Consider gzip compression for model.json
- **Quantization:** Future feature for smaller models

---

## 12. Error Handling

### Error Categories

1. **Validation Errors**
   - Invalid ONNX file
   - Corrupted model
   - Unsupported opset version

2. **Conversion Errors**
   - Unsupported operator
   - Incompatible attributes
   - Data type mismatch

3. **IO Errors**
   - Cannot read input file
   - Cannot write output files
   - Insufficient disk space

### Error Messages

Provide actionable error messages:

```python
# Bad:
raise ValueError("Conversion failed")

# Good:
raise UnsupportedOperatorError(
    f"Operator '{op_type}' is not supported. "
    f"Supported operators: {', '.join(SUPPORTED_OPS)}. "
    f"Consider using ONNX Runtime or TensorFlow converter instead."
)
```

---

## 13. Future Enhancements

1. **Control Flow Support**
   - If/Loop node conversion
   - Subgraph handling

2. **Quantization**
   - INT8 quantization
   - Mixed precision

3. **Optimization Passes**
   - Constant folding
   - Dead code elimination
   - Operation fusion

4. **Debugging Tools**
   - Layer-by-layer output comparison
   - Visualization of graph diff
   - Performance profiling

5. **Extended Format Support**
   - Support for ONNX models with external weights
   - Support for model ensembles

---

## 14. Success Metrics

### Functional Metrics
- **Operator Coverage:** > 95% of common operators
- **Model Success Rate:** > 90% of popular architectures convertible
- **Numerical Accuracy:** < 1e-5 relative error

### Performance Metrics
- **Conversion Speed:** < 1 min for 100MB models
- **Memory Efficiency:** < 2x model size RAM usage
- **Output Size:** Within 5% of official converter

### Quality Metrics
- **Test Coverage:** > 80% code coverage
- **Documentation:** All public APIs documented
- **Examples:** 5+ real-world conversion examples

---

## 15. Risk Mitigation

### Risk 1: Incomplete Operator Support

**Mitigation:**
- Start with most common operators
- Document unsupported operators
- Provide fallback to official converter
- Add operators incrementally based on demand

### Risk 2: Numerical Accuracy Issues

**Mitigation:**
- Extensive numerical testing
- Compare with ONNX Runtime outputs
- Document precision limitations
- Provide accuracy validation tools

### Risk 3: TFJS Format Changes

**Mitigation:**
- Pin to specific TFJS version initially
- Monitor TFJS releases
- Version converter outputs
- Maintain backward compatibility

---

## 16. Conclusion

This plan provides a comprehensive roadmap for implementing a direct ONNX to TensorFlow.js converter. The phased approach allows for incremental development while delivering value at each stage.

**Key Takeaways:**
- Start with MVP supporting basic operators
- Focus on correctness over performance initially
- Extensive testing is critical
- Clear documentation of limitations
- Iterative improvement based on real-world usage

**Next Steps:**
1. Set up project structure
2. Implement Phase 1 (MVP)
3. Test with simple models
4. Iterate based on findings
5. Expand operator support

This converter will provide a lightweight alternative to the TensorFlow-based conversion pipeline, making it easier to deploy ONNX models in browser and Node.js environments.

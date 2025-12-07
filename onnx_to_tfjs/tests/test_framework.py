"""Test framework for comparing ONNX and TFJS model outputs."""

import os
import json
import subprocess
import tempfile
import numpy as np
import onnx
from pathlib import Path
from typing import Dict, List, Any

try:
    import onnxruntime as ort
    HAS_ONNXRUNTIME = True
except ImportError:
    HAS_ONNXRUNTIME = False
    # Try to use ONNX reference implementation as fallback
    try:
        from onnx.reference import ReferenceEvaluator
        HAS_ONNX_REFERENCE = True
    except ImportError:
        HAS_ONNX_REFERENCE = False


class ModelTester:
    """Framework for testing ONNX to TFJS conversion accuracy."""

    def __init__(self, verbose=True):
        self.verbose = verbose
        self.node_available = self._check_node_available()
        self.tfjs_available = self._check_tfjs_available()

    def _check_node_available(self) -> bool:
        """Check if Node.js is available."""
        try:
            result = subprocess.run(
                ["node", "--version"],
                capture_output=True,
                timeout=5
            )
            return result.returncode == 0
        except Exception:
            return False

    def _check_tfjs_available(self) -> bool:
        """Check if TensorFlow.js is available in Node.js."""
        if not self.node_available:
            return False

        try:
            result = subprocess.run(
                ["node", "-e", "require('@tensorflow/tfjs-node')"],
                capture_output=True,
                timeout=5
            )
            return result.returncode == 0
        except Exception:
            return False

    def run_onnx_model(
        self,
        model_path: str,
        inputs: Dict[str, np.ndarray]
    ) -> Dict[str, np.ndarray]:
        """
        Run an ONNX model with given inputs.

        Args:
            model_path: Path to ONNX model file
            inputs: Dictionary of input_name -> numpy array

        Returns:
            Dictionary of output_name -> numpy array
        """
        if HAS_ONNXRUNTIME:
            return self._run_onnx_with_runtime(model_path, inputs)
        elif HAS_ONNX_REFERENCE:
            return self._run_onnx_with_reference(model_path, inputs)
        else:
            raise RuntimeError(
                "Neither onnxruntime nor onnx.reference available. "
                "Install onnxruntime or use ONNX with reference implementation."
            )

    def _run_onnx_with_runtime(
        self,
        model_path: str,
        inputs: Dict[str, np.ndarray]
    ) -> Dict[str, np.ndarray]:
        """Run ONNX model using onnxruntime."""
        session = ort.InferenceSession(model_path)

        # Run inference
        onnx_outputs = session.run(None, inputs)

        # Get output names
        output_names = [output.name for output in session.get_outputs()]

        # Create output dictionary
        outputs = {
            name: output
            for name, output in zip(output_names, onnx_outputs)
        }

        if self.verbose:
            print(f"ONNX outputs (onnxruntime): {list(outputs.keys())}")
            for name, arr in outputs.items():
                print(f"  {name}: shape={arr.shape}, dtype={arr.dtype}")

        return outputs

    def _run_onnx_with_reference(
        self,
        model_path: str,
        inputs: Dict[str, np.ndarray]
    ) -> Dict[str, np.ndarray]:
        """Run ONNX model using reference implementation."""
        model = onnx.load(model_path)
        sess = ReferenceEvaluator(model)

        # Run inference
        onnx_outputs = sess.run(None, inputs)

        # Get output names from model
        output_names = [output.name for output in model.graph.output]

        # Create output dictionary
        if isinstance(onnx_outputs, (list, tuple)):
            outputs = {
                name: output
                for name, output in zip(output_names, onnx_outputs)
            }
        else:
            outputs = onnx_outputs

        if self.verbose:
            print(f"ONNX outputs (reference): {list(outputs.keys())}")
            for name, arr in outputs.items():
                print(f"  {name}: shape={arr.shape}, dtype={arr.dtype}")

        return outputs

    def run_tfjs_model(
        self,
        model_dir: str,
        inputs: Dict[str, np.ndarray]
    ) -> Dict[str, np.ndarray]:
        """
        Run a TFJS model via Node.js with given inputs.

        Args:
            model_dir: Directory containing model.json
            inputs: Dictionary of input_name -> numpy array

        Returns:
            Dictionary of output_name -> numpy array
        """
        if not self.tfjs_available:
            raise RuntimeError(
                "TensorFlow.js not available. Install with: npm install @tensorflow/tfjs-node"
            )

        # Create temporary file for inputs
        with tempfile.NamedTemporaryFile(
            mode='w',
            suffix='.json',
            delete=False
        ) as f:
            # Convert numpy arrays to lists for JSON serialization
            inputs_serializable = {
                name: {
                    "data": arr.flatten().tolist(),
                    "shape": list(arr.shape),
                    "dtype": str(arr.dtype)
                }
                for name, arr in inputs.items()
            }
            json.dump(inputs_serializable, f)
            inputs_file = f.name

        try:
            # Create Node.js script to run the model
            script = self._create_tfjs_runner_script(model_dir, inputs_file)

            # Write script to temp file
            with tempfile.NamedTemporaryFile(
                mode='w',
                suffix='.js',
                delete=False
            ) as f:
                f.write(script)
                script_file = f.name

            # Run Node.js script from project root to find node_modules
            # Find project root (where package.json is located)
            project_root = Path(__file__).parent.parent.parent
            node_modules_path = project_root / "node_modules"

            # Set NODE_PATH to help Node find modules
            env = os.environ.copy()
            env["NODE_PATH"] = str(node_modules_path)

            result = subprocess.run(
                ["node", script_file],
                capture_output=True,
                text=True,
                timeout=30,
                cwd=str(project_root),
                env=env
            )

            if result.returncode != 0:
                print(f"STDERR: {result.stderr}")
                raise RuntimeError(f"TFJS execution failed: {result.stderr}")

            # Parse output
            outputs = json.loads(result.stdout)

            # Convert back to numpy arrays
            outputs_np = {
                name: np.array(data["data"]).reshape(data["shape"])
                for name, data in outputs.items()
            }

            if self.verbose:
                print(f"TFJS outputs: {list(outputs_np.keys())}")
                for name, arr in outputs_np.items():
                    print(f"  {name}: shape={arr.shape}, dtype={arr.dtype}")

            return outputs_np

        finally:
            # Clean up temp files
            if os.path.exists(inputs_file):
                os.unlink(inputs_file)
            if os.path.exists(script_file):
                os.unlink(script_file)

    def get_tfjs_io_names(self, model_dir: str):
        """
        Load a TFJS model and return its declared input/output names.
        """
        if not self.tfjs_available:
            raise RuntimeError(
                "TensorFlow.js not available. Install with: npm install @tensorflow/tfjs-node"
            )

        script = """
const util = require('util');
if (typeof util.isNullOrUndefined !== 'function') {
    util.isNullOrUndefined = (v) => v === null || v === undefined;
}
const tf = require('@tensorflow/tfjs-node');
(async () => {
    const model = await tf.loadGraphModel('file://__MODEL_DIR__/model.json');
    const inputs = model.inputs.map(x => x.name);
    const outputs = model.outputs.map(x => x.name);
    console.log(JSON.stringify({inputs, outputs}));
})().catch(err => {
    console.error(err);
    process.exit(1);
});
""".replace("__MODEL_DIR__", model_dir)

        project_root = Path(__file__).parent.parent.parent
        env = os.environ.copy()
        env["NODE_PATH"] = str(project_root / "node_modules")

        result = subprocess.run(
            ["node", "-e", script],
            capture_output=True,
            text=True,
            timeout=20,
            cwd=str(project_root),
            env=env,
        )

        if result.returncode != 0:
            raise RuntimeError(
                f"Failed to load TFJS model: {result.stderr.strip()}"
            )

        return json.loads(result.stdout.strip())

    def _create_tfjs_runner_script(
        self,
        model_dir: str,
        inputs_file: str
    ) -> str:
        """Create a Node.js script to run TFJS model."""
        return """
const util = require('util');
if (typeof util.isNullOrUndefined !== 'function') {
    util.isNullOrUndefined = (v) => v === null || v === undefined;
}
const tf = require('@tensorflow/tfjs-node');
const fs = require('fs');

async function runModel() {
    try {
        // Load model
        console.error('Loading model from: __MODEL_DIR__/model.json');
        const model = await tf.loadGraphModel('file://__MODEL_DIR__/model.json');

        if (!model) {
            throw new Error('Model failed to load');
        }

        console.error('Model loaded successfully');
        console.error('Model inputs:', model.inputs.map(x => x.name));
        console.error('Model outputs:', model.outputs.map(x => x.name));

        // Load inputs
        const inputsData = JSON.parse(fs.readFileSync('__INPUTS_FILE__', 'utf8'));

        // Convert to tensors
        const inputs = {};
        for (const [name, data] of Object.entries(inputsData)) {
            const dtype = data.dtype.includes('int')
                ? 'int32'
                : (data.dtype.includes('bool') ? 'bool' : 'float32');
            inputs[name] = tf.tensor(data.data, data.shape, dtype);
            console.error(`Created input tensor '${name}': shape=${data.shape}, dtype=${dtype}`);
        }


        // Run inference
        console.error('Running inference...');
        const outputs = model.predict(inputs);

        // Convert outputs to JSON
        const result = {};

        if (Array.isArray(outputs)) {
            // Multiple outputs
            const outputNames = model.outputs.map(x => x.name);
            for (let i = 0; i < outputs.length; i++) {
                const name = outputNames[i] || `output_${i}`;
                const data = await outputs[i].data();
                result[name] = {
                    data: Array.from(data),
                    shape: outputs[i].shape
                };
                outputs[i].dispose();
            }
        } else if (outputs && typeof outputs === 'object' && outputs.data === undefined) {
            // Named outputs map
            for (const [name, tensor] of Object.entries(outputs)) {
                const data = await tensor.data();
                result[name] = {
                    data: Array.from(data),
                    shape: tensor.shape
                };
                tensor.dispose();
            }
        } else {
            // Single output tensor
            const data = await outputs.data();
            result['output'] = {
                data: Array.from(data),
                shape: outputs.shape
            };
            outputs.dispose();
        }

        // Clean up input tensors
        for (const tensor of Object.values(inputs)) {
            tensor.dispose();
        }

        console.log(JSON.stringify(result));
    } catch (error) {
        console.error('Error:', error.message);
        process.exit(1);
    }
}

runModel();
""".replace("__MODEL_DIR__", model_dir).replace("__INPUTS_FILE__", inputs_file)

    def compare_outputs(
        self,
        onnx_outputs: Dict[str, np.ndarray],
        tfjs_outputs: Dict[str, np.ndarray],
        rtol: float = 1e-5,
        atol: float = 1e-6
    ) -> bool:
        """
        Compare ONNX and TFJS outputs for numerical accuracy.

        Args:
            onnx_outputs: Outputs from ONNX model
            tfjs_outputs: Outputs from TFJS model
            rtol: Relative tolerance
            atol: Absolute tolerance

        Returns:
            True if outputs match within tolerance
        """
        # Check if output names match
        onnx_names = set(onnx_outputs.keys())
        tfjs_names = set(tfjs_outputs.keys())

        if onnx_names != tfjs_names:
            print(f"WARNING: Output names differ!")
            print(f"  ONNX: {onnx_names}")
            print(f"  TFJS: {tfjs_names}")

            # Try to match by position if names differ
            if len(onnx_outputs) == len(tfjs_outputs):
                onnx_values = list(onnx_outputs.values())
                tfjs_values = list(tfjs_outputs.values())

                all_match = True
                for i, (onnx_out, tfjs_out) in enumerate(zip(onnx_values, tfjs_values)):
                    matches = self._compare_arrays(
                        onnx_out, tfjs_out, rtol, atol, f"output_{i}"
                    )
                    all_match = all_match and matches

                return all_match
            else:
                return False

        # Compare each output
        all_match = True
        for name in onnx_names:
            matches = self._compare_arrays(
                onnx_outputs[name],
                tfjs_outputs[name],
                rtol,
                atol,
                name
            )
            all_match = all_match and matches

        return all_match

    def _compare_arrays(
        self,
        arr1: np.ndarray,
        arr2: np.ndarray,
        rtol: float,
        atol: float,
        name: str
    ) -> bool:
        """Compare two numpy arrays."""
        try:
            np.testing.assert_allclose(
                arr1,
                arr2,
                rtol=rtol,
                atol=atol,
                err_msg=f"Output '{name}' mismatch"
            )
            if self.verbose:
                max_diff = np.max(np.abs(arr1 - arr2))
                print(f"  ✓ {name}: max_diff={max_diff:.2e}")
            return True
        except AssertionError as e:
            print(f"  ✗ {name}: {e}")
            print(f"    ONNX: {arr1.flatten()[:5]}...")
            print(f"    TFJS: {arr2.flatten()[:5]}...")
            return False

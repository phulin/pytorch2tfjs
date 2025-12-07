"""Setup script for onnx_to_tfjs."""

from setuptools import setup, find_packages

setup(
    name="onnx_to_tfjs",
    version="0.1.0",
    description="Direct ONNX to TensorFlow.js converter",
    packages=find_packages(),
    install_requires=[
        "numpy>=1.21.0",
        "onnx>=1.12.0",
    ],
    extras_require={
        "dev": [
            "pytest>=7.0.0",
            "onnxruntime>=1.12.0",
        ],
    },
    python_requires=">=3.8",
)

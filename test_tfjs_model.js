// Test loading and running the converted TFJS poker model
const util = require('util');
if (typeof util.isNullOrUndefined !== 'function') {
    // TFJS kernels expect util.isNullOrUndefined on newer Node versions.
    util.isNullOrUndefined = (v) => v === null || v === undefined;
}
const tf = require('@tensorflow/tfjs-node');
const fs = require('fs');

async function main() {
    console.log('='  .repeat(60));
    console.log('TFJS POKER MODEL TEST');
    console.log('='.repeat(60));

    const modelPath = 'file://tfjs/rebel_model/model.json';

    console.log(`\nLoading model from: ${modelPath}`);
    const model = await tf.loadGraphModel(modelPath);

    console.log('✓ Model loaded successfully');

    // Get model info
    console.log('\nModel Inputs:');
    model.inputs.forEach((input, i) => {
        console.log(`  [${i}] ${input.name}: shape=${input.shape}, dtype=${input.dtype}`);
    });

    console.log('\nModel Outputs:');
    model.outputs.forEach((output, i) => {
        console.log(`  [${i}] ${output.name}: shape=${output.shape}, dtype=${output.dtype}`);
    });

    // Create sample inputs based on the model's input specifications
    console.log('\n' + '='.repeat(60));
    console.log('CREATING TEST INPUTS');
    console.log('='.repeat(60));

    const inputs = {};
    model.inputs.forEach(input => {
        // Replace -1 (dynamic dimension) with batch size 1
        const shape = input.shape.map(d => d === -1 ? 1 : d);

        let tensor;
        if (input.dtype === 'int32') {
            // Keep integer inputs in a safe range to avoid out-of-bounds gathers.
            tensor = tf.zeros(shape, 'int32');
        } else {
            // For float inputs, create random floats
            tensor = tf.randomNormal(shape);
        }

        inputs[input.name] = tensor;
        console.log(`  ${input.name}: shape=${shape}, dtype=${input.dtype}`);
    });

    // Run inference
    console.log('\n' + '='.repeat(60));
    console.log('RUNNING INFERENCE');
    console.log('='.repeat(60));

    try {
        const outputs = model.predict(inputs);

        console.log('\n✓ Inference completed successfully');

        console.log('\nOutputs:');
        if (Array.isArray(outputs)) {
            outputs.forEach((output, i) => {
                console.log(`  [${i}] ${model.outputs[i].name}:`);
                console.log(`      Shape: ${output.shape}`);
                console.log(`      Dtype: ${output.dtype}`);
                console.log(`      Min: ${output.min().dataSync()[0].toFixed(4)}`);
                console.log(`      Max: ${output.max().dataSync()[0].toFixed(4)}`);
                console.log(`      Mean: ${output.mean().dataSync()[0].toFixed(4)}`);
            });
        } else {
            console.log(`  ${model.outputs[0].name}:`);
            console.log(`      Shape: ${outputs.shape}`);
            console.log(`      Dtype: ${outputs.dtype}`);
            console.log(`      Min: ${outputs.min().dataSync()[0].toFixed(4)}`);
            console.log(`      Max: ${outputs.max().dataSync()[0].toFixed(4)}`);
            console.log(`      Mean: ${outputs.mean().dataSync()[0].toFixed(4)}`);
        }

        console.log('\n' + '='.repeat(60));
        console.log('✓ SUCCESS! Model loads and runs correctly.');
        console.log('='.repeat(60));

        // Clean up
        Object.values(inputs).forEach(t => t.dispose());
        if (Array.isArray(outputs)) {
            outputs.forEach(t => t.dispose());
        } else {
            outputs.dispose();
        }

    } catch (error) {
        console.error('\n✗ ERROR during inference:');
        console.error(error);
        process.exit(1);
    }
}

main().catch(err => {
    console.error('Fatal error:', err);
    process.exit(1);
});

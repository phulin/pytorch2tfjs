"""Weight shard writer."""

import os


class WeightShardWriter:
    """Writes weights to sharded binary files."""

    SHARD_SIZE_MB = 4
    SHARD_SIZE_BYTES = SHARD_SIZE_MB * 1024 * 1024

    def write_shards(self, weights, output_dir):
        """
        Write weights to sharded binary files.

        Args:
            weights: List of weight dictionaries with 'data' key
            output_dir: Output directory

        Returns:
            Number of shards created
        """
        os.makedirs(output_dir, exist_ok=True)

        # Concatenate all weights into a single buffer
        buffer = bytearray()
        for weight in weights:
            # Convert to little-endian bytes
            weight_bytes = weight["data"].tobytes()
            buffer.extend(weight_bytes)

        # Calculate number of shards needed
        total_size = len(buffer)
        if total_size == 0:
            num_shards = 1
            # Create an empty shard
            filename = f"group1-shard1of1.bin"
            filepath = os.path.join(output_dir, filename)
            with open(filepath, "wb") as f:
                pass
            return 1

        num_shards = max(
            1, (total_size + self.SHARD_SIZE_BYTES - 1) // self.SHARD_SIZE_BYTES
        )

        # Write shards
        bytes_per_shard = (total_size + num_shards - 1) // num_shards

        for i in range(num_shards):
            start = i * bytes_per_shard
            if i == num_shards - 1:
                # Last shard gets all remaining bytes
                end = total_size
            else:
                end = start + bytes_per_shard

            shard_data = buffer[start:end]
            filename = f"group1-shard{i+1}of{num_shards}.bin"
            filepath = os.path.join(output_dir, filename)

            with open(filepath, "wb") as f:
                f.write(shard_data)

        return num_shards

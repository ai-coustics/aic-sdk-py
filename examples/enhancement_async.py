# /// script
# requires-python = ">=3.14"
# dependencies = [
#     "aic-sdk",
# ]
# ///
# To run with a local build instead: uv run --with "aic-sdk @ ." examples/enhancement_async.py
"""Asynchronous speech enhancement example using aic-sdk."""

import asyncio
import os
from pathlib import Path

import numpy as np

import aic_sdk as aic


async def main():
    print(f"ai-coustics SDK version: {aic.get_sdk_version()}")
    print(f"Compatible model version: {aic.get_compatible_model_version()}")

    # Get license key from environment
    license_key = os.environ["AIC_SDK_LICENSE"]

    # Download and load model asynchronously
    print("\nDownloading and loading model...")

    # Download the model asynchronously (using pathlib.Path for the download directory)
    model_path = await aic.Model.download_async(
        "rook-ms-s-48khz", Path.cwd() / "models"
    )
    print(f"  Model downloaded to: {model_path}")

    # Load the model
    model = aic.Model.from_file(model_path)
    print("  Model loaded successfully")
    print(f"  Model ID: {model.get_id()}")
    print(f"  Model optimal sample rate: {model.get_optimal_sample_rate()} Hz")
    print(f"  Model optimal block size: {model.get_optimal_block_size(48000)}")

    # Create optimal configuration
    config = aic.AudioConfig.optimal(model)
    print(f"\nOptimal configuration: {config}")

    # Create and initialize the enhancer
    enhancer = aic.Enhancer(model, license_key, config)
    print(f"\nEnhancer created and initialized: {config}")

    # Create enhancer context
    enhancer_context = enhancer.get_context()
    print(f"  Audio delay: {enhancer_context.get_audio_delay()} samples")

    # Process mono audio
    audio_block = np.zeros(config.block_size, dtype=np.float32)
    audio_block[:100] = 0.5

    print("\nBefore processing:")
    print(f"  First 5: {audio_block[:5]}")

    # Process asynchronously
    audio_processed = await asyncio.to_thread(enhancer.process, audio_block)

    print("\nAfter processing:")
    print(f"  First 5: {audio_processed[:5]}")

    # Blocks from one stream must be processed sequentially.
    print("\nProcessing 4 mono blocks in order...")
    blocks = [np.random.randn(config.block_size).astype(np.float32) for _ in range(4)]
    results = [await asyncio.to_thread(enhancer.process, block) for block in blocks]
    print(f"  Processed {len(results)} blocks")
    print(f"  Each result shape: {results[0].shape}")

    # Test parameter adjustment
    print("\nAdjusting parameters...")
    enhancer_context.set_parameter(aic.EnhancerParameter.EnhancementLevel, 0.8)
    level = enhancer_context.get_parameter(aic.EnhancerParameter.EnhancementLevel)
    print(f"  Enhancement level set to: {level:.2f}")

    # Reset enhancer state
    print("\nReset enhancer context...")
    enhancer_context.reset()
    print("  Enhancer state reset")

    # End the telemetry session explicitly instead of waiting for the enhancer to be collected
    print("\nTerminate telemetry session...")
    await asyncio.to_thread(enhancer.terminate_session)
    print("  Enhancer telemetry session terminated")

    # Voice activity detection uses a separate Vad; see examples/vad.py.


if __name__ == "__main__":
    asyncio.run(main())

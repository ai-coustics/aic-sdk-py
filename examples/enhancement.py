# /// script
# requires-python = ">=3.14"
# dependencies = [
#     "aic-sdk",
# ]
# ///
# To run with a local build instead: uv run --with "aic-sdk @ ." examples/enhancement.py
"""Synchronous speech enhancement example using aic-sdk."""

import os
from pathlib import Path

import numpy as np

import aic_sdk as aic


def main():
    # Print SDK version
    print(f"ai-coustics SDK version: {aic.get_sdk_version()}")
    print(f"Compatible model version: {aic.get_compatible_model_version()}")

    # Get license key from environment
    license_key = os.environ["AIC_SDK_LICENSE"]

    # Download and load a model from the CDN
    print("\nDownload model from CDN")

    # Download the model (using pathlib.Path for the download directory)
    model_path = aic.Model.download("rook-ms-s-48khz", Path.cwd() / "models")
    print(f"  Model downloaded to: {model_path}")

    # Load the downloaded model
    model = aic.Model.from_file(model_path)
    print("  Model loaded successfully")
    print(f"  Model ID: {model.get_id()}")
    print(f"  Model optimal sample rate: {model.get_optimal_sample_rate()} Hz")
    print(f"  Model optimal block size: {model.get_optimal_block_size(48000)}")

    # Create an optimal config from the model
    print("\nCreate optimal config from model")
    config = aic.AudioConfig.optimal(model)
    print(f"  Optimal config: {config}")

    # Create and initialize enhancer in one step
    print("\nCreate and initialize enhancer")
    enhancer = aic.Enhancer(model, license_key, config)
    print(f"  Enhancer created and initialized with: {config}")

    # Create enhancer context
    print("\nCreate enhancer context")
    enhancer_context = enhancer.get_context()
    print(f"  Audio delay: {enhancer_context.get_audio_delay()} samples")

    # Process audio
    print("\nProcess audio block (mono)")
    # Create a 1D array of mono samples
    audio_block = np.zeros(config.block_size, dtype=np.float32)
    # Fill with some test data
    audio_block[:100] = 0.5

    print(f"  Before processing - first 5: {audio_block[:5]}")
    audio_processed = enhancer.process(audio_block)
    print(f"  After processing - first 5: {audio_processed[:5]}")

    # Adjust enhancement parameters
    print("\nAdjust enhancement parameters")
    print(
        f"  Current enhancement level: {enhancer_context.get_parameter(aic.EnhancerParameter.EnhancementLevel)}"
    )

    enhancer_context.set_parameter(aic.EnhancerParameter.EnhancementLevel, 0.8)
    print(
        f"  New enhancement level: {enhancer_context.get_parameter(aic.EnhancerParameter.EnhancementLevel)}"
    )

    # Reset enhancer state
    print("\nReset enhancer context")
    enhancer_context.reset()
    print("  Enhancer state reset")

    # End the telemetry session explicitly instead of waiting for the enhancer to be garbage-collected
    print("\nTerminate telemetry session")
    enhancer.terminate_session()
    print("  Enhancer telemetry session terminated")

    # Voice activity detection uses a separate Vad; see examples/vad.py.


if __name__ == "__main__":
    main()

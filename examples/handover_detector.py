"""Detect handovers in a mono audio file using a local handover model.

Run with: uv run --with 'aic-sdk @ .' examples/handover_detector.py MODEL AUDIO
"""

# /// script
# requires-python = ">=3.10"
# dependencies = ["aic-sdk", "numpy", "soundfile"]
# ///

import argparse
import os

import numpy as np
import soundfile as sf

from aic_sdk import AudioConfig, Model
from aic_sdk.experimental import HandoverDetector, HandoverDetectorParameter


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", help="Path to a handover .aicmodel file")
    parser.add_argument("audio", help="Path to a mono audio file")
    parser.add_argument(
        "--threshold", type=float, help="Detection threshold (0.0 to 1.0)"
    )
    args = parser.parse_args()

    audio, sample_rate = sf.read(args.audio, dtype="float32")
    if audio.ndim != 1:
        parser.error("audio must be mono")

    model = Model.from_file(args.model)
    config = AudioConfig.optimal(model, sample_rate=sample_rate)
    detector = HandoverDetector(model, os.environ["AIC_SDK_LICENSE"], config)
    context = detector.get_context()

    if args.threshold is not None:
        context.set_parameter(HandoverDetectorParameter.Threshold, args.threshold)

    for start in range(0, len(audio), config.block_size):
        block = audio[start : start + config.block_size]

        if len(block) < config.block_size:
            block = np.pad(block, (0, config.block_size - len(block)))

        detector.process(block)
        if context.is_handover_detected():
            print(
                f"Handover in block starting at {start / sample_rate:.3f}s "
                f"(latest frame probability: {context.raw_handover_probability():.3f})"
            )

    context.reset()  # Start a new independent stream without carrying over state.
    detector.terminate_session()


if __name__ == "__main__":
    main()

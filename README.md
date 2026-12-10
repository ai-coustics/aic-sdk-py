# aic-sdk - Python Bindings for ai-coustics SDK

Python wrapper for the ai-coustics audio enhancement, voice activity detection, and analysis SDK.

For comprehensive documentation, visit [docs.ai-coustics.com](https://docs.ai-coustics.com).

> [!NOTE]
> This SDK requires a license key. Generate your key at [developers.ai-coustics.com](https://developers.ai-coustics.com).

## Installation

```bash
pip install aic-sdk
```

Wheels are published for Linux (glibc and musl), macOS, and Windows, on `x86_64` and `aarch64`.

The experimental `BatchEnhancer` can run on an NVIDIA GPU on glibc-based Linux; the musl wheels, for distributions such as Alpine, have no CUDA support. It needs cuBLAS and cuDNN, which the `cuda` extra installs from NVIDIA's pip packages, the same ones PyTorch uses:

```bash
pip install "aic-sdk[cuda]"
```

## Quick Start

```python
import aic_sdk as aic
import numpy as np
import os

# Get your license key from the environment variable
license_key = os.environ["AIC_SDK_LICENSE"]

# Download and load a model (or download manually at https://artifacts.ai-coustics.io/)
model_path = aic.Model.download("quail-vf-2.3-l-16khz", "./models")
model = aic.Model.from_file(model_path)

# Get optimal configuration
config = aic.AudioConfig.optimal(model)

# Create and initialize enhancer in one step
enhancer = aic.Enhancer(model, license_key, config)

# Process audio (1D mono NumPy array)
audio_block = np.zeros(config.block_size, dtype=np.float32)
processed = enhancer.process(audio_block)
```

## Usage

### SDK Information

```python
# Get SDK version
print(f"SDK version: {aic.get_sdk_version()}")

# Get compatible model version
print(f"Compatible model version: {aic.get_compatible_model_version()}")
```

### Loading Models

Download models and find available IDs at [artifacts.ai-coustics.io](https://artifacts.ai-coustics.io/).

#### From File
```python
model = aic.Model.from_file("path/to/model.aicmodel")
```

#### Download from CDN (Sync)
```python
model_path = aic.Model.download("quail-vf-2.3-l-16khz", "./models")
model = aic.Model.from_file(model_path)
```

#### Download from CDN (Async)
```python
model_path = await aic.Model.download_async("quail-vf-2.3-l-16khz", "./models")
model = aic.Model.from_file(model_path)
```

### Model Information

```python
# Get model ID
model_id = model.get_id()

# Get optimal sample rate for the model
optimal_rate = model.get_optimal_sample_rate()

# Get optimal block size for a specific sample rate
optimal_block_size = model.get_optimal_block_size(48000)
```

### Configuring the Enhancer

```python
# Get optimal configuration for the model
config = aic.AudioConfig.optimal(model, variable_block_size=False)
print(config) # AudioConfig(sample_rate=48000, block_size=480, variable_block_size=False)

# Or create from scratch
config = aic.AudioConfig(
    sample_rate=48000,
    block_size=480,
    variable_block_size=False,  # when True, calls may be shorter than block_size
)

# Option 1: Create and initialize in one step
enhancer = aic.Enhancer(model, license_key, config)

# Option 2: Create first, then initialize separately
enhancer = aic.Enhancer(model, license_key)
enhancer.initialize(config)
```

### OpenTelemetry Configuration

Pass an `OtelConfig` through the `otel_config` constructor argument to override
per-instance telemetry settings, independently of the `AIC_SDK_OTEL_ENABLE` environment variable:

```python
# Disable telemetry for this enhancer
enhancer = aic.Enhancer(model, license_key, otel_config=aic.OtelConfig(enable=False))

# Enable with a session ID and custom export interval
enhancer = aic.Enhancer(
    model,
    license_key,
    otel_config=aic.OtelConfig(
        enable=True, session_id="my-session", export_interval_ms=5_000
    ),
)
```

The same `otel_config` parameter is available on `Vad` and the experimental
`HandoverDetector`. The experimental `BatchEnhancer` accepts it but currently ignores it.

### Processing Audio

```python
# Synchronous processing
import numpy as np

# Create audio block (1D mono NumPy array)
audio = np.zeros(config.block_size, dtype=np.float32)

# Process
processed = enhancer.process(audio)
```

### Ending a Session

Telemetry sessions end automatically when their object is destroyed. To end one at a specific
lifecycle event, call `enhancer.terminate_session()`, `vad.terminate_session()`, or
`analyzer.terminate_session()`. In async code, offload this call with
`await asyncio.to_thread(enhancer.terminate_session)`.
After explicit termination, that object cannot process or analyze more audio.

### Enhancer Context

The enhancer context provides thread-safe access to enhancer parameters and state. You can create
multiple contexts and use them from any thread for concurrent parameter updates.

```python
# Get enhancer context
enhancer_context = enhancer.get_context()

# Get the delay applied to the audio in samples
delay = enhancer_context.get_audio_delay()

# Reset enhancer state (clears internal buffers)
enhancer_context.reset()

# Set enhancement parameters
enhancer_context.set_parameter(aic.EnhancerParameter.EnhancementLevel, 0.8)
enhancer_context.set_parameter(aic.EnhancerParameter.Bypass, 0.0)

# Get parameter values
level = enhancer_context.get_parameter(aic.EnhancerParameter.EnhancementLevel)
print(f"Enhancement level: {level}")
```

### Async Processing

Use Python's `asyncio.to_thread()` with the synchronous `Enhancer` and `Vad` APIs.
Their processing methods release the GIL while running inference.

```python
import asyncio
import numpy as np
import aic_sdk as aic


async def process_audio():
    model_path = await aic.Model.download_async("quail-vf-2.3-l-16khz", "./models")
    model = aic.Model.from_file(model_path)
    config = aic.AudioConfig.optimal(model)
    enhancer = aic.Enhancer(model, "your-license-key", config)

    # Keep blocks from each stream in order, with one outstanding call per instance.
    blocks = [np.zeros(config.block_size, dtype=np.float32) for _ in range(4)]
    results = []
    for block in blocks:
        results.append(await asyncio.to_thread(enhancer.process, block))
    await asyncio.to_thread(enhancer.terminate_session)
    return results


asyncio.run(process_audio())
```

To use an application-owned `ThreadPoolExecutor`, call
`await asyncio.get_running_loop().run_in_executor(pool, enhancer.process, block)`.
The application controls pool size, queueing, and shutdown. Process separate instances
concurrently; do not submit overlapping calls on the same instance.

Cancelling an await does not stop a running worker call or roll back processor state.
Track completion before using that instance again (including reinitialization or session
termination), and do not modify or reuse the input buffer until the worker has finished.
An async lock around the await alone does not ensure this: cancellation can release that
lock while the worker is still running.

### Handover detection (experimental)

Use a handover model with `aic_sdk.experimental.HandoverDetector`:

```python
from aic_sdk.experimental import HandoverDetector, HandoverDetectorParameter

model = aic.Model.from_file("/path/to/handover_model.aicmodel")
config = aic.AudioConfig.optimal(model)
detector = HandoverDetector(model, license_key, config)
context = detector.get_context()
context.set_parameter(HandoverDetectorParameter.Threshold, 0.85)

audio = np.zeros(config.block_size, dtype=np.float32)
detector.process(audio)  # Leaves the audio unchanged and returns None.
print(context.is_handover_detected(), context.raw_handover_probability())
context.reset()  # Clears predictions and stream state; retains the threshold.
```

A handover is emitted once after consecutive frames meet the threshold for the
model's minimum detection duration. A sustained run does not emit another event
until a frame no longer meets the threshold. `is_handover_detected()` reports and
atomically consumes pending detections. Events remain pending across processing
calls until read or reset; multiple events before a read produce one `True` result.
Reading through any context consumes the pending detection for all contexts sharing
that detector. Calls completing no model frames preserve pending detections and
the latest raw probability.

`get_prediction_delay()` reports signal processing delay in samples, excluding
the minimum detection duration. Contexts can be used from another thread and may
outlive the detector, but stop receiving predictions once it is destroyed.
These APIs may change without a deprecation period. See the
[handover example](examples/handover_detector.py) for processing an audio file.

### Voice Activity Detection (VAD)

VAD uses a separate `Vad` instance and a dedicated VAD model. Enhancement models are accepted by
`Enhancer`, while VAD models such as `vad-ms-2.1-xxs-16khz` are accepted by `Vad`.

```python
vad_model_path = aic.Model.download("vad-ms-2.1-xxs-16khz", "./models")
vad_model = aic.Model.from_file(vad_model_path)
vad_config = aic.AudioConfig.optimal(vad_model)
vad = aic.Vad(vad_model, license_key, vad_config)
vad_ctx = vad.get_context()

# The context is thread-safe; multiple contexts can control the VAD from any thread.
# Sensitivity is a speech-probability threshold in the 0.0-1.0 range.
vad_ctx.set_parameter(aic.VadParameter.Sensitivity, 0.5)
vad_ctx.set_parameter(aic.VadParameter.SpeechHoldDuration, 0.05)
vad_ctx.set_parameter(aic.VadParameter.MinimumSpeechDuration, 0.0)

# Processing does not modify the audio and returns nothing; it only updates the prediction.
audio_block = np.zeros(vad_config.block_size, dtype=np.float32)
vad.process(audio_block)
print(f"Speech detected: {vad_ctx.is_speech_detected()}")
print(f"Raw probability: {vad_ctx.raw_vad_probability()}")

# How many samples the prediction lags behind the input. This delay is not applied to the
# audio, `Vad.process()` leaves the buffer untouched.
print(f"Prediction delay: {vad_ctx.get_prediction_delay()} samples")

# Clear state after a stream interruption.
vad_ctx.reset()
```

When enhancement and VAD run together, feed the VAD the original input audio, not the enhancer's
enhanced output. Run both on the same block instead of chaining them:

```python
audio_block = np.zeros(config.block_size, dtype=np.float32)

vad.process(audio_block)                   # reads the block, does not modify it
enhanced = enhancer.process(audio_block)  # enhances the same original block
```

Enhancement is designed to change the signal, so running the VAD on its output means detecting
speech in audio that no longer matches what the VAD model expects, and it stacks the enhancer's
audio delay on top of the VAD's prediction delay.

In async code, use `await asyncio.to_thread(vad.process, audio)`.
Session termination can be offloaded the same way.

### Energy-based Voice Activity Detection

An enhancer can detect speech in its enhanced signal before output mixing, without
loading a separate VAD model. Create a context before processing and read it after each block:

```python
enhancer = aic.Enhancer(model, license_key, config)
vad_ctx = enhancer.get_energy_vad_context()

# The energy VAD uses 1.0-15.0; higher values detect quieter speech.
vad_ctx.set_parameter(aic.VadParameter.Sensitivity, 6.0)

enhanced = enhancer.process(audio_block)
print(f"Speech detected: {vad_ctx.is_speech_detected()}")

print(f"Prediction delay: {vad_ctx.get_prediction_delay()} samples")

# Clear the prediction after a stream interruption.
vad_ctx.reset()
```

Contexts from one enhancer share a detector and can be used from any thread. They remain usable
after the enhancer is destroyed, but receive no more audio. Creating a context keeps inference
active even when processing is bypassed or the enhancement level is zero. Its prediction delay
matches `enhancer.get_context().get_audio_delay()`.

Use `Vad` with a dedicated VAD model when you want a speech probability (`raw_vad_probability()`)
or detection that does not depend on an enhancement model.

### Audio Analysis

The analysis API runs the *Tyto* analysis model to score audio quality, predicting the likelihood
of failure of downstream models (speech-to-text, VAD, turn-taking, speech-to-speech). Each
`AnalysisResult` exposes seven scores in the `0.0`–`1.0` range (lower is less problematic, except
`speaker_loudness`): `risk_score`, `speaker_reverb`, `speaker_loudness`, `interfering_speech`,
`noise`, `codec_degradation`, and `packet_loss`.

#### Whole-file analysis

`FileAnalyzer` analyzes a mono buffer that is already loaded in memory, returning one result per
five-second window:

```python
import numpy as np
import aic_sdk as aic

# Use an analysis model (Tyto), not an enhancement model.
model = aic.Model.from_file(aic.Model.download("tyto-1.2-l-16khz", "./models"))
analyzer = aic.FileAnalyzer(model, license_key)

# audio: 1D mono float32 NumPy array
sample_rate = 16000
results = analyzer.analyze(audio, sample_rate)  # optional: step_samples=sample_rate * 5
for result in results:
    print(f"Risk score: {result.risk_score}")
```

#### Streaming analysis

For streaming use, `analyzer_pair()` returns a `Collector` that buffers audio and an
`Analyzer` that runs the model off the audio thread. Python calls may allocate memory or
wait for the GIL and are not guaranteed to be real-time safe:

```python
collector, analyzer = aic.analyzer_pair(model, license_key)

config = aic.AudioConfig.optimal(model)
collector.initialize(config)

# Buffer audio (1D mono NumPy array) as it arrives.
collector.buffer(np.zeros(config.block_size, dtype=np.float32))

# Run the analysis off the audio thread.
result = analyzer.analyze_buffered()
print(f"Risk score: {result.risk_score}")

# End the analyzer telemetry session early when no more analysis is needed.
analyzer.terminate_session()
```

### Error Handling

The SDK provides specific exception types for different error conditions. All exceptions include a `message` attribute with details about the error.

#### Catching Specific Errors

```python
import aic_sdk as aic

try:
    enhancer = aic.Enhancer(model, license_key, config)
except aic.LicenseFormatInvalidError as e:
    print(f"Invalid license format: {e.message}")
except aic.LicenseExpiredError as e:
    print(f"License expired: {e.message}")
except aic.ModelInvalidError as e:
    print(f"Invalid model: {e.message}")
```

#### Catching Multiple Error Types

```python
try:
    enhancer = aic.Enhancer(model, license_key, config)
except (aic.LicenseFormatInvalidError, aic.LicenseExpiredError) as e:
    print(f"License error: {e.message}")
except (aic.ModelInvalidError, aic.ModelVersionUnsupportedError) as e:
    print(f"Model error: {e.message}")
```

For a complete list of all available exception types and their descriptions, see the [type stubs file](python/aic_sdk/__init__.pyi).

## Examples

See [`enhancement.py`](examples/enhancement.py) or [`enhancement_async.py`](examples/enhancement_async.py) for complete synchronous and asynchronous speech enhancement examples.

For a complete file enhancement example with parallel processing, see [`enhance_files.py`](examples/enhance_files.py).

For a voice-activity-detection example using a dedicated VAD model, see [`vad.py`](examples/vad.py).

For energy-based VAD, see [`energy_vad.py`](examples/energy_vad.py).

For an audio-analysis example that scores an audio file with the *Tyto* model, see [`analyze_file.py`](examples/analyze_file.py).

For a benchmarking example that tests how many concurrent processing sessions your CPU can support, see [`benchmark.py`](examples/benchmark.py).

## Documentation

- **Full Documentation**: [docs.ai-coustics.com](https://docs.ai-coustics.com)
- **Python API Reference**: See the [type stubs](python/aic_sdk/__init__.pyi) for detailed type information
- **Available Models**: [artifacts.ai-coustics.io](https://artifacts.ai-coustics.io)

## License

This Python wrapper is distributed under the Apache 2.0 license. The core C SDK is distributed under the proprietary AIC-SDK license.

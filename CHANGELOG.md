# Changelog

All notable changes to this project will be documented in this file.

The format is inspired by Keep a Changelog, and this project adheres to semantic versioning for the Python package. The native SDK binaries are versioned independently.

## 4.0.0

Update to core library version 0.27.0.

### Breaking Changes

#### Processor renamed to enhancer

Every class named "processor" is now named "enhancer", and `ProcessorConfig` is now `AudioConfig`.
Methods and behavior are unchanged. The old names are no longer available.

##### What changed

| Before (3.4.0) | Now |
| --- | --- |
| `Processor` | `Enhancer` |
| `ProcessorContext` | `EnhancerContext` |
| `ProcessorParameter` | `EnhancerParameter` |
| `ProcessorConfig` | `AudioConfig` |
| `ProcessorAsync`, `VadAsync` | Removed, see below |

`AudioConfig.optimal(model)` returns the model's recommended settings for enhancement, VAD, or
audio analysis.

##### Before

```python
config = aic.ProcessorConfig.optimal(model)
processor = aic.Processor(model, license_key, config)
processor.get_context().set_parameter(aic.ProcessorParameter.EnhancementLevel, 0.8)
enhanced = processor.process(audio_block)
```

##### After

```python
config = aic.AudioConfig.optimal(model)
enhancer = aic.Enhancer(model, license_key, config)
enhancer.get_context().set_parameter(aic.EnhancerParameter.EnhancementLevel, 0.8)
enhanced = enhancer.process(audio_block)
```

#### Async wrappers removed

`ProcessorAsync` and `VadAsync` have been removed. Use `asyncio.to_thread()` or your own thread
pool with the synchronous `Enhancer` and `Vad` methods.

#### New model file version

This release requires model file version 9.
Re-download your models so the SDK does not reject them with `ModelVersionUnsupportedError`.
See the [compatibility matrix](https://docs.ai-coustics.com/reference/sdk/compatibility-matrix).

### New Features

The following APIs are experimental. They live in `aic_sdk.experimental` and may change or be removed.

- `BatchEnhancer` and `BatchEnhancerStream` batch audio from multiple streams through a shared
  enhancement model. `Backend.Cpu` runs the model on the CPU. `Backend.Cuda` runs it on an NVIDIA
  GPU and is available on glibc-based Linux only; elsewhere creating the enhancer raises
  `BackendUnsupportedError`. Install `aic-sdk[cuda]` to get the CUDA dependencies; the GPU needs
  a CUDA 13.0 or newer driver (R580+). `BatchEnhancerStream.process()` blocks until the model has
  run on the block; `BatchEnhancerStream.process_async()` returns an `asyncio` future instead.
- `HandoverDetector` predicts conversational turn handovers from streaming audio.

### Bug Fixes

- Fixed a race where `Analyzer.reset()` could be missed if the paired `Collector`
  was still handling a previous reset.

## 3.4.0 - 2026-11-05

Update to core library version 0.26.0.

### Breaking Changes

#### New model file version

This release requires model file version 8.
Re-download your models so the SDK does not reject them with `ModelVersionUnsupportedError`.
See the [compatibility matrix](https://docs.ai-coustics.com/reference/sdk/compatibility-matrix).

### New Features

- Quail Voice Focus 2.2 has been replaced by version 2.3, with model key `quail-vf-2.3-l-16khz` and `quail-vf-2.3-s-16khz`.
  Quail Voice Focus 2.2 (`quail-vf-2.2-l-16khz`/`quail-vf-2.2-s-16khz`) is not loadable by this SDK version any more.

- VAD Voice Focus 2.0 has been replaced by version 2.1, with model key `vad-vf-2.1-s-16khz`.
  VAD Voice Focus 2.0 (`vad-vf-2.0-s-16khz`) is not loadable by this SDK version any more.

- Tyto 1.1 has been replaced by version 1.2, with key `tyto-1.2-l-16khz`.
  Tyto 1.1 (`tyto-1.1-l-16khz`) is not loadable by this SDK version any more.

### Improvements

- The SDK now supports loading models with half-precision parameters (`f16`),
  improving inference speed on memory-bound models without sacrificing model performance.

## 3.3.2 - 2026-10-26

Update to core library version 0.25.2.

### Security

- Updated the `aic-sdk` crate to 0.25.2 and TLS certificate dependencies to address the recently publicly disclosed [eMudhra intermediate CA certificate vulnerability](https://blog.google/security/protecting-chrome-and-android-users-from-compromised-emudhra-intermediate-ca-certificates/).

## 3.3.1 - 2026-10-14

Update to core library version 0.25.1.

### Improvements

- Improved the robustness of `AnalysisResult.interfering_speech` in Tyto 1.1.

### Bug Fixes

- Fixed a click and brief drop in audio volume with Quail Voice Focus models when speech is first detected after processing starts or the processor is reset.
- Quail Voice Focus models now apply the requested enhancement level (`ProcessorParameter.EnhancementLevel`) even before speech is first detected. Previously, all nonzero enhancement levels produced the same audio during this initial period.
- Fixed `Processor.terminate_session()`, `Vad.terminate_session()` and `Analyzer.terminate_session()`,
  as well as `ProcessorAsync.terminate_session_async()` and `VadAsync.terminate_session_async()`,
  blocking until sessions created after the call ended. Terminating the last session now waits only for the final usage reports of sessions that were already terminated.

## 3.3.0 - 2026-09-29

Update to core library version 0.25.0.

### Changed

The following methods now use infallible native APIs. Their Python signatures and return values
are unchanged, but they no longer raise SDK errors:

- `ProcessorContext.reset()`, `VadContext.reset()` and `Analyzer.reset()`
- `ProcessorContext.get_parameter()` and `VadContext.get_parameter()`
- `Processor.terminate_session()`, `Vad.terminate_session()` and `Analyzer.terminate_session()`,
  as well as `ProcessorAsync.terminate_session_async()` and `VadAsync.terminate_session_async()`

### New Features

#### Energy-based voice activity detection

`Processor.get_energy_vad_context()` and `ProcessorAsync.get_energy_vad_context()` return an
`EnergyVadContext` that detects speech in the enhanced signal before output mixing. It uses the
processor's enhancement model, with no separate VAD model.

```python
processor = aic.Processor(model, license_key, config)
vad_ctx = processor.get_energy_vad_context()
vad_ctx.set_parameter(aic.VadParameter.Sensitivity, 6.0)

enhanced = processor.process(audio_block)
print(vad_ctx.is_speech_detected())
```

The context supports parameter control, delay queries, and reset. It can be used from any thread
and remains usable after the processor is destroyed, though it receives no more audio. Creating one
keeps inference active when the processor is bypassed or its enhancement level is zero.

For this context, `VadParameter.Sensitivity` ranges from `1.0` to `15.0`; higher values detect
quieter speech. Dedicated VAD models use a `0.0`-`1.0` probability threshold.

See [`energy_vad.py`](examples/energy_vad.py) for a complete example.

#### musllinux wheels

Linux wheels are now published for musl as well as glibc, for `x86_64` and `aarch64`. Alpine and
other musl distributions install the SDK with `pip install aic-sdk` instead of building it from
the sdist.

### Bug Fixes

- `experimental.audio.output_clipping_samples` now counts clipping in the final mixed output.

## 3.2.0 - 2026-09-07

Update to core library version 0.24.0.

### New Features

#### SDK-internal error reporting

The SDK reports its own backend failures to ai-coustics error tracking. Covered are failed session
activations, failed usage reports, and bearer token refreshes rejected by
`ProcessorContext.update_bearer_token()`, `VadContext.update_bearer_token()` and `Analyzer.update_bearer_token()`.

A report contains the error class and message, the SDK version and wrapper, the model ID, the
operating system, the CPU architecture, and the account the license was issued to. It contains no
audio, no license key and no bearer token.

Disable reporting with `DO_NOT_TRACK=1`. The variable is read once per process.
Licenses with an offline entitlement never report.

## 3.1.1 - 2026-09-07

Update to core library version 0.23.1.

### New Features

#### Model downloads reuse the manifest

`Model.download()` no longer fetches the artifact manifest on every call.
A cached manifest is now stored next to the models `.manifest-cache.json` and serves every model until the validity window returned by the artifact server expires.

Manifest requests now give up after 30 seconds. They previously had no timeout and could hang for
as long as the operating system kept retrying the connection.

## 3.1.0 - 2026-08-10

Update to core library version 0.23.0.

### Breaking Changes

#### New model file version

This release requires model file version 7. Re-download your models, or the SDK will reject them
with `ModelVersionUnsupportedError`.

#### Tyto 1.0 has been replaced by Tyto 1.1

The analysis model is now Tyto 1.1, `tyto-1.1-l-16khz`. Tyto 1.0 (`tyto-l-16khz`) can no longer be
loaded by this SDK version.

#### `AnalysisResult` fields changed

`AnalysisResult` gained a field and lost one:

- Added: `codec_degradation`, a measure of artifacts introduced by lossy speech codecs, e.g. from a
  low bitrate or a narrowband codec.
- Removed: `media_speech`.

### Bug Fixes

- `Analyzer.analyze_buffered()` no longer crashes when OpenTelemetry reporting is enabled.

## 3.0.0 - 2026-08-06

Update to core library version 0.22.0.

This release contains two breaking changes that affect every integration:

- **All audio APIs are mono only.** The multi-channel process/buffer methods are gone.
- **The VAD is its own class.** VAD runs on dedicated VAD models through `Vad` (and `VadAsync`), and
  can no longer be derived from a processor.

Both migrations are covered step by step below.

### Breaking Changes

#### Multi-channel support removed

The processor and the analyzer's collector now operate on mono audio only.

All models process mono inputs. Previously the processor mixed all input channels down to mono
internally, which could lead to surprising results. To prevent misunderstandings, all APIs now take
exclusively mono inputs.

To process multi-channel audio, downmix to mono before calling `Processor.process()`, or create a
separate processor instance per channel.

##### What changed

| Before (2.5.0) | Now |
| --- | --- |
| `ProcessorConfig(sample_rate, num_channels, num_frames, allow_variable_frames)` | `ProcessorConfig(sample_rate, block_size, variable_block_size)` |
| `ProcessorConfig.optimal(model, sample_rate, num_channels, num_frames, allow_variable_frames)` | `ProcessorConfig.optimal(model, sample_rate, block_size, variable_block_size)` |
| `Processor.process(audio)` / `ProcessorAsync.process_async(audio)` with a 2D `(num_channels, num_frames)` array | the same methods with a 1D array of mono samples |
| `Collector.buffer(audio)` with a 2D `(num_channels, num_frames)` array | `Collector.buffer(audio)` with a 1D array of mono samples |
| `Model.get_optimal_num_frames(sample_rate)` | `Model.get_optimal_block_size(sample_rate)` |

Naming also became consistent: the configured block length is `block_size` on `ProcessorConfig`, the
per-call buffer is a 1D `float32` NumPy array of that length on `Processor.process()` and
`Collector.buffer()`, and the `allow_variable_frames` flag is now `variable_block_size`.
`ProcessorConfig.num_channels` is gone from the property, the constructor and
`ProcessorConfig.optimal()`.

##### Before

```python
config = aic.ProcessorConfig.optimal(model, num_channels=2)

# Stereo in, stereo out. The SDK mixed both channels down to mono internally.
processor = aic.Processor(model, license_key, config)

audio = np.zeros((config.num_channels, config.num_frames), dtype=np.float32)
processed = processor.process(audio)
```

##### After

```python
config = aic.ProcessorConfig.optimal(model)

processor = aic.Processor(model, license_key, config)

# Downmix to mono yourself, then process a single 1D buffer.
mono = stereo.mean(axis=0, dtype=np.float32)  # stereo: (2, block_size) float32

processed = processor.process(mono)
```

If you need per-channel output instead of a downmix, create one processor per channel and call
`Processor.process()` once per channel with that channel's buffer.

The same applies to the analyzer: downmix multichannel audio before calling `Collector.buffer()`, or
create a separate collector/analyzer pair per channel.

The OpenTelemetry `audio.channels` metric has been kept for backwards compatibility, but it now
always reports exactly one channel.

#### VAD moved into its own class, energy-based VAD removed

Voice activity detection is no longer a side effect of enhancement. It is now a first-class type,
`Vad` (plus `VadAsync`), that runs a dedicated VAD model such as `vad-2.1-xxs-16khz`.

Energy-based VADs, which inferred speech activity from the output level of an enhancement model,
have been removed. They were an approximation and their accuracy depended on the enhancement model
in use. A dedicated VAD model is trained for the task and is considerably more accurate.

##### What changed

| Before (2.5.0) | Now |
| --- | --- |
| VAD came from a processor: `processor.get_vad_context()` | VAD is standalone: `aic.Vad(model, license_key, config)` → `vad.process(audio)`, then `vad.get_context()` |
| Any enhancement model provided a VAD (energy-based), VAD models were also loaded into a `Processor` | Only dedicated VAD models are accepted by `Vad` and `VadAsync`; `Processor` and `ProcessorAsync` accept only enhancement and bypass models. Every other model type raises `ModelTypeUnsupportedError` |
| VAD advanced whenever the processor processed audio | VAD advances on `Vad.process()`, independently of any processor |
| `VadParameter.Sensitivity` ranged 0.0 - 1.0 on VAD models and 1.0 - 15.0 on energy-based VADs | `VadParameter.Sensitivity` is always a probability threshold, 0.0 - 1.0 |
| `ProcessorContext.reset()` also cleared VAD state | `ProcessorContext.reset()` resets the processor only, `VadContext.reset()` resets the VAD |
| `Processor.get_processor_context()` / `ProcessorAsync.get_processor_context()` | `Processor.get_context()` / `ProcessorAsync.get_context()` |

##### Before

```python
# One model, one processor: enhancement and VAD were coupled.
processor = aic.Processor(enhancement_model, license_key, config)

vad_ctx = processor.get_vad_context()
vad_ctx.set_parameter(aic.VadParameter.Sensitivity, 5.0)  # energy threshold

# The VAD updated as a side effect of enhancement.
processed = processor.process(audio)

print(f"Speech detected: {vad_ctx.is_speech_detected()}")
```

##### After

```python
# Load a dedicated VAD model and create a Vad from it.
vad_model = aic.Model.from_file(aic.Model.download("vad-2.1-xxs-16khz", Path("./models")))
vad_config = aic.ProcessorConfig.optimal(vad_model)

# Raises ModelTypeUnsupportedError if the model is not a VAD model.
vad = aic.Vad(vad_model, license_key, vad_config)

vad_ctx = vad.get_context()
vad_ctx.set_parameter(aic.VadParameter.Sensitivity, 0.8)  # probability

# The VAD is driven explicitly and does not modify the audio.
vad.process(audio)

print(f"Speech detected: {vad_ctx.is_speech_detected()}")
```

##### Run the VAD on the original audio

If you use enhancement and VAD together, **feed the VAD the original input audio, not the
processor's enhanced output.** Run the two objects side by side on the same mono block rather than
chaining them:

```python
# Recommended: both objects see the same original input block.
vad.process(audio)                   # reads the block, does not modify it
enhanced = processor.process(audio)  # enhances the same original block
```

`Vad.process()` leaves its input array untouched and returns nothing, so calling it on the same
buffer before `Processor.process()` is all it takes to keep the VAD on the unprocessed signal.

Enhancement is designed to change the signal, so running the VAD on its output means detecting
speech in audio that no longer matches what the VAD model expects. It also stacks the processor's
delay on top of the VAD's own prediction delay, which makes speech decisions harder to align.

##### Delay queries renamed

There is no single "output delay" any more. The processor delays audio, the VAD does not, so the two
queries are now named after what they actually report:

| Before (2.5.0) | Now | What it means |
| --- | --- | --- |
| `ProcessorContext.get_output_delay()` | `ProcessorContext.get_audio_delay()` | An **audio** delay. The enhanced samples leave `Processor.process()` that many samples behind their input. |
| No VAD-specific query. The VAD was driven by a processor, so its prediction delay was the processor's `ProcessorContext.get_output_delay()`. | `VadContext.get_prediction_delay()` | A **prediction** delay. It is *not* applied to the audio, `Vad.process()` leaves the buffer untouched. It tells you how far behind its own input the published prediction is, so you can line speech decisions up with the audio timeline. |

With both objects fed from the same input block, the two delays are independent of each other:

```python
audio_delay = proc_ctx.get_audio_delay()
prediction_delay = vad_ctx.get_prediction_delay()

# The enhanced audio lags the input by audio_delay.
# The VAD prediction lags the same input by prediction_delay.
```

`Vad` mirrors the processor's lifecycle and control surface:

- `Vad(model, license_key, config=None, otel_config=None)`, `Vad.initialize()`, `Vad.process()`
- `Vad.get_context()` for thread-safe control handles
- `VadContext.reset()`, `VadContext.get_prediction_delay()`, `VadContext.update_bearer_token()`
- `VadContext.is_speech_detected()`, `VadContext.raw_vad_probability()`,
  `VadContext.set_parameter()`, `VadContext.get_parameter()`

`VadAsync` provides the matching `initialize_async()` and `process_async()` methods.

See [`vad.py`](examples/vad.py) for a complete example.

#### Renamed error classes

Some error classes are no longer processor-specific, since they are now also raised by the VAD:

| Before (2.5.0) | Now |
| --- | --- |
| `ModelNotInitializedError` | `NotInitializedError` |
| `EnhancementNotAllowedError` | `ProcessingNotAllowedError` |
| `ModelFilePathInvalidError` | `FilePathInvalidError` |

The numeric values of the underlying error codes are unchanged, so only source-level references need
updating.

### New Features

There are new explicit session termination APIs. Use these APIs to close telemetry sessions during
lifecycle events without waiting for the corresponding SDK object to be garbage collected, which is
useful in integrations where object deallocation may be delayed. After termination the processor and
VAD may no longer process audio and the analyzer may no longer analyze buffered audio.

- `Processor.terminate_session()`
- `ProcessorAsync.terminate_session_async()`
- `Vad.terminate_session()`
- `VadAsync.terminate_session_async()`
- `Analyzer.terminate_session()`

### Bug Fixes

- Resetting VAD state through `VadContext.reset()` now immediately clears the published speech
  detection and raw VAD probability values, so `is_speech_detected()` and `raw_vad_probability()` no
  longer return stale values from the previous stream after reset.

## 2.5.0 - 2026-06-23

Update to core library version 0.21.0.

### New Features

- Added `VadContext.raw_vad_probability()`, which returns the VAD model's raw prediction
  without the SDK's post-processing (speech hold duration, sensitivity thresholding, etc.).
  This value can be used to build custom abstractions on top of the raw VAD output. When using
  an energy-based VAD, the raw prediction is `1.0` or `0.0` depending on
  `VadContext.is_speech_detected()`.

### Improvements

- Reduced the necessary output delay of the `Processor` when using `allow_variable_frames=True`.

## 2.4.0 - 2026-06-11

Update to core library version 0.20.0.

### New Features

- Added an audio-analysis API for running the *Tyto* analysis model, which scores audio quality
  to predict the likelihood of failure of downstream models (speech-to-text, VAD, turn-taking,
  speech-to-speech). Each `AnalysisResult` exposes seven scores in the `0.0`–`1.0` range:
  `risk_score`, `speaker_reverb`, `speaker_loudness`, `interfering_speech`, `media_speech`,
  `noise`, and `packet_loss`.

  For whole-buffer analysis, use `FileAnalyzer`:

  ```python
  analyzer = aic.FileAnalyzer(model, license_key)
  results = analyzer.analyze(audio, sample_rate)  # audio: 1D mono float32 NumPy array
  print(results[0].risk_score)
  ```

  For streaming or multi-channel analysis, use the lower-level `analyzer_pair()`, which returns a
  `Collector` (buffers audio, audio-thread safe) and an `Analyzer` (runs the model off the audio
  thread):

  ```python
  collector, analyzer = aic.analyzer_pair(model, license_key)
  collector.initialize(aic.ProcessorConfig.optimal(model))
  collector.buffer(audio)  # 2D (channels × frames) float32 NumPy array
  result = analyzer.analyze_buffered()
  ```

  See [`analyze_file.py`](examples/analyze_file.py) for a complete example.

## 2.3.0 - 2026-05-28

Update to core library version 0.19.0.

### New Features

- Added `OtelConfig` to control OpenTelemetry telemetry per processor. Pass it to `Processor`
  or `ProcessorAsync` to override the `AIC_SDK_OTEL_ENABLE` environment variable for a single
  instance. The `export_interval_ms` field controls how often metrics are exported (0 uses the
  SDK default of 60 000 ms).

  ```python
  processor = Processor(
      model, license_key,
      otel_config=OtelConfig(enable=True, session_id="my-session", export_interval_ms=5_000),
  )
  ```

- Added `ProcessorContext.update_bearer_token(token)` for refreshing a JWT license key without
  interrupting audio processing. Raises `TokenUnsupportedError` if either the original key or the
  new token is not a JWT; the existing token remains in use in that case.

  ```python
  ctx = processor.get_processor_context()
  ctx.update_bearer_token(renewed_jwt)
  ```

- `VadParameter.Sensitivity` is now supported on dedicated VAD models (e.g. Quail VAD), where
  the value is interpreted as a speech probability threshold in the range 0.0–1.0. Energy-based
  VADs continue to use the existing 1.0–15.0 range. The default is now model-specific.

### Breaking Changes

- Compatible model file version was bumped to 4. Models built for earlier versions are no
  longer supported.

## 2.2.1 - 2026-05-06

Update to core library version 0.17.1.

## Improvements

- Increased maximum VAD speech hold duration from 100x to 300x the model's window size.

## Bug Fixes

- Removed zero-padding when the host frame size does not match the model frame size, which caused unexpected behavior for some models.

## 2.2.0 - 2026-04-23

Update to core library version 0.17.0.

## New Features

- Added support for Quail Voice Focus 2.1 models.

## Breaking Changes

- Quail Voice Focus 2.0 is no longer supported.
- Compatible model file version was bumped to 3.

## 2.1.2 - 2026-04-16

Update to core library version 0.16.0.

## New features

This release adds an **experimental** feature to export real-time audio processing metrics via OpenTelemetry (OTel).
The new feature is currently disabled by default and available for testing on early access only.

## 2.1.1 - 2026-03-18

## Improvements

- Improved performance of telemetry when using multiple processors.

## Fixes

- The scaling factor of the STFT now changes depending on the sample rate.

## 2.1.0 - 2026-02-27

### New features

- Support for V2 model files, which includes support for the new Quail Voice Focus 2.0 model.

### Improvements

- The parameters of Quail models are no longer fixed. The enhancement level of every model can now be adjusted between 0.0 and 1.0
- setting `AIC_LIB_PATH` at compile-time will now overwrite the downloaded library when the feature `download-lib` is active

### Breaking Changes

- V1 model files are no longer supported.
- The error `ParameterFixedError` was deprecated and won't be returned anymore
- The parameter `ProcessorParameter.VoiceGain` was deprecated and does not have an effect anymore
- The parameter `VadParameter.SpeechHoldDuration` previously held detected speech for half of the specified duration. It has now been changed to better represent the intention of the developer.
- The default value for `VadParameter.SpeechHoldDuration` was changed from 50 ms to 30 ms to match the existing behavior.

### Fixes

- `VadContext.set_parameter()` no longer returns an error when trying to set a valid speech hold duration value before calling `Processor.initialize()`.

## 2.0.1 – 2026-01-23

### Important Changes

- Updated aic-sdk dependency to 0.14.0:
  - Increased the maximum speech hold duration of the VAD from 20 to 100x the model's window size.
  - Fixed an issue causing the VAD's state to be reset on every `Processor.process` and `ProcessorAsync.process_async` call.
- Optimized GitHub Actions build workflows:
  - Consolidated build matrix from 6 jobs to 3 jobs.
  - Linux: Cross-compile x86_64 and aarch64 from single `ubuntu-latest` runner using `maturin[zig]`.
  - macOS: Cross-compile x86_64 and aarch64 from single `macos-latest` runner.
  - Windows: Cross-compile x86_64 and aarch64 from single `windows-latest` runner (Python 3.10 excluded for ARM64).
  - Build all Python versions (3.10-3.14) in one step per target using `--interpreter` flag.
  - Replaced `maturin-action` with direct `uvx maturin` calls.

### Deprecated

- `ProcessorContext.parameter()` is deprecated; use `ProcessorContext.get_parameter()` instead.
- `VadContext.parameter()` is deprecated; use `VadContext.get_parameter()` instead.

## 2.0.0 – 2026-01-14

Version 2.0.0 represents a complete rewrite of the Python SDK, now built on PyO3 for a safer, faster, and more Pythonic interface. This rewrite includes a new async runtime for non-blocking audio processing, improved thread safety, and better memory management. This release comes with a number of new features and several breaking changes. Most notably, the C library no longer includes any models, which significantly reduces the library's binary size. The models are now available separately for download at https://artifacts.ai-coustics.io.

### Important Changes

- **New license keys required**: License keys previously generated in the [developer portal](https://developers.ai-coustics.io) will no longer work. New license keys must be generated.
- **Model naming changes**:
  - Quail-STT models are now called "Quail" – These models are optimized for human-to-machine enhancement (e.g., Speech-to-Text applications).
  - Quail models are now called "Sparrow" – These models are optimized for human-to-human enhancement (e.g., voice calls, conferencing).
  - This naming change clarifies the distinction between STT-focused models and human-to-human communication models.
- **Module renamed**: The Python module has been renamed from `aic` to `aic_sdk`.
- **API restructuring**: The API has been restructured to separate model data from processing instances. What was previously the `Model` class (which handled both model data and processing) has been split into:
  - `Model`: Now represents only the ML model data loaded from files or memory.
  - `Processor`: New class that performs the actual audio processing using a model.
  - `ProcessorAsync`: Async variant of `Processor` for non-blocking audio processing.
  - Multiple processors can share the same model, allowing efficient resource usage across streams.
  - To change parameters, reset the processor and get the output delay, use `ProcessorContext` obtained via `Processor.get_processor_context()`. This context can be freely moved between threads.

### New Features

- Models now load from files via `Model.from_file(path)`.
- Added `Model.download(model_id, download_dir)` and `Model.download_async()` to fetch models from the ai-coustics CDN.
- Added `Model.get_id()` to query the id of a model.
- A single `Model` instance can be shared across multiple `Processor` instances.
- Added `Processor` class so each stream can be initialized independently from a shared model while sharing weights.
- Added `ProcessorAsync` class for async audio processing with `process_async()` and `initialize_async()` methods.
- Added `ProcessorConfig` class for audio configuration with `ProcessorConfig.optimal(model)` factory method.
- Added `get_compatible_model_version()` to query the required model version for this SDK.
- Added context-based APIs for thread-safe control operations:
  - `Processor.get_processor_context()` returns a `ProcessorContext` for parameter management
  - `Processor.get_vad_context()` returns a `VadContext` for voice activity detection
- Model query methods:
  - `Model.get_optimal_sample_rate()` – gets optimal sample rate for a model
  - `Model.get_optimal_num_frames(sample_rate)` – gets optimal frame count for a model at given sample rate
- Added new exception types for model loading errors:
  - `ModelInvalidError`
  - `ModelVersionUnsupportedError`
  - `ModelFilePathInvalidError`
  - `FileSystemError`
  - `ModelDataUnalignedError`
  - `ModelDownloadError`

### Breaking Changes

- **Module renamed**: Import from `aic_sdk` instead of `aic`.
- License keys previously generated in the [developer portal](https://developers.ai-coustics.io) will no longer work. New license keys must be generated.
- Removed `AICModelType` enum; callers must supply a model file path to `Model.from_file()` instead of selecting a built-in model.
- The `Model` class no longer handles processing directly. Use `Processor(model, license_key)` instead.
- License keys are now provided to `Processor` constructor rather than `Model`.
- Renamed `AICEnhancementParameter` to `ProcessorParameter`:
  - `AICEnhancementParameter.BYPASS` → `ProcessorParameter.Bypass`
  - `AICEnhancementParameter.ENHANCEMENT_LEVEL` → `ProcessorParameter.EnhancementLevel`
  - `AICEnhancementParameter.VOICE_GAIN` → `ProcessorParameter.VoiceGain`
  - `AICEnhancementParameter.NOISE_GATE_ENABLE` → removed
- Renamed `AICVadParameter` to `VadParameter`:
  - `AICVadParameter.SPEECH_HOLD_DURATION` → `VadParameter.SpeechHoldDuration`
  - `AICVadParameter.SENSITIVITY` → `VadParameter.Sensitivity`
  - `AICVadParameter.MINIMUM_SPEECH_DURATION` → `VadParameter.MinimumSpeechDuration`
- VAD is now accessed via `VadContext` obtained from `Processor.get_vad_context()` instead of `Model.create_vad()`:
  - `VoiceActivityDetector.is_speech_detected()` → `VadContext.is_speech_detected()`
  - `VoiceActivityDetector.set_parameter()` → `VadContext.set_parameter()`
  - `VoiceActivityDetector.get_parameter()` → `VadContext.get_parameter()`
- Processor control via `ProcessorContext` obtained from `Processor.get_processor_context()`:
  - `Model.reset()` → `ProcessorContext.reset()`
  - `Model.set_parameter()` → `ProcessorContext.set_parameter()`
  - `Model.get_parameter()` → `ProcessorContext.get_parameter()`
  - `Model.get_processing_latency()` → `ProcessorContext.get_output_delay()`
- Model query methods moved from module-level functions to `Model` methods:
  - `get_optimal_sample_rate(handle)` → `Model.get_optimal_sample_rate()`
  - `get_optimal_num_frames(handle, sample_rate)` → `Model.get_optimal_num_frames(sample_rate)`

### Migration

```python
# Old (v1.x)
from aic import Model, AICModelType, AICEnhancementParameter, AICVadParameter

model = Model(AICModelType.QUAIL_L, license_key, sample_rate=48000, channels=1)
model.set_parameter(AICEnhancementParameter.ENHANCEMENT_LEVEL, 0.8)
enhanced = model.process(audio)

with model.create_vad() as vad:
    vad.set_parameter(AICVadParameter.SENSITIVITY, 5.0)
    if vad.is_speech_detected():
        print("Speech!")

# New (v2.0)
from aic_sdk import Model, Processor, ProcessorConfig, ProcessorParameter, VadParameter

model = Model.from_file("/path/to/sparrow-l-48khz.aicmodel")
# Or download: path = Model.download("sparrow-l-48khz", "/tmp/models")

processor = Processor(model, license_key)
config = ProcessorConfig.optimal(model, num_channels=1)
processor.initialize(config)

ctx = processor.get_processor_context()
ctx.set_parameter(ProcessorParameter.EnhancementLevel, 0.8)
enhanced = processor.process(audio)

vad = processor.get_vad_context()
vad.set_parameter(VadParameter.Sensitivity, 5.0)
if vad.is_speech_detected():
    print("Speech!")
```

### Fixes

- Improved thread safety.
- Fixed an issue where the allocated size for an FFT operation could be incorrect, leading to a crash.

## 1.3.0 – 2025-12-12

### Python SDK
- Integrates aic-sdk `v0.12.0`. Detailed changelog can be found [here](https://docs.ai-coustics.com/sdk/changelog).
- Added new VAD parameter `AICVadParameter.MINIMUM_SPEECH_DURATION` to control how long speech needs to be present before detection (range: 0.0 to 1.0 seconds, default: 0.0).
- Added new model types:
  - `AICModelType.QUAIL_STT_L8` - STT-optimized model for 8 kHz
  - `AICModelType.QUAIL_STT_S16` - STT-optimized model for 16 kHz (small variant)
  - `AICModelType.QUAIL_STT_S8` - STT-optimized model for 8 kHz (small variant)
  - `AICModelType.QUAIL_VF_STT_L16` - Voice Focus STT model for isolating foreground speaker
- Added `process_sequential()` function for processing sequential channel data (all samples for channel 0, then channel 1, etc.)
- `Model` class now includes `process_sequential()`, `process_sequential_async()`, and `process_sequential_submit()` methods

### Breaking Changes
- `AICVadParameter.LOOKBACK_BUFFER_SIZE` replaced by `AICVadParameter.SPEECH_HOLD_DURATION`
  - Changed from buffer count (1.0-20.0) to duration in seconds (0.0 to 20x model window length)
  - Default changed from 6.0 buffers to 0.05 seconds
  - Controls how long VAD continues detecting speech after audio no longer contains speech

### Deprecated
- `AICModelType.QUAIL_STT` renamed to `AICModelType.QUAIL_STT_L16`
  - The old name remains available as a deprecated alias with a deprecation warning
  - Update code to use `QUAIL_STT_L16` instead

### Migration
- Replace `AICModelType.QUAIL_STT` with `AICModelType.QUAIL_STT_L16`:
  ```python
  # Old (deprecated, will show warning)
  Model(AICModelType.QUAIL_STT, ...)

  # New (recommended)
  Model(AICModelType.QUAIL_STT_L16, ...)
  ```
- Replace `AICVadParameter.LOOKBACK_BUFFER_SIZE` with `AICVadParameter.SPEECH_HOLD_DURATION`:
  ```python
  # Old (removed in 1.3.0)
  vad.set_parameter(AICVadParameter.LOOKBACK_BUFFER_SIZE, 6.0)  # buffer count

  # New (duration in seconds)
  vad.set_parameter(AICVadParameter.SPEECH_HOLD_DURATION, 0.05)  # equivalent to buffer count 6.0
  ```
  Note: The new parameter uses seconds instead of buffer count.
- To use sequential processing:
  ```python
  # Sequential layout: [ch0_samples..., ch1_samples..., ...]
  audio_sequential = np.concatenate([ch0, ch1])  # All ch0, then all ch1
  model.process_sequential(audio_sequential, channels=2)
  ```

## 1.2.0 – 2025-11-20

### Python SDK
- Integrates aic-sdk `v0.10.0`. Detailed changelog can be found [here](https://docs.ai-coustics.com/sdk/changelog).
- Added `AICModelType.QUAIL_STT` for the new speech-to-text optimized model.
- Added `AICErrorCode.PARAMETER_FIXED` to handle read-only parameters in specific models (e.g., QUAIL_STT).
- Deprecated `AICParameter.NOISE_GATE_ENABLE`. The noise gate is now disabled by default and setting this parameter will log a warning.
- Updated error handling to log a warning instead of raising an exception when `PARAMETER_FIXED` is returned by the SDK.

## 1.1.0 – 2025-11-11

### Python SDK
- Integrates aic-sdk `v0.9.0`.
- Adds Voice Activity Detection (VAD):
  - Low-level bindings: `vad_create`, `vad_destroy`, `vad_is_speech_detected`, `vad_set_parameter`, `vad_get_parameter`.
  - New enums: `AICVadParameter` with `LOOKBACK_BUFFER_SIZE` and `SENSITIVITY`.
  - High-level wrapper: `Model.create_vad()` returning `VoiceActivityDetector` with `is_speech_detected()`, `set_parameter()`, and `get_parameter()`.
- Enhancement parameters enum renamed in C SDK:
  - Python bindings now expose `AICEnhancementParameter`.
  - Backwards-compatible alias `AICParameter = AICEnhancementParameter` retained.
- Docs: Updated API reference, getting started, examples, and low-level bindings for VAD and the enum rename. Examples also show VAD usage.
- Tests: Added unit tests for VAD in `tests/test_bindings.py` and `tests/test_model.py`. Added real-SDK integration test for VAD.
- Examples/Docs/Integration tests now reference `AIC_SDK_LICENSE` for the license key environment variable.

### Breaking Changes
- The enhancement parameter enum in the SDK was renamed to `AicEnhancementParameter`. The Python API mirrors this as `AICEnhancementParameter`. The previous name `AICParameter` remains available as a compatibility alias; prefer the new name going forward.

### Migration
- Import `AICEnhancementParameter` instead of `AICParameter` (or continue to use the alias temporarily).
- To use VAD:
  ```python
  from aic import Model, AICModelType, AICVadParameter
  with Model(AICModelType.QUAIL_L, license_key=..., sample_rate=48000, channels=1, frames=480) as m:
      with m.create_vad() as vad:
          vad.set_parameter(AICVadParameter.LOOKBACK_BUFFER_SIZE, 6.0)
          vad.set_parameter(AICVadParameter.SENSITIVITY, 6.0)
          m.process(audio_chunk)  # drive the model
          print(vad.is_speech_detected())
  ```

## 1.0.3 – 2025-10-30

### Python SDK
- Integrates aic-sdk `v0.8.0`. Detailed changelog can be found [here](https://docs.ai-coustics.com/sdk/changelog).
- Low-level bindings updated for SDK `v0.7.0`/`v0.8.0`:
  - `aic_model_initialize` now accepts `allow_variable_frames: bool` (default `False`).
  - `aic_get_optimal_num_frames` signature now requires `sample_rate`.
  - `AICParameter` indices updated to match header: `BYPASS=0`, `ENHANCEMENT_LEVEL=1`, `VOICE_GAIN=2`, `NOISE_GATE_ENABLE=3`.
- Error code enum aligned with SDK `v0.8.0` (renumbered/renamed license and internal errors; removed deprecated activation error).
- High-level `Model` wrapper:
  - Supports `allow_variable_frames` and uses sample-rate-aware `optimal_num_frames()`.
- Packaging: Added optional dependency groups in `pyproject.toml` (`[project.optional-dependencies]`) for `dev`.

### Breaking Changes
- Error codes renamed/renumbered to match SDK `v0.8.0`:
  - Examples: `MODEL_NOT_INITIALIZED=3`, `AUDIO_CONFIG_UNSUPPORTED=4`, `ENHANCEMENT_NOT_ALLOWED=6`, `INTERNAL_ERROR=7`, `LICENSE_FORMAT_INVALID=50`, `LICENSE_VERSION_UNSUPPORTED=51`, `LICENSE_EXPIRED=52`.
- `AICParameter` indices changed to: `BYPASS=0`, `ENHANCEMENT_LEVEL=1`, `VOICE_GAIN=2`, `NOISE_GATE_ENABLE=3`.
- `aic_get_optimal_num_frames` now requires `sample_rate`.
- Python wrapper `model_initialize(...)` gains `allow_variable_frames` parameter.

## 1.0.2 – 2025-08-24

### Python SDK
- Integrates aic-sdk `v0.6.3`
- Updated low-sample rate models: 8- and 16 KHz Quail models updated with improved speech enhancement performance.


## 1.0.1 – 2025-08-21

- Integrates aic-sdk `v0.6.2`.
- Removed initialize(); all initialization now happens in `Model.__init__`.
- New constructor API:
  - `sample_rate` is required
  - `channels` defaults to 1
  - `frames` defaults to None and uses `optimal_num_frames()`
- Auto-selection of concrete model is performed only for `QUAIL_L` or `QUAIL_S` families; explicit types (e.g., `QUAIL_L48`, `QUAIL_S16`, `QUAIL_XS`) are honored as-is.
- Enabled noise gate by default (`AICParameter.NOISE_GATE_ENABLE = 1.0`).
- Updated docs and examples to constructor-only API.
- Added integration test to validate `optimal_sample_rate()` behavior for `QUAIL_L` at 8 kHz.
- CI: Workflow now downloads native SDK assets using `[tool.aic-sdk].sdk-version` from `pyproject.toml`, while Python package version comes from the tag.

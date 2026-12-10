"""Tests for the experimental batch API in aic_sdk.experimental."""

import asyncio
import gc
import os
import subprocess
import sys
import threading
import time
import weakref

import numpy as np
import pytest
from conftest import model_path

import aic_sdk as aic
from aic_sdk.experimental import (
    Backend,
    BackendUnsupportedError,
    BatchEnhancer,
    BatchEnhancerStreamContext,
    DeviceUnavailableError,
    TooManyStreamsError,
)

MODEL_ID = "quail-vf-2.3-s-16khz"
BLOCKS = 40


@pytest.fixture(scope="module")
def batch_model():
    return aic.Model.from_file(model_path(MODEL_ID))


@pytest.fixture
def config(batch_model):
    return aic.AudioConfig.optimal(batch_model)


def blocks(config, seed, count=BLOCKS):
    rng = np.random.default_rng(seed)
    return 0.1 * rng.standard_normal((count, config.block_size)).astype(np.float32)


def process_in_threads(streams, inputs):
    """Processes each stream's blocks on its own thread; returns the outputs."""
    outputs = [None] * len(streams)

    def run(index):
        outputs[index] = np.stack(
            [streams[index].process(block) for block in inputs[index]]
        )

    threads = [threading.Thread(target=run, args=(i,)) for i in range(len(streams))]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    return outputs


def process_on_event_loop(streams, inputs):
    """Processes all streams' blocks on one event loop; returns the outputs."""

    async def run(stream, blocks):
        return np.stack([await stream.process_async(block) for block in blocks])

    async def run_all():
        return await asyncio.gather(*map(run, streams, inputs))

    return asyncio.run(run_all())


process_streams = pytest.mark.parametrize(
    "process", [process_in_threads, process_on_event_loop]
)


def reference(model, license_key, config, inputs):
    enhancer = aic.Enhancer(model, license_key, config)
    return np.stack([enhancer.process(block) for block in inputs])


@process_streams
def test_streams_match_ordinary_enhancers(batch_model, license_key, process):
    configs = [
        aic.AudioConfig.optimal(batch_model),
        aic.AudioConfig.optimal(batch_model, block_size=320),
        aic.AudioConfig.optimal(batch_model, sample_rate=48000, block_size=1536),
    ]
    with BatchEnhancer(
        batch_model, license_key, len(configs), 0.032, batch_timeout=0.016
    ) as enhancer:
        streams = [enhancer.create_stream(config) for config in configs]
        inputs = [blocks(config, seed) for seed, config in enumerate(configs)]
        streams[1].get_context().set_parameter(
            aic.EnhancerParameter.EnhancementLevel, 0.5
        )
        outputs = process(streams, inputs)

    for seed, (config, output) in enumerate(zip(configs, outputs)):
        enhancer = aic.Enhancer(batch_model, license_key, config)
        if seed == 1:
            enhancer.get_context().set_parameter(
                aic.EnhancerParameter.EnhancementLevel, 0.5
            )
        expected = np.stack([enhancer.process(block) for block in inputs[seed]])
        np.testing.assert_array_equal(output, expected, err_msg=f"stream {seed}")


@process_streams
def test_batches_run_once_every_stream_submitted(
    batch_model, license_key, config, process
):
    # With a long timeout, the streams only get through quickly if each batch
    # runs as soon as all of them have submitted.
    with BatchEnhancer(
        batch_model, license_key, 3, 0.032, batch_timeout=10.0
    ) as enhancer:
        streams = [enhancer.create_stream(config) for _ in range(3)]
        inputs = [blocks(config, seed) for seed in range(3)]
        start = time.perf_counter()
        process(streams, inputs)
        assert time.perf_counter() - start < 5.0


def test_timeout_beyond_timer_range(batch_model, license_key, config):
    # Too long for a timer: batches only run once every stream submitted.
    with BatchEnhancer(
        batch_model, license_key, 1, 0.032, batch_timeout=1e19
    ) as enhancer:
        stream = enhancer.create_stream(config)
        for block in blocks(config, 0, count=5):
            stream.process(block)


def test_timeout_runs_batches_for_late_streams(batch_model, license_key, config):
    # The second stream never submits, so each batch waits for the timeout.
    with BatchEnhancer(
        batch_model, license_key, 2, 0.032, batch_timeout=0.05
    ) as enhancer:
        assert enhancer.batch_timeout == pytest.approx(0.05)
        stream = enhancer.create_stream(config)
        _late = enhancer.create_stream(config)
        start = time.perf_counter()
        for block in blocks(config, 0, count=5):
            stream.process(block)
        elapsed = time.perf_counter() - start
    assert 0.15 < elapsed < 2.0


def test_durations(batch_model, license_key):
    with BatchEnhancer(
        batch_model, license_key, 1, 0.032, batch_timeout=0.016
    ) as enhancer:
        # Rounded up to whole model frames.
        assert enhancer.max_block_duration >= 0.032
        assert enhancer.batch_timeout == pytest.approx(0.016)
    for duration in [0.0, -0.01, float("nan"), float("inf")]:
        with pytest.raises(ValueError):
            BatchEnhancer(batch_model, license_key, 1, duration, batch_timeout=0.016)
        with pytest.raises(ValueError):
            BatchEnhancer(batch_model, license_key, 1, 0.032, batch_timeout=duration)


def test_stream_limit_and_closing(batch_model, license_key, config):
    with BatchEnhancer(
        batch_model, license_key, 1, 0.032, batch_timeout=0.016
    ) as enhancer:
        with enhancer.create_stream(config) as stream:
            with pytest.raises(TooManyStreamsError):
                enhancer.create_stream(config)
            stream.process(blocks(config, 0, count=1)[0])
        # Closing the stream made room for another one.
        with pytest.raises(ValueError):
            stream.process(blocks(config, 0, count=1)[0])
        stream.close()
        enhancer.create_stream(config).close()
    enhancer.close()
    with pytest.raises(aic.ProcessingNotAllowedError):
        enhancer.create_stream(config)


def test_stream_configuration(batch_model, license_key, config):
    with BatchEnhancer(
        batch_model, license_key, 1, 0.032, batch_timeout=0.016
    ) as enhancer:
        stream = enhancer.create_stream()
        default_level = stream.get_context().get_parameter(
            aic.EnhancerParameter.EnhancementLevel
        )
        with pytest.raises(aic.NotInitializedError):
            stream.process(blocks(config, 0, count=1)[0])
        stream.initialize(config)
        with pytest.raises(aic.AudioConfigMismatchError):
            stream.process(np.zeros(config.block_size + 1, dtype=np.float32))
        too_long = aic.AudioConfig(config.sample_rate, config.sample_rate // 10)
        with pytest.raises(aic.AudioConfigUnsupportedError):
            stream.initialize(too_long)
        stream.initialize(config)

        ordinary = aic.Enhancer(batch_model, license_key, config)
        assert (
            stream.get_context().get_audio_delay()
            == ordinary.get_context().get_audio_delay()
        )
        stream.get_context().set_parameter(aic.EnhancerParameter.EnhancementLevel, 0.3)
        assert stream.get_context().get_parameter(
            aic.EnhancerParameter.EnhancementLevel
        ) == pytest.approx(0.3)
        with pytest.raises(aic.ParameterOutOfRangeError):
            stream.get_context().set_parameter(
                aic.EnhancerParameter.EnhancementLevel, 2.0
            )
        with pytest.warns(DeprecationWarning):
            stream.get_context().set_parameter(aic.EnhancerParameter.VoiceGain, 1.0)
        stream.get_context().reset()
        stream.process(blocks(config, 0, count=1)[0])
        context = stream.get_context()
        assert isinstance(context, BatchEnhancerStreamContext)
        assert not hasattr(context, "update_bearer_token")
        assert callable(enhancer.update_bearer_token)
        shared = stream.get_context()
        stream.close()
        context.set_parameter(aic.EnhancerParameter.EnhancementLevel, 0.25)
        assert shared.get_parameter(aic.EnhancerParameter.EnhancementLevel) == 0.25
        assert (
            stream.get_context().get_parameter(aic.EnhancerParameter.EnhancementLevel)
            == 0.25
        )
        context.reset()
        replacement = enhancer.create_stream(config)
        assert (
            replacement.get_context().get_parameter(
                aic.EnhancerParameter.EnhancementLevel
            )
            == default_level
        )


def wait_in_thread(stream, block):
    """Starts a process() call that waits for the enhancer; returns its result holder."""
    result = {}

    def run():
        try:
            stream.process(block)
            result["error"] = None
        except Exception as error:  # noqa: BLE001
            result["error"] = error

    thread = threading.Thread(target=run)
    thread.start()
    return thread, result


def test_close_releases_waiting_streams(batch_model, license_key, config):
    enhancer = BatchEnhancer(batch_model, license_key, 2, 0.032, batch_timeout=60.0)
    stream = enhancer.create_stream(config)
    _late = enhancer.create_stream(config)
    thread, result = wait_in_thread(stream, blocks(config, 0, count=1)[0])
    time.sleep(0.2)
    assert thread.is_alive(), "process() should wait for the other stream"

    start = time.perf_counter()
    enhancer.close()
    thread.join(timeout=5.0)
    assert not thread.is_alive()
    assert time.perf_counter() - start < 5.0
    assert isinstance(result["error"], aic.ProcessingNotAllowedError)
    assert "closed" in str(result["error"])
    with pytest.raises(aic.ProcessingNotAllowedError, match="closed"):
        stream.process(blocks(config, 1, count=1)[0])
    enhancer.close()


async def start_process_async(stream, block):
    return stream.process_async(block)


def test_overlapping_calls_on_a_stream_raise(batch_model, license_key, config):
    enhancer = BatchEnhancer(batch_model, license_key, 2, 0.032, batch_timeout=60.0)
    stream = enhancer.create_stream(config)
    _late = enhancer.create_stream(config)
    block = blocks(config, 0, count=1)[0]
    thread, result = wait_in_thread(stream, block)
    time.sleep(0.2)
    assert thread.is_alive(), "process() should wait for the other stream"

    calls = [
        lambda: stream.process(block),
        lambda: stream.initialize(config),
        lambda: asyncio.run(start_process_async(stream, block)),
    ]
    for call in calls:
        with pytest.raises(RuntimeError, match="call is running"):
            call()
    context = stream.get_context()
    context.set_parameter(aic.EnhancerParameter.EnhancementLevel, 0.5)
    assert context.get_parameter(aic.EnhancerParameter.EnhancementLevel) == 0.5
    assert context.get_audio_delay() > 0
    context.reset()
    assert thread.is_alive()

    enhancer.close()
    thread.join(timeout=5.0)
    assert not thread.is_alive()
    assert isinstance(result["error"], aic.ProcessingNotAllowedError)
    stream.close()


def test_close_waits_for_a_running_call(batch_model, license_key, config):
    enhancer = BatchEnhancer(batch_model, license_key, 2, 0.032, batch_timeout=60.0)
    stream = enhancer.create_stream(config)
    _late = enhancer.create_stream(config)
    thread, result = wait_in_thread(stream, blocks(config, 0, count=1)[0])
    time.sleep(0.2)
    assert thread.is_alive(), "process() should wait for the other stream"

    threading.Timer(0.2, enhancer.close).start()
    stream.close()
    thread.join(timeout=5.0)
    assert not thread.is_alive()
    assert isinstance(result["error"], aic.ProcessingNotAllowedError)


def test_dropping_the_enhancer_releases_waiting_streams(
    batch_model, license_key, config
):
    enhancer = BatchEnhancer(batch_model, license_key, 2, 0.032, batch_timeout=60.0)
    stream = enhancer.create_stream(config)
    _late = enhancer.create_stream(config)
    thread, result = wait_in_thread(stream, blocks(config, 0, count=1)[0])
    time.sleep(0.2)
    del enhancer
    gc.collect()
    thread.join(timeout=5.0)
    assert not thread.is_alive()
    assert isinstance(result["error"], aic.ProcessingNotAllowedError)
    assert "closed" in str(result["error"])


def test_context_manager_propagates_exceptions(batch_model, license_key, config):
    with (
        pytest.raises(RuntimeError, match="inside"),
        BatchEnhancer(
            batch_model, license_key, 1, 0.032, batch_timeout=0.016
        ) as enhancer,
    ):
        raise RuntimeError("inside")
    with pytest.raises(aic.ProcessingNotAllowedError):
        enhancer.create_stream(config)


def test_experimental_api_is_not_part_of_aic_sdk():
    assert not hasattr(aic, "BatchEnhancer")
    assert BatchEnhancer.__module__ == "aic_sdk.experimental"
    assert TooManyStreamsError.__module__ == "aic_sdk.experimental"


def test_cuda_enhancer(batch_model, license_key, config):
    try:
        enhancer = BatchEnhancer(
            batch_model,
            license_key,
            2,
            0.032,
            batch_timeout=0.016,
            backend=Backend.Cuda,
        )
    except (BackendUnsupportedError, DeviceUnavailableError):
        # Set on the GPU runner, where a skip would hide a broken CUDA setup.
        if os.environ.get("AIC_TESTING_GPU_TESTS") == "1":
            raise
        pytest.skip("no CUDA support in the native library, or no GPU")

    # The CUDA enhancer agrees with the CPU enhancer up to rounding.
    inputs = [blocks(config, seed) for seed in range(2)]
    with enhancer:
        streams = [enhancer.create_stream(config) for _ in range(2)]
        outputs = process_in_threads(streams, inputs)
    for seed, output in enumerate(outputs):
        expected = reference(batch_model, license_key, config, inputs[seed])
        peak = np.abs(expected).max()
        assert np.abs(output - expected).max() <= 1e-5 * peak, f"stream {seed}"


def run_script(tmp_path, source, *args):
    """Runs a script in a fresh interpreter, so that a crash fails only the test
    rather than the whole session. The script gets the model path and `args`,
    and reads the licence key from the inherited environment, which keeps it out
    of failure output."""
    script = tmp_path / "script.py"
    script.write_text(source)
    return subprocess.run(
        [sys.executable, str(script), model_path(MODEL_ID), *args],
        capture_output=True,
        check=False,
        text=True,
        timeout=60,
    )


EXIT_SCRIPT = """
import os, sys, threading, time
import numpy as np
import aic_sdk as aic
from aic_sdk.experimental import BatchEnhancer

model = aic.Model.from_file(sys.argv[1])
config = aic.AudioConfig.optimal(model)
enhancer = BatchEnhancer(
    model, os.environ["AIC_SDK_LICENSE"], 2, 0.032, batch_timeout=60.0
)
stream = enhancer.create_stream(config)
late = enhancer.create_stream(config)
if sys.argv[2] == "waiting":
    block = np.zeros(config.block_size, np.float32)
    threading.Thread(target=stream.process, args=(block,), daemon=True).start()
    time.sleep(0.2)
elif sys.argv[2] in ("awaiting", "loop_closed"):
    import asyncio

    block = np.zeros(config.block_size, np.float32)

    async def start():
        return stream.process_async(block)

    pending = asyncio.run(start())
    if sys.argv[2] == "loop_closed":
        # Completes the call after its event loop was closed.
        enhancer.close()
        time.sleep(0.2)
"""


@pytest.mark.parametrize("state", ["idle", "waiting", "awaiting", "loop_closed"])
def test_interpreter_exits_with_an_open_enhancer(tmp_path, state):
    # A daemon thread waiting in process(), or a process_async() call, must
    # not resume while the interpreter finalizes, which would crash it.
    result = run_script(tmp_path, EXIT_SCRIPT, state)
    assert result.returncode == 0, result.stderr
    assert result.stderr == ""


# Exit status of CUDA_CLOSE_SCRIPT when there is no CUDA backend to test.
NO_CUDA = 77

CUDA_CLOSE_SCRIPT = f"""
import os
import sys
import aic_sdk as aic
from aic_sdk.experimental import (
    Backend,
    BackendUnsupportedError,
    BatchEnhancer,
    BatchEnhancerStreamContext,
    DeviceUnavailableError,
)

model = aic.Model.from_file(sys.argv[1])
try:
    enhancer = BatchEnhancer(
        model,
        os.environ["AIC_SDK_LICENSE"],
        1,
        0.032,
        batch_timeout=0.016,
        backend=Backend.Cuda,
    )
except (BackendUnsupportedError, DeviceUnavailableError):
    sys.exit({NO_CUDA})
enhancer.create_stream(aic.AudioConfig.optimal(model))
enhancer.close()
"""


def test_closing_a_cuda_enhancer(tmp_path):
    # SYS-1288: with cuBLAS and cuDNN installed both from pip and on the system,
    # two copies of each were loaded and closing the enhancer aborted the
    # interpreter with a double free.
    result = run_script(tmp_path, CUDA_CLOSE_SCRIPT)
    if result.returncode == NO_CUDA:
        # Set on the GPU runner, where a skip would hide a broken CUDA setup.
        assert os.environ.get("AIC_TESTING_GPU_TESTS") != "1", "no CUDA backend"
        pytest.skip("no CUDA support in the native library, or no GPU")
    assert result.returncode == 0, result.stderr


async def test_process_async_raises_errors(batch_model, license_key, config):
    with BatchEnhancer(
        batch_model, license_key, 1, 0.032, batch_timeout=10.0
    ) as enhancer:
        stream = enhancer.create_stream(config)
        block = blocks(config, 0, count=1)[0]
        with pytest.raises(aic.AudioConfigMismatchError):
            await stream.process_async(block[:-1])
        # The failed call does not keep the stream locked.
        await stream.process_async(block)


async def test_overlapping_process_async_raises(batch_model, license_key, config):
    with BatchEnhancer(
        batch_model, license_key, 2, 0.032, batch_timeout=60.0
    ) as enhancer:
        stream = enhancer.create_stream(config)
        _late = enhancer.create_stream(config)
        block = blocks(config, 0, count=1)[0]
        waiting = asyncio.ensure_future(stream.process_async(block))
        with pytest.raises(RuntimeError, match="is not done yet"):
            await stream.process_async(block)
        with pytest.raises(RuntimeError, match="is not done yet"):
            stream.process(block)
    with pytest.raises(aic.ProcessingNotAllowedError, match="closed"):
        await waiting
    stream.close()
    with pytest.raises(ValueError, match="closed"):
        await stream.process_async(block)


async def test_rejected_process_async_releases_its_future(
    batch_model, license_key, config, monkeypatch
):
    loop = asyncio.get_running_loop()
    create_future = loop.create_future
    futures = []

    def record_future():
        future = create_future()
        futures.append(weakref.ref(future))
        return future

    with BatchEnhancer(
        batch_model, license_key, 2, 0.032, batch_timeout=60.0
    ) as enhancer:
        stream = enhancer.create_stream(config)
        _late = enhancer.create_stream(config)
        block = blocks(config, 0, count=1)[0]
        waiting = stream.process_async(block)
        with monkeypatch.context() as patch:
            patch.setattr(loop, "create_future", record_future)
            with pytest.raises(RuntimeError, match="is not done yet"):
                stream.process_async(block)
        gc.collect()
        assert all(future() is None for future in futures)
        waiting.cancel()
        stream.close()


def test_closing_loop_discards_queued_async_completion(
    batch_model, license_key, config, monkeypatch
):
    loop = asyncio.new_event_loop()
    scheduled = threading.Event()
    call_soon_threadsafe = loop.call_soon_threadsafe

    def record_scheduling(callback, *args, **kwargs):
        handle = call_soon_threadsafe(callback, *args, **kwargs)
        scheduled.set()
        return handle

    monkeypatch.setattr(loop, "call_soon_threadsafe", record_scheduling)
    try:
        with BatchEnhancer(
            batch_model, license_key, 2, 0.032, batch_timeout=5.0
        ) as enhancer:
            stream = enhancer.create_stream(config)
            second = enhancer.create_stream(config)
            block = blocks(config, 0, count=1)[0]
            waiting = loop.run_until_complete(start_process_async(stream, block))
            second.process(block)
            assert scheduled.wait(5.0)
            loop.close()
            del stream
            # Keep the Future reachable while the queued callback is collected.
            assert not waiting.done()
            deadline = time.monotonic() + 5.0
            while True:
                gc.collect()
                try:
                    enhancer.create_stream(config)
                    break
                except TooManyStreamsError:
                    # The notifier may still be returning from scheduling.
                    if time.monotonic() >= deadline:
                        raise
                    time.sleep(0.01)
    finally:
        loop.close()


async def test_timed_out_process_async_can_be_closed(batch_model, license_key, config):
    with BatchEnhancer(
        batch_model, license_key, 2, 0.032, batch_timeout=60.0
    ) as enhancer:
        stream = enhancer.create_stream(config)
        _late = enhancer.create_stream(config)
        block = blocks(config, 0, count=1)[0]
        with pytest.raises(TimeoutError):
            await asyncio.wait_for(stream.process_async(block), 0.2)
        # The cancelled call may still have the stream, and gives it up.
        start = time.perf_counter()
        stream.initialize(config)
        stream.close()
        assert time.perf_counter() - start < 5.0


async def test_timed_out_process_async_discards_its_block(
    batch_model, license_key, config
):
    inputs = blocks(config, 0, count=2)
    # The second stream never submits, so each batch waits for the timeout.
    with BatchEnhancer(
        batch_model, license_key, 2, 0.032, batch_timeout=1.0
    ) as enhancer:
        stream = enhancer.create_stream(config)
        _late = enhancer.create_stream(config)
        with pytest.raises(TimeoutError):
            await asyncio.wait_for(stream.process_async(inputs[0]), 0.2)
        # Waits for the block of the timed-out call, which the model still
        # processes. Only one call can wait for it.
        retry = stream.process_async(inputs[1])
        with pytest.raises(RuntimeError, match="is not done yet"):
            stream.process_async(inputs[1])
        output = await retry

    expected = reference(batch_model, license_key, config, inputs)[1]
    np.testing.assert_array_equal(output, expected)


def test_process_async_needs_a_running_event_loop(batch_model, license_key, config):
    with BatchEnhancer(
        batch_model, license_key, 1, 0.032, batch_timeout=10.0
    ) as enhancer:
        stream = enhancer.create_stream(config)
        with pytest.raises(RuntimeError, match="no running event loop"):
            stream.process_async(blocks(config, 0, count=1)[0])
        # The stream is still usable.
        stream.process(blocks(config, 0, count=1)[0])


async def test_other_calls_while_process_async_awaits_raise(
    batch_model, license_key, config
):
    with BatchEnhancer(
        batch_model, license_key, 2, 0.032, batch_timeout=60.0
    ) as enhancer:
        stream = enhancer.create_stream(config)
        _late = enhancer.create_stream(config)
        block = blocks(config, 0, count=1)[0]
        waiting = stream.process_async(block)

        for call in (
            lambda: stream.process(block),
            lambda: stream.initialize(config),
        ):
            with pytest.raises(RuntimeError, match="is not done yet"):
                call()
        context = stream.get_context()
        context.set_parameter(aic.EnhancerParameter.EnhancementLevel, 0.5)
        assert context.get_parameter(aic.EnhancerParameter.EnhancementLevel) == 0.5
        assert context.get_audio_delay() > 0
        context.reset()
        assert not waiting.done()
    with pytest.raises(aic.ProcessingNotAllowedError, match="closed"):
        await waiting


@pytest.mark.parametrize("other_thread", [False, True])
async def test_closing_a_stream_fails_its_process_async(
    batch_model, license_key, config, other_thread
):
    with BatchEnhancer(
        batch_model, license_key, 2, 0.032, batch_timeout=60.0
    ) as enhancer:
        stream = enhancer.create_stream(config)
        _late = enhancer.create_stream(config)
        waiting = stream.process_async(blocks(config, 0, count=1)[0])
        if other_thread:
            await asyncio.to_thread(stream.close)
        else:
            stream.close()
        with pytest.raises(ValueError, match="BatchEnhancerStream is closed"):
            await asyncio.wait_for(waiting, 5.0)
        # Its slot is free again.
        enhancer.create_stream(config)


@pytest.mark.parametrize("next_call", ["process", "initialize"])
async def test_blocking_calls_take_over_a_timed_out_process_async(
    batch_model, license_key, config, next_call
):
    inputs = blocks(config, 0, count=2)
    # The second stream never submits, so each batch waits for the timeout.
    with BatchEnhancer(
        batch_model, license_key, 2, 0.032, batch_timeout=1.0
    ) as enhancer:
        stream = enhancer.create_stream(config)
        _late = enhancer.create_stream(config)
        with pytest.raises(TimeoutError):
            await asyncio.wait_for(stream.process_async(inputs[0]), 0.2)
        if next_call == "process":
            # Waits for the timed-out block, which the model still processes.
            output = await asyncio.to_thread(stream.process, inputs[1])
            expected = reference(batch_model, license_key, config, inputs)[1]
        else:
            # Discards the timed-out block without waiting.
            stream.initialize(config)
            output = await stream.process_async(inputs[1])
            expected = reference(batch_model, license_key, config, inputs[1:])[0]
    np.testing.assert_array_equal(output, expected)


@pytest.mark.parametrize("next_call", ["process_async", "initialize", "close"])
async def test_calls_right_after_a_cancel_take_the_stream_over(
    batch_model, license_key, config, next_call
):
    inputs = blocks(config, 0, count=2)
    # The second stream never submits, so each batch waits for the timeout.
    with BatchEnhancer(
        batch_model, license_key, 2, 0.032, batch_timeout=1.0
    ) as enhancer:
        stream = enhancer.create_stream(config)
        _late = enhancer.create_stream(config)
        waiting = stream.process_async(inputs[0])
        # The next call comes before the event loop runs the cancellation.
        waiting.cancel()
        start = time.perf_counter()
        if next_call == "process_async":
            # Waits for the cancelled block, which the model still processes.
            output = await stream.process_async(inputs[1])
            expected = reference(batch_model, license_key, config, inputs)[1]
            np.testing.assert_array_equal(output, expected)
        elif next_call == "initialize":
            stream.initialize(config)
            assert time.perf_counter() - start < 0.5
        else:
            stream.close()
            assert time.perf_counter() - start < 0.5

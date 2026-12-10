"""The synchronous bindings can be used with Python-owned thread executors."""

import asyncio
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

import aic_sdk as aic


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["to_thread", "executor"])
@pytest.mark.parametrize("kind", ["enhancer", "vad"])
async def test_offloaded_processing_matches_direct_processing(
    request, license_key, mode, kind
):
    model = request.getfixturevalue("model" if kind == "enhancer" else "vad_model")
    cls = aic.Enhancer if kind == "enhancer" else aic.Vad
    config = aic.AudioConfig.optimal(model)
    reference = cls(model, license_key, config)
    worker = cls(model, license_key, config)
    reference_context = reference.get_context()
    worker_context = worker.get_context()
    blocks = (
        np.random.default_rng(760)
        .normal(0, 0.1, (16, config.block_size))
        .astype(np.float32)
    )
    original = blocks.copy()

    with ThreadPoolExecutor(max_workers=2) as pool:
        for block in blocks:
            expected = reference.process(block)
            if mode == "to_thread":
                actual = await asyncio.to_thread(worker.process, block)
            else:
                actual = await asyncio.get_running_loop().run_in_executor(
                    pool, worker.process, block
                )
            if kind == "enhancer":
                np.testing.assert_array_equal(actual, expected)
            else:
                assert actual is None
                assert worker_context.raw_vad_probability() == pytest.approx(
                    reference_context.raw_vad_probability()
                )
    np.testing.assert_array_equal(blocks, original)
    await asyncio.to_thread(worker.terminate_session)
    reference.terminate_session()

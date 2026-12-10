import numpy as np
import pytest
from conftest import create_enhancer_or_skip

import aic_sdk as aic


def test_variable_block_size_enabled_accepts_smaller_block(model, license_key):
    enhancer = create_enhancer_or_skip(model, license_key)
    config = aic.AudioConfig(48000, 480, variable_block_size=True)
    enhancer.initialize(config)
    audio = np.zeros(240, dtype=np.float32)
    result = enhancer.process(audio)
    assert result.shape == (240,)


def test_variable_block_size_enabled_accepts_exact_block(model, license_key):
    enhancer = create_enhancer_or_skip(model, license_key)
    config = aic.AudioConfig(48000, 480, variable_block_size=True)
    enhancer.initialize(config)
    audio = np.zeros(480, dtype=np.float32)
    result = enhancer.process(audio)
    assert result.shape == (480,)


def test_variable_block_size_enabled_accepts_multiple_sizes(model, license_key):
    enhancer = create_enhancer_or_skip(model, license_key)
    config = aic.AudioConfig(48000, 480, variable_block_size=True)
    enhancer.initialize(config)
    for size in [120, 240, 360, 480]:
        audio = np.zeros(size, dtype=np.float32)
        result = enhancer.process(audio)
        assert result.shape == (size,)


def test_variable_block_size_enabled_accepts_single_sample(model, license_key):
    enhancer = create_enhancer_or_skip(model, license_key)
    config = aic.AudioConfig(48000, 480, variable_block_size=True)
    enhancer.initialize(config)
    audio = np.zeros(1, dtype=np.float32)
    result = enhancer.process(audio)
    assert result.shape == (1,)


def test_variable_block_size_disabled_rejects_smaller_block(model, license_key):
    enhancer = create_enhancer_or_skip(model, license_key)
    config = aic.AudioConfig(48000, 480, variable_block_size=False)
    enhancer.initialize(config)
    audio = np.zeros(240, dtype=np.float32)
    with pytest.raises(aic.AudioConfigMismatchError):
        enhancer.process(audio)


def test_variable_block_size_disabled_rejects_larger_block(model, license_key):
    enhancer = create_enhancer_or_skip(model, license_key)
    config = aic.AudioConfig(48000, 480, variable_block_size=False)
    enhancer.initialize(config)
    audio = np.zeros(960, dtype=np.float32)
    with pytest.raises(aic.AudioConfigMismatchError):
        enhancer.process(audio)


def test_variable_block_size_disabled_accepts_exact_block(model, license_key):
    enhancer = create_enhancer_or_skip(model, license_key)
    config = aic.AudioConfig(48000, 480, variable_block_size=False)
    enhancer.initialize(config)
    audio = np.zeros(480, dtype=np.float32)
    result = enhancer.process(audio)
    assert result.shape == (480,)

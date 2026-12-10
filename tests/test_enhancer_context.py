import numpy as np
import pytest
from conftest import create_enhancer_or_skip

import aic_sdk as aic


def test_enhancer_context_returns_enhancer_context(model, license_key):
    enhancer = create_enhancer_or_skip(model, license_key)
    ctx = enhancer.get_context()
    assert isinstance(ctx, aic.EnhancerContext)


def test_enhancer_context_get_audio_delay_returns_int(model, license_key):
    enhancer = create_enhancer_or_skip(model, license_key)
    config = aic.AudioConfig(48000, 480, False)
    enhancer.initialize(config)
    ctx = enhancer.get_context()
    delay = ctx.get_audio_delay()
    assert isinstance(delay, int)


def test_enhancer_context_get_audio_delay_is_non_negative(model, license_key):
    enhancer = create_enhancer_or_skip(model, license_key)
    config = aic.AudioConfig(48000, 480, False)
    enhancer.initialize(config)
    ctx = enhancer.get_context()
    delay = ctx.get_audio_delay()
    assert delay >= 0


def test_enhancer_context_set_enhancement_level(model, license_key):
    enhancer = create_enhancer_or_skip(model, license_key)
    config = aic.AudioConfig(48000, 480, False)
    enhancer.initialize(config)
    ctx = enhancer.get_context()
    ctx.set_parameter(aic.EnhancerParameter.EnhancementLevel, 0.5)
    value = ctx.get_parameter(aic.EnhancerParameter.EnhancementLevel)
    assert abs(value - 0.5) < 0.01


def test_enhancer_context_set_bypass(model, license_key):
    enhancer = create_enhancer_or_skip(model, license_key)
    config = aic.AudioConfig(48000, 480, False)
    enhancer.initialize(config)
    ctx = enhancer.get_context()
    ctx.set_parameter(aic.EnhancerParameter.Bypass, 1.0)
    value = ctx.get_parameter(aic.EnhancerParameter.Bypass)
    assert abs(value - 1.0) < 0.01


def test_enhancer_context_enhancement_level_min_value(model, license_key):
    enhancer = create_enhancer_or_skip(model, license_key)
    config = aic.AudioConfig(48000, 480, False)
    enhancer.initialize(config)
    ctx = enhancer.get_context()
    ctx.set_parameter(aic.EnhancerParameter.EnhancementLevel, 0.0)
    value = ctx.get_parameter(aic.EnhancerParameter.EnhancementLevel)
    assert value == 0.0


def test_enhancer_context_enhancement_level_max_value(model, license_key):
    enhancer = create_enhancer_or_skip(model, license_key)
    config = aic.AudioConfig(48000, 480, False)
    enhancer.initialize(config)
    ctx = enhancer.get_context()
    ctx.set_parameter(aic.EnhancerParameter.EnhancementLevel, 1.0)
    value = ctx.get_parameter(aic.EnhancerParameter.EnhancementLevel)
    assert value == 1.0


def test_enhancer_context_bypass_min_value(model, license_key):
    enhancer = create_enhancer_or_skip(model, license_key)
    config = aic.AudioConfig(48000, 480, False)
    enhancer.initialize(config)
    ctx = enhancer.get_context()
    ctx.set_parameter(aic.EnhancerParameter.Bypass, 0.0)
    value = ctx.get_parameter(aic.EnhancerParameter.Bypass)
    assert value == 0.0


def test_enhancer_context_reset_after_processing(model, license_key):
    enhancer = create_enhancer_or_skip(model, license_key)
    config = aic.AudioConfig(48000, 480, False)
    enhancer.initialize(config)
    ctx = enhancer.get_context()
    audio = np.random.randn(480).astype(np.float32)
    enhancer.process(audio)
    ctx.reset()
    result = enhancer.process(audio)
    assert result.shape == (480,)


def test_enhancer_context_parameters_persist_after_reset(model, license_key):
    enhancer = create_enhancer_or_skip(model, license_key)
    config = aic.AudioConfig(48000, 480, False)
    enhancer.initialize(config)
    ctx = enhancer.get_context()
    ctx.set_parameter(aic.EnhancerParameter.EnhancementLevel, 0.7)
    ctx.reset()
    value = ctx.get_parameter(aic.EnhancerParameter.EnhancementLevel)
    assert abs(value - 0.7) < 0.01


def test_enhancer_context_parameter_deprecated_warning(model, license_key):
    enhancer = create_enhancer_or_skip(model, license_key)
    config = aic.AudioConfig(48000, 480, False)
    enhancer.initialize(config)
    ctx = enhancer.get_context()
    with pytest.warns(DeprecationWarning, match="parameter\\(\\) is deprecated"):
        ctx.parameter(aic.EnhancerParameter.EnhancementLevel)

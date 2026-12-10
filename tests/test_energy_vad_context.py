import numpy as np
import pytest
from conftest import create_enhancer_or_skip
from helpers.audio_utils import load_wav_pcm

import aic_sdk as aic


def create_initialized_enhancer(model, license_key):
    enhancer = create_enhancer_or_skip(model, license_key)
    config = aic.AudioConfig.optimal(model)
    enhancer.initialize(config)
    return enhancer, config


def test_energy_vad_context_returns_energy_vad_context(model, license_key):
    enhancer = create_enhancer_or_skip(model, license_key)
    assert isinstance(enhancer.get_energy_vad_context(), aic.EnergyVadContext)


def test_energy_vad_contexts_share_one_detector(model, license_key):
    enhancer = create_enhancer_or_skip(model, license_key)
    context = enhancer.get_energy_vad_context()
    other = enhancer.get_energy_vad_context()

    context.set_parameter(aic.VadParameter.Sensitivity, 7.0)

    assert other.get_parameter(aic.VadParameter.Sensitivity) == pytest.approx(7.0)


def test_energy_vad_context_outlives_enhancer(model, license_key):
    enhancer = create_enhancer_or_skip(model, license_key)
    context = enhancer.get_energy_vad_context()
    context.set_parameter(aic.VadParameter.Sensitivity, 7.0)

    del enhancer

    # The context remains usable after the enhancer is gone.
    context.reset()
    assert context.is_speech_detected() is False
    assert context.get_parameter(aic.VadParameter.Sensitivity) == pytest.approx(7.0)


def test_energy_vad_context_is_speech_detected_returns_bool(model, license_key):
    enhancer, config = create_initialized_enhancer(model, license_key)
    context = enhancer.get_energy_vad_context()
    enhancer.process(np.zeros(config.block_size, dtype=np.float32))
    assert isinstance(context.is_speech_detected(), bool)


@pytest.mark.parametrize("value", [1.0, 6.0, 15.0])
def test_energy_vad_context_sensitivity_range(model, license_key, value):
    enhancer = create_enhancer_or_skip(model, license_key)
    context = enhancer.get_energy_vad_context()
    context.set_parameter(aic.VadParameter.Sensitivity, value)
    assert context.get_parameter(aic.VadParameter.Sensitivity) == pytest.approx(value)


@pytest.mark.parametrize("value", [0.5, 16.0])
def test_energy_vad_context_rejects_out_of_range_sensitivity(model, license_key, value):
    """The energy VAD uses the 1.0-15.0 energy range, not the 0.0-1.0 probability range."""
    enhancer = create_enhancer_or_skip(model, license_key)
    with pytest.raises(aic.ParameterOutOfRangeError):
        enhancer.get_energy_vad_context().set_parameter(
            aic.VadParameter.Sensitivity, value
        )


def test_energy_vad_context_set_speech_hold_duration(model, license_key):
    enhancer = create_enhancer_or_skip(model, license_key)
    context = enhancer.get_energy_vad_context()
    context.set_parameter(aic.VadParameter.SpeechHoldDuration, 0.08)
    assert 0.0 <= context.get_parameter(aic.VadParameter.SpeechHoldDuration) <= 3.0


def test_energy_vad_context_set_minimum_speech_duration(model, license_key):
    enhancer = create_enhancer_or_skip(model, license_key)
    context = enhancer.get_energy_vad_context()
    context.set_parameter(aic.VadParameter.MinimumSpeechDuration, 0.02)
    assert 0.0 <= context.get_parameter(aic.VadParameter.MinimumSpeechDuration) <= 1.0


def test_energy_vad_context_prediction_delay_matches_audio_delay(model, license_key):
    enhancer, _ = create_initialized_enhancer(model, license_key)
    delay = enhancer.get_energy_vad_context().get_prediction_delay()
    assert isinstance(delay, int)
    assert delay == enhancer.get_context().get_audio_delay()


def test_energy_vad_context_silence_not_detected_as_speech(model, license_key):
    enhancer, config = create_initialized_enhancer(model, license_key)
    context = enhancer.get_energy_vad_context()
    silence = np.zeros(config.block_size, dtype=np.float32)
    for _ in range(20):
        enhancer.process(silence)
    assert context.is_speech_detected() is False


def drive_until_speech_detected(enhancer, context, audio, block_size):
    for start in range(0, audio.shape[0], block_size):
        block = audio[start : start + block_size]
        if block.shape[0] < block_size:
            break
        enhancer.process(block)
        if context.is_speech_detected():
            return True
    return False


def test_energy_vad_context_detects_speech_while_bypassed(
    model, license_key, test_audio_path
):
    """Creating a context keeps inference running, so detection works even when bypassed."""
    enhancer = create_enhancer_or_skip(model, license_key)
    audio, sample_rate = load_wav_pcm(test_audio_path)
    config = aic.AudioConfig.optimal(model, sample_rate=sample_rate)
    enhancer.initialize(config)
    context = enhancer.get_energy_vad_context()
    enhancer.get_context().set_parameter(aic.EnhancerParameter.Bypass, 1.0)

    assert drive_until_speech_detected(enhancer, context, audio, config.block_size), (
        "the test signal contains speech, so the energy VAD should detect it"
    )


def test_energy_vad_context_reset_clears_published_prediction(
    model, license_key, test_audio_path
):
    """Reset clears an active prediction."""
    enhancer = create_enhancer_or_skip(model, license_key)
    audio, sample_rate = load_wav_pcm(test_audio_path)
    config = aic.AudioConfig.optimal(model, sample_rate=sample_rate)
    enhancer.initialize(config)
    context = enhancer.get_energy_vad_context()

    assert drive_until_speech_detected(enhancer, context, audio, config.block_size), (
        "the test signal contains speech, so the energy VAD should detect it"
    )

    context.reset()

    assert context.is_speech_detected() is False


def test_energy_vad_context_retains_parameters_after_reset(model, license_key):
    enhancer = create_enhancer_or_skip(model, license_key)
    context = enhancer.get_energy_vad_context()
    context.set_parameter(aic.VadParameter.Sensitivity, 7.0)
    context.reset()
    assert context.get_parameter(aic.VadParameter.Sensitivity) == pytest.approx(7.0)

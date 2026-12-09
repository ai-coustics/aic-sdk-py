import numpy as np
from conftest import create_enhancer_or_skip
from helpers.audio_utils import load_wav_float32, load_wav_pcm

import aic_sdk as aic


def test_process_full_file_enhancement_match(
    model, license_key, test_audio_path, test_audio_enhanced_path
):
    """Test that processing test_signal.wav with EnhanceLevel=0.9 produces output matching golden reference."""
    enhancer = create_enhancer_or_skip(model, license_key)

    audio, sr = load_wav_pcm(test_audio_path)
    expected_output = load_wav_float32(test_audio_enhanced_path)

    config = aic.AudioConfig(
        sample_rate=sr,
        block_size=audio.shape[0],
        variable_block_size=False,
    )
    enhancer.initialize(config)

    enhancer_context = enhancer.get_context()
    enhancer_context.set_parameter(aic.EnhancerParameter.EnhancementLevel, 0.9)

    actual_output = enhancer.process(audio.copy())

    assert actual_output.shape == expected_output.shape
    assert np.allclose(actual_output, expected_output, rtol=1e-6, atol=1e-6)

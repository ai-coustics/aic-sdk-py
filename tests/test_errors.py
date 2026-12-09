import os
from pathlib import Path

import numpy as np
import pytest
from conftest import (
    create_enhancer_or_skip,
    create_vad_or_skip,
)

import aic_sdk as aic


def test_empty_license_key_raises_license_format_invalid_error(model):
    with pytest.raises(aic.LicenseFormatInvalidError) as exc_info:
        aic.Enhancer(model, "")
    assert exc_info.value.message
    assert isinstance(exc_info.value.message, str)


def test_invalid_license_key_raises_license_format_invalid_error(model):
    with pytest.raises(aic.LicenseFormatInvalidError) as exc_info:
        aic.Enhancer(model, "not-a-valid-license-key")
    assert exc_info.value.message
    assert len(exc_info.value.message) > 0


def test_whitespace_license_key_raises_license_format_invalid_error(model):
    with pytest.raises(aic.LicenseFormatInvalidError):
        aic.Enhancer(model, "   ")


def test_nonexistent_model_file_raises_filesystem_error():
    path = "/nonexistent/path/to/model.aicmodel"

    with pytest.raises(aic.FileSystemError) as exc_info:
        aic.Model.from_file(path)

    assert exc_info.value.message
    assert isinstance(exc_info.value.message, str)


def test_nonexistent_model_file_raises_filesystem_error_with_path_object():
    """Test that Model.from_file() raises FileSystemError when given a Path object pointing to a nonexistent file."""
    path = Path("/nonexistent") / "path" / "to" / "model.aicmodel"

    with pytest.raises(aic.FileSystemError) as exc_info:
        aic.Model.from_file(path)

    assert exc_info.value.message
    assert isinstance(exc_info.value.message, str)


def test_directory_path_raises_filesystem_error(tmp_path):
    with pytest.raises(aic.FileSystemError):
        aic.Model.from_file(str(tmp_path))


def test_directory_path_raises_filesystem_error_with_path_object(tmp_path):
    """Test that Model.from_file() raises FileSystemError when given a Path object pointing to a directory."""
    with pytest.raises(aic.FileSystemError):
        aic.Model.from_file(Path(tmp_path))


def test_empty_file_raises_model_invalid_error(tmp_path):
    fake_model = tmp_path / "empty.aicmodel"
    fake_model.write_bytes(b"")
    with pytest.raises(aic.ModelInvalidError):
        aic.Model.from_file(str(fake_model))


def test_empty_file_raises_model_invalid_error_with_path_object(tmp_path):
    """Test that Model.from_file() raises ModelInvalidError when given a Path object pointing to an empty file."""
    fake_model = tmp_path / "empty.aicmodel"
    fake_model.write_bytes(b"")
    with pytest.raises(aic.ModelInvalidError):
        aic.Model.from_file(Path(fake_model))


def test_random_bytes_file_raises_model_invalid_error(tmp_path):
    fake_model = tmp_path / "random.aicmodel"
    fake_model.write_bytes(os.urandom(1024))
    with pytest.raises(aic.ModelInvalidError):
        aic.Model.from_file(str(fake_model))


def test_text_file_raises_model_invalid_error(tmp_path):
    fake_model = tmp_path / "text.aicmodel"
    fake_model.write_text("This is not a model file")
    with pytest.raises(aic.ModelInvalidError):
        aic.Model.from_file(str(fake_model))


def test_empty_path_raises_error():
    with pytest.raises((aic.FilePathInvalidError, aic.FileSystemError, ValueError)):
        aic.Model.from_file("")


def test_null_byte_in_path_raises_error():
    with pytest.raises(
        (aic.FilePathInvalidError, aic.FileSystemError, ValueError, BaseException)
    ):
        aic.Model.from_file("/path/with\x00null/model.aicmodel")


def test_nonexistent_model_id_raises_model_download_error(tmp_path):
    with pytest.raises(aic.ModelDownloadError) as exc_info:
        aic.Model.download("nonexistent-model-id-12345", str(tmp_path))
    assert exc_info.value.message
    assert isinstance(exc_info.value.message, str)
    assert exc_info.value.details
    assert isinstance(exc_info.value.details, str)


def test_nonexistent_model_id_raises_model_download_error_with_path_object(tmp_path):
    """Test that Model.download() raises ModelDownloadError when given a Path object for download_dir."""
    with pytest.raises(aic.ModelDownloadError) as exc_info:
        aic.Model.download("nonexistent-model-id-12345", Path(tmp_path))
    assert exc_info.value.message
    assert isinstance(exc_info.value.message, str)
    assert exc_info.value.details
    assert isinstance(exc_info.value.details, str)


@pytest.mark.asyncio
async def test_nonexistent_model_id_raises_model_download_error_async(tmp_path):
    with pytest.raises(aic.ModelDownloadError) as exc_info:
        await aic.Model.download_async("nonexistent-model-id-12345", str(tmp_path))
    assert exc_info.value.message
    assert exc_info.value.details


@pytest.mark.asyncio
async def test_nonexistent_model_id_raises_model_download_error_async_with_path_object(
    tmp_path,
):
    """Test that Model.download_async() raises ModelDownloadError when given a Path object for download_dir."""
    with pytest.raises(aic.ModelDownloadError) as exc_info:
        await aic.Model.download_async("nonexistent-model-id-12345", Path(tmp_path))
    assert exc_info.value.message
    assert exc_info.value.details


def test_process_before_initialize_raises_model_not_initialized_error(
    model, license_key
):
    enhancer = create_enhancer_or_skip(model, license_key)
    audio = np.zeros(480, dtype=np.float32)
    with pytest.raises(aic.NotInitializedError) as exc_info:
        enhancer.process(audio)
    assert exc_info.value.message


def test_reset_before_initialize_does_not_raise(model, license_key):
    """reset() cannot fail, not even before the enhancer has been initialized."""
    enhancer = create_enhancer_or_skip(model, license_key)
    ctx = enhancer.get_context()
    assert ctx.reset() is None


def test_2d_block_raises_type_error(model, license_key):
    """process() only accepts 1D mono blocks; a 2D array fails argument conversion."""
    enhancer = create_enhancer_or_skip(model, license_key)
    config = aic.AudioConfig(48000, 480, False)
    enhancer.initialize(config)
    audio = np.zeros((2, 480), dtype=np.float32)
    with pytest.raises(TypeError):
        enhancer.process(audio)


def test_smaller_block_size_raises_audio_config_mismatch_error(model, license_key):
    enhancer = create_enhancer_or_skip(model, license_key)
    config = aic.AudioConfig(48000, 480, variable_block_size=False)
    enhancer.initialize(config)
    audio = np.zeros(240, dtype=np.float32)
    with pytest.raises(aic.AudioConfigMismatchError) as exc_info:
        enhancer.process(audio)
    assert exc_info.value.message


def test_larger_block_size_raises_audio_config_mismatch_error(model, license_key):
    enhancer = create_enhancer_or_skip(model, license_key)
    config = aic.AudioConfig(48000, 480, variable_block_size=False)
    enhancer.initialize(config)
    audio = np.zeros(960, dtype=np.float32)
    with pytest.raises(aic.AudioConfigMismatchError) as exc_info:
        enhancer.process(audio)
    assert exc_info.value.message


def test_unsupported_sample_rate_raises_audio_config_unsupported_error(
    model, license_key
):
    enhancer = create_enhancer_or_skip(model, license_key)
    config = aic.AudioConfig(1, 480, False)
    with pytest.raises(aic.AudioConfigUnsupportedError) as exc_info:
        enhancer.initialize(config)
    assert exc_info.value.message


def test_zero_block_size_raises_audio_config_unsupported_error(model, license_key):
    enhancer = create_enhancer_or_skip(model, license_key)
    config = aic.AudioConfig(48000, 0, False)
    with pytest.raises(aic.AudioConfigUnsupportedError) as exc_info:
        enhancer.initialize(config)
    assert exc_info.value.message


def test_enhancement_level_above_max_raises_parameter_out_of_range_error(
    model, license_key
):
    enhancer = create_enhancer_or_skip(model, license_key)
    config = aic.AudioConfig(48000, 480, False)
    enhancer.initialize(config)
    ctx = enhancer.get_context()
    with pytest.raises(aic.ParameterOutOfRangeError) as exc_info:
        ctx.set_parameter(aic.EnhancerParameter.EnhancementLevel, 5.0)
    assert exc_info.value.message


def test_enhancement_level_negative_raises_parameter_out_of_range_error(
    model, license_key
):
    enhancer = create_enhancer_or_skip(model, license_key)
    config = aic.AudioConfig(48000, 480, False)
    enhancer.initialize(config)
    ctx = enhancer.get_context()
    with pytest.raises(aic.ParameterOutOfRangeError) as exc_info:
        ctx.set_parameter(aic.EnhancerParameter.EnhancementLevel, -0.5)
    assert exc_info.value.message


def test_bypass_above_max_raises_parameter_out_of_range_error(model, license_key):
    enhancer = create_enhancer_or_skip(model, license_key)
    config = aic.AudioConfig(48000, 480, False)
    enhancer.initialize(config)
    ctx = enhancer.get_context()
    with pytest.raises(aic.ParameterOutOfRangeError) as exc_info:
        ctx.set_parameter(aic.EnhancerParameter.Bypass, 2.0)
    assert exc_info.value.message


def test_vad_sensitivity_above_max_raises_parameter_out_of_range_error(
    vad_model, license_key
):
    vad = create_vad_or_skip(vad_model, license_key)
    with pytest.raises(aic.ParameterOutOfRangeError) as exc_info:
        vad.get_context().set_parameter(aic.VadParameter.Sensitivity, 1.01)
    assert exc_info.value.message


def test_vad_sensitivity_below_min_raises_parameter_out_of_range_error(
    vad_model, license_key
):
    vad = create_vad_or_skip(vad_model, license_key)
    with pytest.raises(aic.ParameterOutOfRangeError) as exc_info:
        vad.get_context().set_parameter(aic.VadParameter.Sensitivity, -0.01)
    assert exc_info.value.message


def test_vad_speech_hold_duration_negative_raises_parameter_out_of_range_error(
    vad_model, license_key
):
    vad = create_vad_or_skip(vad_model, license_key)
    with pytest.raises(aic.ParameterOutOfRangeError) as exc_info:
        vad.get_context().set_parameter(aic.VadParameter.SpeechHoldDuration, -0.1)
    assert exc_info.value.message


def test_vad_minimum_speech_duration_above_max_raises_parameter_out_of_range_error(
    vad_model, license_key
):
    vad = create_vad_or_skip(vad_model, license_key)
    with pytest.raises(aic.ParameterOutOfRangeError) as exc_info:
        vad.get_context().set_parameter(aic.VadParameter.MinimumSpeechDuration, 5.0)
    assert exc_info.value.message


@pytest.mark.parametrize(
    "error_class",
    [
        aic.ParameterOutOfRangeError,
        aic.NotInitializedError,
        aic.AudioConfigUnsupportedError,
        aic.AudioConfigMismatchError,
        aic.ProcessingNotAllowedError,
        aic.InternalError,
        aic.LicenseFormatInvalidError,
        aic.LicenseVersionUnsupportedError,
        aic.LicenseExpiredError,
        aic.ModelInvalidError,
        aic.ModelVersionUnsupportedError,
        aic.FilePathInvalidError,
        aic.FileSystemError,
        aic.ModelDataUnalignedError,
        aic.ModelDownloadError,
        aic.UnknownError,
    ],
)
def test_error_is_exception_subclass(error_class):
    assert issubclass(error_class, Exception)


@pytest.mark.parametrize(
    "error_class",
    [
        aic.ParameterOutOfRangeError,
        aic.NotInitializedError,
        aic.AudioConfigUnsupportedError,
        aic.AudioConfigMismatchError,
        aic.ProcessingNotAllowedError,
        aic.InternalError,
        aic.LicenseFormatInvalidError,
        aic.LicenseVersionUnsupportedError,
        aic.LicenseExpiredError,
        aic.ModelInvalidError,
        aic.ModelVersionUnsupportedError,
        aic.FilePathInvalidError,
        aic.FileSystemError,
        aic.ModelDataUnalignedError,
        aic.ModelDownloadError,
        aic.UnknownError,
    ],
)
def test_error_is_base_exception_subclass(error_class):
    assert issubclass(error_class, BaseException)


def test_license_format_invalid_error_has_message_attribute(model):
    try:
        aic.Enhancer(model, "invalid")
    except aic.LicenseFormatInvalidError as e:
        assert hasattr(e, "message")
        assert isinstance(e.message, str)
        assert len(e.message) > 0


def test_model_download_error_has_message_and_details_attributes(tmp_path):
    try:
        aic.Model.download("nonexistent-model", str(tmp_path))
    except aic.ModelDownloadError as e:
        assert hasattr(e, "message")
        assert hasattr(e, "details")
        assert isinstance(e.message, str)
        assert isinstance(e.details, str)


def test_filesystem_error_has_message_attribute():
    try:
        aic.Model.from_file("/nonexistent/model.aicmodel")
    except aic.FileSystemError as e:
        assert hasattr(e, "message")
        assert isinstance(e.message, str)


def test_license_format_invalid_error_message_is_descriptive(model):
    try:
        aic.Enhancer(model, "bad-key")
    except aic.LicenseFormatInvalidError as e:
        assert len(e.message) > 10
        assert len(str(e)) > 0


def test_audio_config_unsupported_error_message_is_descriptive(model, license_key):
    enhancer = create_enhancer_or_skip(model, license_key)
    config = aic.AudioConfig(48000, 0, False)
    try:
        enhancer.initialize(config)
    except aic.AudioConfigUnsupportedError as e:
        assert len(e.message) > 10


def test_parameter_out_of_range_error_message_is_descriptive(model, license_key):
    enhancer = create_enhancer_or_skip(model, license_key)
    config = aic.AudioConfig(48000, 480, False)
    enhancer.initialize(config)
    ctx = enhancer.get_context()
    try:
        ctx.set_parameter(aic.EnhancerParameter.EnhancementLevel, 999.0)
    except aic.ParameterOutOfRangeError as e:
        assert len(e.message) > 10

import gc
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
from conftest import model_path

import aic_sdk as aic
from aic_sdk.experimental import (
    HandoverDetector,
    HandoverDetectorContext,
    HandoverDetectorParameter,
)


@pytest.fixture
def handover_model():
    return aic.Model.from_file(model_path("handover-1.0-s-16khz"))


def test_experimental_exports():
    for cls in (HandoverDetector, HandoverDetectorContext, HandoverDetectorParameter):
        assert cls.__module__ == "aic_sdk.experimental"
        assert not hasattr(aic, cls.__name__)


def test_lifecycle_and_events(handover_model, license_key):
    # This model uses 240-sample frames and a 16-frame minimum detection duration.
    config = aic.AudioConfig(16000, 240 * 20, variable_block_size=True)
    detector = HandoverDetector(
        handover_model, license_key, config, aic.OtelConfig(enable=False)
    )
    context = detector.get_context()
    other = detector.get_context()
    assert isinstance(context, HandoverDetectorContext)
    assert context.get_prediction_delay() > 0
    assert context.is_handover_detected() is False
    assert context.raw_handover_probability() == 0.0
    threshold = HandoverDetectorParameter.Threshold
    context.set_parameter(threshold, 0.0)
    assert other.get_parameter(threshold) == 0.0

    audio = np.full(config.block_size, 0.1, dtype=np.float32)
    original = audio.copy()
    assert detector.process(audio) is None
    np.testing.assert_array_equal(audio, original)
    assert context.is_handover_detected() is True
    assert context.is_handover_detected() is False  # Reading consumes the event.
    assert other.is_handover_detected() is False
    probability = context.raw_handover_probability()
    assert 0.0 <= probability <= 1.0
    with pytest.raises(aic.AudioConfigMismatchError):
        detector.process(np.zeros(config.block_size + 1, dtype=np.float32))
    assert context.is_handover_detected() is False
    # No complete frame: preserve pending events and probability.
    detector.process(audio[:1])
    assert context.is_handover_detected() is False
    assert context.raw_handover_probability() == probability

    context.reset()
    assert context.raw_handover_probability() == 0.0
    detector.process(audio)
    assert context.is_handover_detected() is True
    detector.process(audio)
    assert context.is_handover_detected() is False  # Sustained run does not fire twice.
    detector.initialize(config)
    assert context.is_handover_detected() is False
    assert context.get_parameter(threshold) == 0.0
    detector.terminate_session()
    del detector
    gc.collect()
    context.set_parameter(threshold, 0.5)
    assert other.get_parameter(threshold) == 0.5
    context.reset()
    assert other.raw_handover_probability() == 0.0


@pytest.mark.parametrize("layout", ["contiguous", "readonly", "strided", "reversed"])
def test_array_layouts_and_model_lifetime(license_key, layout):
    model = aic.Model.from_file(model_path("handover-1.0-s-16khz"))
    config = aic.AudioConfig.optimal(model)
    detector = HandoverDetector(model, license_key, config)
    reference = HandoverDetector(model, license_key, config)
    del model
    gc.collect()
    audio = np.linspace(-0.1, 0.1, config.block_size, dtype=np.float32)
    if layout == "readonly":
        audio.flags.writeable = False
    elif layout == "strided":
        audio = np.repeat(audio, 2)[::2]
    elif layout == "reversed":
        audio = audio[::-1]
    original = audio.copy()
    for _ in range(20):
        detector.process(audio)
        reference.process(original)
        assert detector.get_context().raw_handover_probability() == pytest.approx(
            reference.get_context().raw_handover_probability(), abs=1e-6
        )
    np.testing.assert_array_equal(audio, original)


def test_initialization_and_array_validation(handover_model, license_key):
    detector = HandoverDetector(handover_model, license_key)
    config = aic.AudioConfig.optimal(handover_model)
    audio = np.zeros(config.block_size, dtype=np.float32)
    with pytest.raises(aic.NotInitializedError):
        detector.process(audio)
    detector.initialize(config)
    for invalid in (audio.astype(np.float64), audio.reshape(1, -1), audio.tolist()):
        with pytest.raises(TypeError):
            detector.process(invalid)
    with pytest.raises(aic.AudioConfigMismatchError):
        detector.process(audio[:-1])
    detector.process(audio)


@pytest.mark.parametrize("value", [0.0, 0.5, 1.0])
def test_threshold(handover_model, license_key, value):
    context = HandoverDetector(handover_model, license_key).get_context()
    context.set_parameter(HandoverDetectorParameter.Threshold, value)
    assert context.get_parameter(HandoverDetectorParameter.Threshold) == value


@pytest.mark.parametrize(
    "value", [-0.1, 1.1, float("nan"), float("inf"), -float("inf")]
)
def test_invalid_threshold(handover_model, license_key, value):
    detector = HandoverDetector(handover_model, license_key)
    context = detector.get_context()
    initial = context.get_parameter(HandoverDetectorParameter.Threshold)
    with pytest.raises(aic.ParameterOutOfRangeError):
        context.set_parameter(HandoverDetectorParameter.Threshold, value)
    assert context.get_parameter(HandoverDetectorParameter.Threshold) == initial


def test_wrong_model(model, vad_model, license_key):
    for wrong_model in (model, vad_model):
        with pytest.raises(aic.ModelTypeUnsupportedError):
            HandoverDetector(wrong_model, license_key)


def test_invalid_token(handover_model, license_key):
    detector = HandoverDetector(handover_model, license_key)
    with pytest.raises(aic.LicenseFormatInvalidError):
        detector.get_context().update_bearer_token("invalid\0token")


def test_context_from_another_thread(handover_model, license_key):
    config = aic.AudioConfig.optimal(handover_model)
    detector = HandoverDetector(handover_model, license_key, config)
    context = detector.get_context()
    audio = np.zeros(config.block_size, dtype=np.float32)

    def process():
        for _ in range(100):
            detector.process(audio)

    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(process)
        for _ in range(100):
            context.set_parameter(HandoverDetectorParameter.Threshold, 0.5)
            assert isinstance(context.is_handover_detected(), bool)
            assert isinstance(context.raw_handover_probability(), float)
        future.result(timeout=10)

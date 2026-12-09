import aic_sdk as aic


def test_otel_config_repr_uses_python_literals():
    config = aic.OtelConfig(
        enable=True, session_id="my-session", export_interval_ms=1000
    )
    assert (
        repr(config)
        == "OtelConfig(enable=True, session_id='my-session', export_interval_ms=1000)"
    )


def test_otel_config_repr_without_session_id():
    config = aic.OtelConfig(enable=False)
    assert (
        repr(config)
        == "OtelConfig(enable=False, session_id=None, export_interval_ms=0)"
    )

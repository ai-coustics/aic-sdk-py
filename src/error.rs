use pyo3::exceptions::PyException;
use pyo3::prelude::*;
use pyo3_stub_gen::derive::{gen_stub_pyclass, gen_stub_pymethods};

// Macro to define simple exception types with just a message field.
// Accepts leading doc-comment attributes so each variant can carry its own docstring,
// and optionally the Python module, which defaults to `aic_sdk`.
macro_rules! define_exception {
    ($(#[$meta:meta])* $name:ident) => {
        define_exception!($(#[$meta])* $name in "aic_sdk");
    };
    ($(#[$meta:meta])* $name:ident in $module:literal) => {
        $(#[$meta])*
        #[gen_stub_pyclass]
        #[pyclass(module = $module, extends=PyException)]
        pub struct $name {
            #[pyo3(get)]
            pub message: String,
        }

        #[gen_stub_pymethods]
        #[pymethods]
        impl $name {
            #[new]
            fn new(message: &str) -> Self {
                $name {
                    message: message.to_string(),
                }
            }
        }
    };
}

define_exception!(
    /// Parameter value is outside the acceptable range. Check documentation for valid values.
    ParameterOutOfRangeError
);
define_exception!(
    /// Handle must be initialized before calling this operation.
    NotInitializedError
);
define_exception!(
    /// Audio configuration (sample_rate, block_size) is not supported by the model.
    AudioConfigUnsupportedError
);
define_exception!(
    /// Audio block configuration differs from the one provided during initialization.
    AudioConfigMismatchError
);
define_exception!(
    /// Processing is not allowed because the SDK key was not authorized, usage reporting failed or the session was terminated.
    ProcessingNotAllowedError
);
define_exception!(
    /// An internal SDK error occurred. This is a bug.
    /// Consider reporting the error to the ai-coustics team.
    InternalError
);
define_exception!(
    /// The `BatchEnhancer` already has `max_streams` streams.
    /// A stream must be closed to make room for another.
    TooManyStreamsError in "aic_sdk.experimental"
);
define_exception!(
    /// The requested processing backend is not available in this build of the
    /// SDK.
    BackendUnsupportedError in "aic_sdk.experimental"
);
define_exception!(
    /// The GPU is unavailable: no GPU is visible, no usable driver, or cuBLAS
    /// or cuDNN is missing or too old.
    DeviceUnavailableError in "aic_sdk.experimental"
);
define_exception!(
    /// The GPU ran out of memory.
    DeviceOutOfMemoryError in "aic_sdk.experimental"
);
define_exception!(
    /// The requested parameter is read-only for this model type and cannot be modified.
    ///
    /// .. deprecated::
    ///     This error is no longer raised by the SDK.
    ParameterFixedError
);
define_exception!(
    /// License key format is invalid or corrupted. Verify the key was copied correctly.
    LicenseFormatInvalidError
);
define_exception!(
    /// License version is not compatible with the SDK version. Update SDK or contact support.
    LicenseVersionUnsupportedError
);
define_exception!(
    /// License key has expired. Renew your license to continue.
    LicenseExpiredError
);
define_exception!(
    /// The model file is invalid or corrupted. Verify the file is correct.
    ModelInvalidError
);
define_exception!(
    /// The model file version is not compatible with this SDK version.
    ModelVersionUnsupportedError
);
define_exception!(
    /// The model type is not supported by the requested API.
    ModelTypeUnsupportedError
);
define_exception!(
    /// The file path is invalid.
    FilePathInvalidError
);
define_exception!(
    /// The model file cannot be opened due to a filesystem error. Verify that the file exists.
    FileSystemError
);
define_exception!(
    /// The model data is not aligned to 64 bytes.
    ModelDataUnalignedError
);
define_exception!(
    /// Updating the token is only supported when both the original and new keys are JWT-form licenses.
    TokenUnsupportedError
);

/// Model download error occurred.
#[gen_stub_pyclass]
#[pyclass(module = "aic_sdk", extends=PyException)]
pub struct ModelDownloadError {
    #[pyo3(get)]
    pub message: String,
    #[pyo3(get)]
    pub details: String,
}

#[gen_stub_pymethods]
#[pymethods]
impl ModelDownloadError {
    #[new]
    fn new(message: &str, details: &str) -> Self {
        ModelDownloadError {
            message: message.to_string(),
            details: details.to_string(),
        }
    }
}

/// Unknown error code encountered.
#[gen_stub_pyclass]
#[pyclass(module = "aic_sdk", extends=PyException)]
pub struct UnknownError {
    #[pyo3(get)]
    pub message: String,
    #[pyo3(get)]
    pub error_code: i32,
}

#[gen_stub_pymethods]
#[pymethods]
impl UnknownError {
    #[new]
    fn new(message: &str, error_code: i32) -> Self {
        UnknownError {
            message: message.to_string(),
            error_code,
        }
    }
}

/// Converts an SDK error lazily, without attaching to Python.
pub fn to_py_err(err: aic_sdk::Error) -> PyErr {
    let err_msg = err.to_string();

    match err {
        aic_sdk::Error::ParameterOutOfRange => PyErr::new::<ParameterOutOfRangeError, _>(err_msg),
        aic_sdk::Error::NotInitialized => PyErr::new::<NotInitializedError, _>(err_msg),
        aic_sdk::Error::AudioConfigUnsupported => {
            PyErr::new::<AudioConfigUnsupportedError, _>(err_msg)
        }
        aic_sdk::Error::AudioConfigMismatch => PyErr::new::<AudioConfigMismatchError, _>(err_msg),
        aic_sdk::Error::ProcessingNotAllowed => PyErr::new::<ProcessingNotAllowedError, _>(err_msg),
        aic_sdk::Error::Internal => PyErr::new::<InternalError, _>(err_msg),
        aic_sdk::Error::LicenseFormatInvalid => PyErr::new::<LicenseFormatInvalidError, _>(err_msg),
        aic_sdk::Error::LicenseVersionUnsupported => {
            PyErr::new::<LicenseVersionUnsupportedError, _>(err_msg)
        }
        aic_sdk::Error::LicenseExpired => PyErr::new::<LicenseExpiredError, _>(err_msg),
        aic_sdk::Error::ModelInvalid => PyErr::new::<ModelInvalidError, _>(err_msg),
        aic_sdk::Error::ModelVersionUnsupported => {
            PyErr::new::<ModelVersionUnsupportedError, _>(err_msg)
        }
        aic_sdk::Error::ModelTypeUnsupported => PyErr::new::<ModelTypeUnsupportedError, _>(err_msg),
        aic_sdk::Error::FilePathInvalid => PyErr::new::<FilePathInvalidError, _>(err_msg),
        aic_sdk::Error::FileSystemError => PyErr::new::<FileSystemError, _>(err_msg),
        aic_sdk::Error::ModelDataUnaligned => PyErr::new::<ModelDataUnalignedError, _>(err_msg),
        aic_sdk::Error::ModelDownload(details) => {
            PyErr::new::<ModelDownloadError, _>((err_msg, details))
        }
        aic_sdk::Error::TooManyStreams => PyErr::new::<TooManyStreamsError, _>(err_msg),
        aic_sdk::Error::BackendUnsupported => PyErr::new::<BackendUnsupportedError, _>(err_msg),
        aic_sdk::Error::DeviceUnavailable => PyErr::new::<DeviceUnavailableError, _>(err_msg),
        aic_sdk::Error::DeviceOutOfMemory => PyErr::new::<DeviceOutOfMemoryError, _>(err_msg),
        // A blocking `BatchEnhancerStream.process` always receives its block once
        // it completed, so a block is never left outstanding or received early,
        // and never received without a submission.
        aic_sdk::Error::InvalidOperation | aic_sdk::Error::NotReady => {
            PyErr::new::<InternalError, _>(err_msg)
        }
        aic_sdk::Error::TokenUpdateUnsupported => PyErr::new::<TokenUnsupportedError, _>(err_msg),
        aic_sdk::Error::Unknown(code) => PyErr::new::<UnknownError, _>((err_msg, code as i32)),
    }
}

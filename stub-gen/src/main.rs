use std::io::{Read, Write};

fn main() -> pyo3_stub_gen::Result<()> {
    // `make stubs` runs this from the workspace root.
    let project_root = std::env::current_dir().expect("cannot get current directory");

    let stub = aic_sdk::stub_info()?;
    stub.generate()?;

    // Inject numpy method stubs that cannot be auto-generated because numpy types
    // don't implement PyStubType.  These are kept here so the CI diff check still
    // catches changes to the rest of the API.
    patch_numpy_methods(&project_root.join("python/aic_sdk/__init__.pyi"));
    patch_experimental(&project_root.join("python/aic_sdk/experimental/__init__.pyi"));

    Ok(())
}

/// Patches the stub of `aic_sdk.experimental`, and removes it from the parent stub.
///
/// pyo3-stub-gen adds `from . import experimental` and `"experimental"` in `__all__`
/// to `aic_sdk/__init__.pyi`. But `import aic_sdk` does not import the experimental
/// subpackage, so type checkers would accept `aic_sdk.experimental` without an
/// explicit `import aic_sdk.experimental`, which fails at runtime.
fn patch_experimental(path: &std::path::Path) {
    let parent = path
        .parent()
        .and_then(|dir| dir.parent())
        .expect("experimental stub is in a subpackage")
        .join("__init__.pyi");
    let content = std::fs::read_to_string(&parent).unwrap();
    let content = replace_checked(
        &content,
        "from . import experimental\n",
        "",
        1,
        "experimental submodule import",
    );
    let content = replace_checked(
        &content,
        "    \"experimental\",\n",
        "",
        1,
        "experimental submodule in __all__",
    );
    std::fs::write(&parent, content).unwrap();

    let content = std::fs::read_to_string(path).unwrap();
    let content = replace_checked(
        &content,
        "import builtins\n",
        "import asyncio\nimport builtins\n",
        1,
        "asyncio import in aic_sdk.experimental",
    );
    let content = replace_checked(
        &content,
        "import typing\n",
        "import typing\n\nimport numpy as np\nimport numpy.typing as npt\n",
        1,
        "numpy imports in aic_sdk.experimental",
    );
    // Enums come after the classes in the stub, so a default value cannot name
    // one. The docstring names the default.
    let content = replace_checked(
        &content,
        "backend: Backend = Backend.Cpu",
        "backend: Backend = ...",
        1,
        "BatchEnhancer backend default",
    );
    // Inject process() into BatchEnhancerStream right before close().
    let process_stub = concat!(
        "    def process(self, audio: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:\n",
        "        r\"\"\"\n",
        "        Enhances a mono float32 audio block and returns the enhanced block.\n",
        "\n",
        "        The input must be a 1D NumPy array of mono float32 samples. Read-only and\n",
        "        strided arrays are supported.\n",
        "\n",
        "        The input is copied and left unchanged. On success, the method returns a new\n",
        "        1D float32 array with the same length. On failure, it raises an exception\n",
        "        instead of returning an audio block.\n",
        "\n",
        "        Do not modify the input array from another thread until this call returns.\n",
        "\n",
        "        Blocks until the enhancer has run the model on it, together with the\n",
        "        blocks that the other streams submitted to the batch. The GIL is\n",
        "        released while waiting.\n",
        "\n",
        "        Blocks that do not complete a model hop can be ready immediately.\n",
        "\n",
        "        If a cancelled `process_async()` call left a block that the enhancer\n",
        "        has not processed yet, waits for it first and discards its output.\n",
        "\n",
        "        The block length must match `block_size` from initialization, or if\n",
        "        `variable_block_size` was enabled, must be less than or equal to `block_size`.\n",
        "\n",
        "        Raises:\n",
        "            NotInitializedError: If the stream has not been initialized.\n",
        "            AudioConfigMismatchError: If the block size does not match the\n",
        "                configuration.\n",
        "            ProcessingNotAllowedError: If authorization or usage reporting fails, or the\n",
        "                enhancer is closed.\n",
        "            InternalError: If the model failed. The enhancer cannot be used\n",
        "                anymore.\n",
        "            RuntimeError: If an `initialize()` or `process()` call is running\n",
        "                on this stream, or the future of a `process_async()` call is\n",
        "                not done yet.\n",
        "            ValueError: If the stream is closed.\n",
        "        \"\"\"\n",
        "        ...\n",
        "    def process_async(\n",
        "        self, audio: npt.NDArray[np.float32]\n",
        "    ) -> asyncio.Future[npt.NDArray[np.float32]]:\n",
        "        r\"\"\"\n",
        "        Enhances a mono float32 audio block like `process()`, but returns an\n",
        "        asyncio future of the enhanced block instead of blocking, so one\n",
        "        event loop can drive many streams. It must be called from a coroutine\n",
        "        running on that loop.\n",
        "\n",
        "        The input must be a 1D NumPy array of mono float32 samples. Read-only and\n",
        "        strided arrays are supported.\n",
        "\n",
        "        The input is copied and left unchanged. The future resolves to a new 1D\n",
        "        float32 array with the same length, or raises an exception without returning\n",
        "        an audio block.\n",
        "\n",
        "        Do not modify the input array from another thread while this method is\n",
        "        copying it. Once process_async() returns, the input can be modified or reused\n",
        "        without waiting for the future. Waiting for the result does not block the\n",
        "        event loop; native processing runs with the GIL released.\n",
        "\n",
        "        If an earlier call left a block pending, the new future waits for that\n",
        "        block and discards its output before submitting its own. Otherwise,\n",
        "        submission happens before `process_async()` returns.\n",
        "\n",
        "        Cancelling the future before submission leaves no new block to process.\n",
        "        After submission, cancelling the future does not cancel the block: processing\n",
        "        continues, but its output is lost. The next process() or process_async() call\n",
        "        waits for that result and discards it before submitting its own block,\n",
        "        preserving the stream's processing history.\n",
        "\n",
        "        Closing or reinitializing the stream after cancellation discards an outstanding\n",
        "        block instead of waiting for its result.\n",
        "\n",
        "        The block length must match `block_size` from initialization, or if\n",
        "        `variable_block_size` was enabled, must be less than or equal to `block_size`.\n",
        "\n",
        "        Raises:\n",
        "            NotInitializedError: If the stream has not been initialized.\n",
        "            AudioConfigMismatchError: If the block size does not match the\n",
        "                configuration.\n",
        "            ProcessingNotAllowedError: If authorization or usage reporting fails, or the\n",
        "                enhancer is closed.\n",
        "            InternalError: If the model failed. The enhancer cannot be used\n",
        "                anymore.\n",
        "            RuntimeError: If no event loop is running, an `initialize()` or\n",
        "                `process()` call is running on this stream, or the future of a\n",
        "                `process_async()` call is not done yet.\n",
        "            ValueError: If the stream is closed, also if that happens before\n",
        "                the future is done.\n",
        "        \"\"\"\n",
        "        ...\n",
    );
    // Unique anchor: the end of BatchEnhancerStream.get_context()'s docstring and close().
    let anchor = "        remains valid after the stream is closed.\n        \"\"\"\n    def close(self) -> None:";
    let content = replace_checked(
        &content,
        anchor,
        &format!(
            "        remains valid after the stream is closed.\n        \"\"\"\n{process_stub}    def close(self) -> None:"
        ),
        1,
        "BatchEnhancerStream.process",
    );
    let process_stub = concat!(
        "    def process(self, audio: npt.NDArray[np.float32]) -> None:\n",
        "        \"\"\"\n",
        "        Processes mono float32 audio without modifying it.\n",
        "\n",
        "        The input must be a 1D NumPy array of mono float32 samples. Read-only and\n",
        "        strided arrays are supported.\n",
        "\n",
        "        The input is left unchanged, and the method returns None. Contiguous arrays\n",
        "        are read directly; strided arrays require a contiguous copy.\n",
        "\n",
        "        The GIL is released during processing. Do not modify the input array from\n",
        "        another thread until this call returns.\n",
        "\n",
        "        Read the result through get_context().\n",
        "\n",
        "        The block length must match `block_size` from initialization, or if\n",
        "        `variable_block_size` was enabled, must be less than or equal to `block_size`.\n",
        "\n",
        "        Raises:\n",
        "            NotInitializedError: If the detector has not been initialized.\n",
        "            AudioConfigMismatchError: If the block size does not match the configuration.\n",
        "            ProcessingNotAllowedError: If authorization or usage reporting fails, or the\n",
        "                session was terminated.\n",
        "            InternalError: If an internal SDK error occurred. This is a bug.\n",
        "                Consider reporting the error to the ai-coustics team.\n",
        "        \"\"\"\n",
        "        ...\n",
    );
    let anchor = "    def get_context(self) -> HandoverDetectorContext:";
    let content = replace_checked(
        &content,
        anchor,
        &format!("{process_stub}{anchor}"),
        1,
        "HandoverDetector.process",
    );
    let content: String = content
        .lines()
        .map(|l| l.trim_end())
        .collect::<Vec<_>>()
        .join("\n")
        + "\n";
    std::fs::write(path, content).unwrap();
}

/// Replaces every occurrence of `anchor`, asserting that there are exactly `expected`.
///
/// Stub patches rely on generated signatures and docstrings. Checking the count makes changes
/// to those anchors fail loudly instead of silently skipping or duplicating a patch.
fn replace_checked(
    content: &str,
    anchor: &str,
    replacement: &str,
    expected: usize,
    what: &str,
) -> String {
    let found = content.matches(anchor).count();
    assert_eq!(
        found, expected,
        "stub anchor for {what} matched {found} time(s), expected {expected}. The generated \
         stub changed, so update the anchor in patch_numpy_methods (stub-gen/src/main.rs). \
         python/aic_sdk/__init__.pyi has been left in its unpatched state.\nAnchor: {anchor:?}"
    );
    content.replace(anchor, replacement)
}

fn patch_numpy_methods(path: &std::path::Path) {
    let mut content = String::new();
    std::fs::File::open(path)
        .unwrap()
        .read_to_string(&mut content)
        .unwrap();

    // Add numpy imports after the existing import block.
    let numpy_imports = "import numpy as np\nimport numpy.typing as npt\n";
    let import_insertion = "import typing\n";
    let content = replace_checked(
        &content,
        import_insertion,
        &format!("{import_insertion}{numpy_imports}"),
        1,
        "numpy imports",
    );

    // Inject process() into Enhancer right before get_context().
    // Anchor: end of initialize() docstring in Enhancer (uses "create separate Enhancer instances.")
    let process_stub = concat!(
        "    def process(self, audio: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:\n",
        "        r\"\"\"\n",
        "        Enhances a mono float32 audio block and returns the processed block.\n",
        "\n",
        "        The input must be a 1D NumPy array of mono float32 samples. Read-only and\n",
        "        strided arrays are supported.\n",
        "\n",
        "        The input is copied and left unchanged. On success, the method returns a new\n",
        "        1D float32 array with the same length. On failure, it raises an exception\n",
        "        instead of returning an audio block.\n",
        "\n",
        "        The GIL is released during processing. Do not modify the input array from\n",
        "        another thread until this call returns.\n",
        "\n",
        "        The block length must match `block_size` from initialization, or if\n",
        "        `variable_block_size` was enabled, must be less than or equal to `block_size`.\n",
        "\n",
        "        Raises:\n",
        "            NotInitializedError: If the enhancer has not been initialized.\n",
        "            AudioConfigMismatchError: If the block size does not match the configuration.\n",
        "            ProcessingNotAllowedError: If authorization or usage reporting fails, or the\n",
        "                session was terminated.\n",
        "            InternalError: If an internal SDK error occurred. This is a bug.\n",
        "                Consider reporting the error to the ai-coustics team.\n",
        "        \"\"\"\n",
        "        ...\n",
    );
    // Unique anchor: the end of Enhancer.initialize()'s docstring + start of get_context().
    let enhancer_anchor = "            >>> enhancer.initialize(config)\n        \"\"\"\n    def get_context(self) -> EnhancerContext:";
    let content = replace_checked(
        &content,
        enhancer_anchor,
        &format!(
            "{enhancer_anchor_prefix}{process_stub}    def get_context(self) -> EnhancerContext:",
            enhancer_anchor_prefix =
                "            >>> enhancer.initialize(config)\n        \"\"\"\n"
        ),
        1,
        "Enhancer.process",
    );

    // Inject the NumPy methods for the dedicated VAD.
    let vad_process_stub = concat!(
        "    def process(self, audio: npt.NDArray[np.float32]) -> None:\n",
        "        r\"\"\"\n",
        "        Processes a mono float32 audio block and updates the VAD prediction.\n",
        "\n",
        "        The input must be a 1D NumPy array of mono float32 samples. Read-only and\n",
        "        strided arrays are supported.\n",
        "\n",
        "        The input is left unchanged, and the method returns None. Contiguous arrays\n",
        "        are read directly; strided arrays require a contiguous copy.\n",
        "\n",
        "        The GIL is released during processing. Do not modify the input array from\n",
        "        another thread until this call returns.\n",
        "\n",
        "        Read the updated prediction through get_context().\n",
        "\n",
        "        When enhancement and VAD run together, pass the original input audio here, not\n",
        "        the enhanced output of Enhancer.process().\n",
        "\n",
        "        The block length must match `block_size` from initialization, or if\n",
        "        `variable_block_size` was enabled, must be less than or equal to `block_size`.\n",
        "\n",
        "        Raises:\n",
        "            NotInitializedError: If the VAD has not been initialized.\n",
        "            AudioConfigMismatchError: If the block size does not match the configuration.\n",
        "            ProcessingNotAllowedError: If authorization or usage reporting fails, or the\n",
        "                session was terminated.\n",
        "            InternalError: If an internal SDK error occurred. This is a bug.\n",
        "                Consider reporting the error to the ai-coustics team.\n",
        "        \"\"\"\n",
        "        ...\n",
    );
    let vad_anchor = "            This method allocates memory and is not real-time safe.\n        \"\"\"\n    def get_context(self) -> VadContext:";
    let content = replace_checked(
        &content,
        vad_anchor,
        &format!(
            "{vad_anchor_prefix}{vad_process_stub}    def get_context(self) -> VadContext:",
            vad_anchor_prefix = "            This method allocates memory and is not real-time safe.\n        \"\"\"\n"
        ),
        1,
        "Vad.process",
    );

    // Inject buffer() into Collector right after initialize().
    let buffer_stub = concat!(
        "    def buffer(self, buffer: npt.NDArray[np.float32]) -> None:\n",
        "        r\"\"\"\n",
        "        Buffers audio for later analysis.\n",
        "\n",
        "        The input must be a 1D NumPy array of mono float32 samples. Read-only and\n",
        "        strided arrays are supported.\n",
        "\n",
        "        The input is left unchanged, and the method returns None. Contiguous arrays\n",
        "        are read directly; strided arrays require a contiguous copy.\n",
        "\n",
        "        The GIL is released during buffering. Do not modify the input array from\n",
        "        another thread until this call returns.\n",
        "\n",
        "        The block length must match `block_size` from initialization, or if\n",
        "        `variable_block_size` was enabled, must be less than or equal to `block_size`.\n",
        "\n",
        "        Args:\n",
        "            buffer: 1D NumPy array of mono float32 samples to be buffered.\n",
        "\n",
        "        Raises:\n",
        "            NotInitializedError: If the collector has not been initialized.\n",
        "            AudioConfigMismatchError: If the buffer shape doesn't match the configured audio settings.\n",
        "\n",
        "        Example:\n",
        "            >>> audio = np.zeros(config.block_size, dtype=np.float32)\n",
        "            >>> collector.buffer(audio)\n",
        "        \"\"\"\n",
        "        ...\n",
    );
    // Unique anchor: end of Collector.initialize()'s docstring.
    let collector_anchor = "            >>> collector.initialize(config)\n        \"\"\"\n";
    let content = replace_checked(
        &content,
        collector_anchor,
        &format!("{collector_anchor}{buffer_stub}"),
        1,
        "Collector.buffer",
    );

    // Inject analyze() into FileAnalyzer right after __new__().
    let analyze_stub = concat!(
        "    def analyze(\n",
        "        self,\n",
        "        audio: npt.NDArray[np.float32],\n",
        "        sample_rate: builtins.int,\n",
        "        step_samples: typing.Optional[builtins.int] = None,\n",
        "    ) -> builtins.list[AnalysisResult]:\n",
        "        r\"\"\"\n",
        "        Analyzes a complete mono audio buffer.\n",
        "\n",
        "        The input must contain mono float32 samples at sample_rate. No channel mixing\n",
        "        is performed. The collector handles resampling to the model's native sample rate.\n",
        "\n",
        "        The analyzer evaluates five-second windows. FileAnalyzer buffers a window starting\n",
        "        at sample 0, runs the analyzer once, resets, then repeats with a window starting\n",
        "        step_samples later. If audio is shorter than or equal to five seconds, it is padded\n",
        "        with silence and a single result is returned. For longer signals, only complete\n",
        "        five-second windows are analyzed after the first window.\n",
        "\n",
        "        Args:\n",
        "            audio: 1D NumPy array of mono float32 samples to analyze.\n",
        "            sample_rate: Sample rate of audio in Hz.\n",
        "            step_samples: Number of samples to advance between analysis results. Defaults\n",
        "                   to the model's window size (no overlap) if None.\n",
        "\n",
        "        Returns:\n",
        "            A list of AnalysisResult values, one per analysis window.\n",
        "\n",
        "        Raises:\n",
        "            AudioConfigUnsupportedError: If the sample rate or step size is unsupported.\n",
        "\n",
        "        Example:\n",
        "\n",
        "            >>> results = analyzer.analyze(audio, 16000)\n",
        "            >>> print(results[0].risk_score)\n",
        "        \"\"\"\n",
        "        ...\n",
    );
    // Unique anchor: end of FileAnalyzer.__new__()'s docstring.
    let file_analyzer_anchor =
        "            >>> analyzer = aic.FileAnalyzer(model, license_key)\n        \"\"\"\n";
    let content = replace_checked(
        &content,
        file_analyzer_anchor,
        &format!("{file_analyzer_anchor}{analyze_stub}"),
        1,
        "FileAnalyzer.analyze",
    );

    // Strip trailing whitespace from every line (ruff won't touch whitespace
    // inside string literals, so docstring blank lines must be cleaned here).
    let content: String = content
        .lines()
        .map(|l| l.trim_end())
        .collect::<Vec<_>>()
        .join("\n")
        + "\n";

    std::fs::File::create(path)
        .unwrap()
        .write_all(content.as_bytes())
        .unwrap();
}

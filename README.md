# CTA: compute-trace-analysis

CTA analyses and compares performance traces from distributed AI/HPC runs, GPU profilers, inference engines and edge power telemetry. It reads the trace formats below, caches them as Parquet, and compares two or more runs (latency, kernels, compute/communication overlap, critical path, network APIs, energy).

Supported inputs: Chakra `.et` / host `.json`, GOAL `.goal` / `.bin`, Nsight Systems (`.sqlite`, `.nsys-rep`), PyTorch Kineto (`.json`, `.json.gz`), Nsight Compute (`.csv`, `.ncu-rep`), TensorRT `trtexec` JSON, Jetson `jtop` JSON, and JAX/XProf (`.trace.json.gz`, `.xplane.pb`, `.pftrace`). Run `cta list` to see every registered trace format, comparison aspect, export format and plot kind, plugins included.

## Install

Linux or macOS with Python 3.12 or newer and a standard C compiler.

```bash
git clone https://github.com/cabhinaba3/compute-trace-analysis.git
cd compute-trace-analysis
pip install -e .
```

Optional extras: `.[viz]` (static Matplotlib PDF/SVG/PNG figures), `.[ncu]` (for `.ncu-rep` binary reports), `.[jax]` (upstream `xprof` tools), `.[all]`, and `.[dev]` for contributing.

The build reads optional environment variables `CTA_BUILD_JOBS` and `CTA_BUILD_DIR`, documented at the top of `hatch_build.py`.

## Use

```bash
cta profile cprofile -o runs/v1 -- python train.py     # record a run
cta compare baseline.json.gz candidate.json.gz         # compare two runs
cta plot baseline.json.gz candidate.json.gz            # draw them (needs `.[viz]`)
```

[Using CTA](docs/usage.md) covers gates, cost estimates, several GPUs, reports and the Python API.

## Extending

Trace formats, wrapper profilers, aspects, plot kinds and export formats are plugins, and the built-in ones register the same way as yours. Decorate a class or function with `cta.register_adapter`, `cta.register_profiler`, `cta.register_aspect`, `cta.register_plot` or `cta.register_writer`, and make the module importable through the `cta.plugins` entry-point group:

```toml
[project.entry-points."cta.plugins"]
my_format = "my_package.cta_format"
```

CTA imports the plugins the first time it looks up a format, aspect, plot kind or export format. `cta/plugins.py` documents the adapter and aspect interfaces, and `cta/table_schemas.py` the shapes of the tables that several adapters share.

## Layout

```
compute-trace-analysis/
  pyproject.toml            package metadata, dependencies, Hatch/Ruff/Mypy/Pytest config
  hatch_build.py            Cython extension build hook for src/cta/
  ci-local.sh               local mirror of .github/workflows/ci.yml (+ --install-hook)
  examples/                 quickstart scripts and a declarative sweep manifest
  src/cta/
    api.py, engine.py       analyze/compare/inspect_trace, and the engine that runs the aspects
    models.py               trace artifacts, run bundles, trial groups, config, report
    plugins.py              the adapter and aspect registries and interfaces
    table_schemas.py        the tables several adapters write and many readers use
    gating.py, diagnosis.py regression gates and bottleneck regimes
    cost.py                 monthly cost of a failed gate
    ingest/                 trace discovery, manifests and the Parquet cache
    profiling/              wrapper profilers (nsys, ncu, tensorrt, jtop, kineto, jax, chakra, cprofile, perf) and TraceRecorder
    adapters/<format>/      one package per trace format (cta, Chakra, GOAL, Kineto, nsys, ncu, JAX, trtexec, jtop)
    analysis/               kernel-name alignment, intervals, step slicing, DAGs, statistics
    aspects/                device, distributed, edge and network comparisons
    export/                 Markdown, JSON, CSV and Matplotlib figures; the terminal view
    viz/                    plot registry, data context, domain plots and Matplotlib renderer
    cli/commands/           one module per command
  tests/
    _fixtures/              programmatic trace builders shared across tests
    unit/                   laid out like src/cta (adapters, analysis, aspects, export, ingest, viz)
    integration/            end-to-end CLI and quickstart tests
```

## Contributing

Issues and pull requests are welcome at <https://github.com/cabhinaba3/compute-trace-analysis>.

Before pushing, run the same checks as CI:

```bash
./ci-local.sh          # ruff, ruff format, mypy and the full test suite
./ci-local.sh --fast   # lint, format and types only
./ci-local.sh --core   # also the clean-venv core-install job
./ci-local.sh --linux  # the test job in an ubuntu:24.04 container (needs Docker running)
./ci-local.sh --install-hook   # run it automatically before every git push
```

Some tests read real profiler captures (Nsight Compute, Nsight Systems, Kineto, JAX, cProfile, trtexec) that are too large for git. They are kept in the Hugging Face dataset [cabhinaba/compute-trace-analysis-traces](https://huggingface.co/datasets/cabhinaba/compute-trace-analysis-traces). `python scripts/fetch_real_traces.py` downloads them into `tests/data_real/` (about 300 MB) and checks each file against the SHA-256 in `tests/real_traces.json`; `ci-local.sh` and CI run it before the tests. Without them those tests are skipped.

Some of these files are read by parsers that trust their input. The cProfile captures go through `pstats`, which loads them with `marshal`, and Python's documentation says not to unmarshal data from an untrusted source. The `.ncu-rep` reports are opened by NVIDIA's native `ncu_report` library. The hash check means every downloaded file is the one the manifest names, so with the manifest on `main` you trust the same people whose code you are running. A branch that changes `tests/real_traces.json` can point the download at other files, though. Read that diff before you fetch on such a branch, or fetch and run the tests in a throwaway container or VM that holds no credentials.

Add a test for a change in behaviour and a line under "Unreleased" in `CHANGELOG.md`. Cython extensions under `src/cta/` are compiled by `pip install`; rebuild with `pip install -e .` after changing `.pyx` files.

## Contributors

- [Abhinaba Chakraborty](https://github.com/cabhinaba3), author and maintainer
- [Claude](https://github.com/claude), Anthropic's AI model

## License

GNU General Public License v2.0. See [LICENSE](LICENSE) and [CITATION.cff](CITATION.cff).

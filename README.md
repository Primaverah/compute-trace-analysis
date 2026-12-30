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

You can [add your own](docs/extending.md) trace formats, profilers, comparisons, plots and export formats.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md).

## License

GNU General Public License v2.0. See [LICENSE](LICENSE) and [CITATION.cff](CITATION.cff).

# CTA: compute-trace-analysis

CTA compares performance traces and shows what changed between two runs.

![One GPT-2 training step at two batch sizes](examples/gpt2_batch_size/plot.png)

*One step of GPT-2 training. After computing, the GPU waits for the last gradients, for about as long with the small batch as with the large one. The traces are generated from the times of real runs, see [the example](examples/gpt2_batch_size/README.md).*

## Install

You need Linux or macOS, Python 3.12 or newer, and a C compiler.

```bash
git clone https://github.com/cabhinaba3/compute-trace-analysis.git
cd compute-trace-analysis
pip install -e ".[viz]"
```

## Use

```bash
cta profile cprofile -o runs/v1 -- python train.py    # record a run, or use traces you have
cta compare runs/v1 runs/v2                           # compare two runs
cta plot runs/v1 runs/v2 --kind topk                  # plot what changed
```

CTA reads traces from PyTorch (Kineto), Nsight Systems, Nsight Compute, JAX, TensorRT, Chakra, GOAL and Jetson (jtop).

## Read more

- [Examples](examples/README.md)
- [Using CTA](docs/usage.md): plots, gates for CI, several GPUs, Python
- [Adding your own formats and plots](docs/extending.md)
- [Contributing](CONTRIBUTING.md)

## License

[GPL-2.0](LICENSE). To cite CTA, see [CITATION.cff](CITATION.cff).

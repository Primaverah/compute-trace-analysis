# ResNet-50 inference in FP32 and FP16

Half precision makes a query three times faster, 0.61 ms instead of 1.92 ms. Which layers gain, and what is left to improve?

```bash
python compare_precisions.py     # writes the timings and out/plot.png
cta compare --manifest compare.yaml
cta plot out/fp32 out/fp16 --kind topk -O table=by_layer --format png
```

![Time saved per layer](plot.png)

The convolutions in `layer1` to `layer4` save almost all of the time. The copies between layers save nothing: they take 0.19 ms in both precisions. That was 9% of the layer time in FP32 and is 19% in FP16, more than any group of layers except `layer3`.

The layers add up to more than the time of a query, because `trtexec` runs slower while it times each layer.

## The manifest

[`compare.yaml`](compare.yaml) lists the runs and the options, so you don't have to repeat them on the command line. It skips the first 20 queries, which are slower, and its gate fails the comparison if FP16 is more than 5% slower than FP32. Add `--out-dir out/report --export markdown,csv` to save the result.

## Where the numbers come from

The timings are generated, so the example needs no GPU or download. They are rounded from real `trtexec` runs with batches of 8 on an RTX 4090, which are public as [`k/trtexec`](https://huggingface.co/datasets/cabhinaba/compute-trace-analysis-traces/tree/main/k/trtexec). The real profiles list about 150 layers each, which are grouped here.

## With your own model

```bash
cta profile tensorrt -o runs/fp32 -- --onnx=model.onnx
```

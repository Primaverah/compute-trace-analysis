# GPT-2 training on two GPUs, large and small batch

Does a smaller batch use the GPUs as well as a large one?

```bash
python compare_batch_sizes.py    # writes the traces and out/plot.png
cta compare out/batch16 out/batch8 --warmup-steps 1
cta plot out/batch16 out/batch8 --warmup-steps 1 --kind timeline -O rank=0 -O steps=0:1 --format png
```

![One training step on the first GPU, for both batches](plot.png)

No. The plot shows one step on one GPU, with compute above and communication below.

The gradients are sent in 13 pieces while the GPU still computes. The last piece is the largest, because it has the word embeddings, and it can only be sent when all the computing is done. The GPU then waits for 13 to 14 ms, whatever the batch size. That is 4% of a step with the large batch (16 sequences of 512 tokens) and 14% with the small one (8 of 256).

Faster kernels would not shorten this wait. A faster link between the GPUs would.

`cta compare` reports the wait as `exposed_comm_ms`, added up over both GPUs and three steps. `--warmup-steps 1` leaves out the first step, which includes a second of start-up.

## Where the numbers come from

The traces are generated, so the example needs no GPU or download. The times are rounded from typical steps of two real PyTorch runs on two RTX PRO 4500 GPUs, which are public as [`l/async_ddp` and `l/async_ddp_b8s256`](https://huggingface.co/datasets/cabhinaba/compute-trace-analysis-traces/tree/main/l).

## With your own training script

```bash
torchrun --nproc_per_node 2 --no-python bash -c 'cta profile kineto -o "runs/batch16/rank$RANK" -- python train.py'
```

Record the second run into another folder, then compare the two. Your script has to mark its steps, see [Several GPUs](../../docs/usage.md#several-gpus).

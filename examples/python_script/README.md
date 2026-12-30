# Two versions of a Python script

`count_orders.py` looks up customers in a list. With `--fast` it uses a set. What got faster, and what does building the set cost?

```bash
cta profile cprofile -o out/list -- python count_orders.py
cta profile cprofile -o out/set -- python count_orders.py --fast
cta compare out/list out/set
cta plot out/list out/set --kind topk -O top_k=2 --format png
```

![Time saved and added per function](plot.png)

`count_known` went from about 100 ms to almost nothing, and `make_lookup` now takes 7 ms to build the set. This was on an Apple M1, so your times will differ.

## Fail when it gets slower

A gate makes `cta compare` exit with code 2, which stops a CI job. Here the slow version is the candidate, so it fails:

```bash
cta compare out/set out/list --gate "total_cpu_ms:10%"
```

## From Python

`python compare_script.py` records both versions, compares them and writes `out/plot.png`.

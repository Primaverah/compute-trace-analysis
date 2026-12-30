# A Chakra trace and two GOAL schedules

You recorded a training run on four GPUs as a Chakra trace and turned it into a GOAL schedule for a network simulator. Does the schedule still describe that run?

```bash
python compare_schedules.py      # writes the trace, two schedules and out/plot.png
cta verify-equivalence out/chakra out/ring_0123.goal
cta verify-equivalence out/chakra out/ring_0213.goal
```

Both schedules pass. They have the same compute time and send the same number of bytes as the trace. But these are totals. The plot shows who sends to whom:

```bash
cta plot out/chakra out/ring_0123.goal out/ring_0213.goal --kind traffic_delta --format png
```

![Data sent between each pair of GPUs](plot.png)

The first schedule passes the data around the GPUs in the order 0, 1, 2, 3, the second in the order 0, 2, 1, 3. That matters if GPUs 0 and 1 are in one machine and 2 and 3 in another. In the second order every message then goes over the network, 6 GB in two steps, and in the first only half of them do. If that network is slower than the links inside a machine, the second schedule takes longer, though both pass the check.

## What to keep in mind

- A Chakra trace only says that an all-reduce took place, not in which order the GPUs passed the data on. CTA draws it in the order of their numbers, so the first panel is an assumption.
- GOAL has no times for messages, so CTA estimates them for a 400 Gb/s network. Don't compare the communication time of a Chakra trace with that of a GOAL schedule.

`cta compare` and `cta plot` also take two Chakra traces or two GOAL schedules.

## Where the numbers come from

The trace and the schedules are made up. Each step computes for 300 ms and then adds up 496 MB of gradients, about the size of GPT-2's.

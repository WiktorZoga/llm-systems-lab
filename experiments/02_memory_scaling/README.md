# Memory: batch and sequence length

What happens to live tensor memory when batch size or sequence length doubles?

Same tiny GPT as the depth baseline: D=128, L=2, H=4, V=50257, context=256.
Naive attention, MPS, FP32, dropout=0. Three repeats of 1000 AdamW steps.
Only B and T change.

| Config | B | T |
|---|---:|---:|
| baseline | 2 | 128 |
| b4 | 4 | 128 |
| t256 | 2 | 256 |

## What was counted

`tensor_bytes` is a synchronized snapshot of live tensors. `driver_bytes` also includes MPS cache and framework allocations. Neither number is peak memory, and these files are not latency measurements. Gradients are cleared before forward. AdamW state appears on the first update and is then reused. The notebook only reads the saved JSON.

## Step 1000

All three repeats stored the same byte counts.

| Config | After forward | After backward |
|---|---:|---:|
| baseline | 194,733,568 bytes (185.71 MiB) | 164,688,128 bytes (157.06 MiB) |
| b4 | 305,110,528 bytes (290.98 MiB) | 217,121,024 bytes (207.06 MiB) |
| t256 | 307,307,008 bytes (293.07 MiB) | 217,121,024 bytes (207.06 MiB) |

Doubling B or T increased the live-tensor snapshot. It did not double it. At this step, b4 and t256 have the same after-backward count and different after-forward counts.

[Full analysis](analysis.ipynb)

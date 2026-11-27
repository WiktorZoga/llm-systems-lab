# Naive attention vs SDPA

Does PyTorch SDPA change the time or the memory of this GPT, and is that the same thing as FlashAttention?

Checked-in results are M4 / MPS / FP32. SDPA uses the math backend when autograd is on. That path keeps the attention matrix for backward. It is not a FlashAttention result.

The notebook is the full write-up and only reads saved JSON: [analysis.ipynb](analysis.ipynb).

## Whole model, short context

B=2, D=128, L=2, H=4, V=50257. T=64, 128, and 256. Three repeats. Naive ran before SDPA in every repeat.
Forward includes the loss and leaves autograd on. `forward_backward` adds backward. `optimizer_step` also clears gradients and runs AdamW.

There is no consistent speedup across those repeats. At T=256, naive holds 0.625 MiB more live tensor memory: 0.5 MiB of model masks plus 0.125 MiB of boolean masks saved for backward. Driver allocations match.

## Longer sequences, smaller vocabulary

T=256, 512, and 1024, with V=4096 and context=1024, so the LM head is a smaller share of the work. This series is separate from the short-context timings. It compares forward plus loss with autograd on and off. There is no backward pass and no optimizer step here, and it is not token-by-token generation.

At T=1024, SDPA without autograd was 2.55–2.61× faster by mean time across three repeats. With autograd, the two versions took almost the same time. T=512 varied more between runs.

At T=1024, the forward snapshot retained 164.09 MiB (naive) and 162.09 MiB (SDPA) with autograd. Without autograd, both retained 32 MiB. Those snapshots are memory still held after the call, not temporary peaks.

## Attention alone

Causal attention on Q, K, and V only. B=2, H=4, head dimension 32. T=512, 1024, and 2048. No projections, LM head, loss, or optimizer. Repeat 2 runs SDPA first. Outputs and Q/K/V gradients are checked before timing.

At T=2048, SDPA is 8.82–9.84× faster by mean time without autograd (9.39–12.36× by median). Forward plus backward improves only 1.07–1.11× by mean. Smaller shapes vary more. All samples are kept.

For backward, both versions save 134 MiB of extra storage: a 128 MiB attention matrix and 6 MiB of Q/K/V copies. Naive also saves its preallocated 4 MiB mask. This is an attention-core result, not the speedup of a whole GPT training step.

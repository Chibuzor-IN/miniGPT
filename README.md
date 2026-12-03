# miniGPT

miniGPT is a decoder-only transformer I built from scratch in PyTorch to understand how LLMs work and how to make them fast at inference time. It doesn't use `nn.MultiheadAttention` or any Hugging Face model code. Attention, the transformer blocks, positional embeddings, the training loop and generation are all written by hand.

The model has 11.1M parameters: 6 layers, 6 heads, 384-dim embeddings and a 1024-token context, with a character-level tokenizer. I trained it on a 20 MB slice of TinyStories, where it reaches a validation loss of 0.76:

```
Once upon a time, there was a little girl named Lily. She loved to play with her mom
and dad wanted to play with her mom. One day, Lily went to the park with her mom...
```

## Implementation

The base model follows Andrej Karpathy's video [Let's build GPT: from scratch, in code, spelled out](https://www.youtube.com/watch?v=kCc8FmEb1nY). Like the video, I started with a bigram language model and grew it into a full GPT-style architecture: token and positional embeddings, stacked pre-norm transformer blocks with causal multi-head self-attention and feed-forward layers, residual connections, and a final projection to the vocabulary.

Then I wrote a KV cache from scratch. Generation is split into a prefill pass, which processes the whole prompt and fills each layer's key/value cache, and a decode step, which processes only the newest token and attends over the cached keys and values. Once the sequence grows past the context window, the cache is invalidated and rebuilt. With greedy decoding, the cached path produces exactly the same output as the uncached one, including past the window boundary.

To find out where time was going, I added `torch.profiler` annotations around each stage (QKV projection, attention scoring, cache access, cache update) and built a benchmark harness. It times with CUDA events, so GPU work that runs asynchronously is counted correctly, and it reports prefill latency separately from per-token decode latency, with p90 and p95 figures. The CUDA traces showed redundant work in the attention layer, where each head ran its own projections and matmuls. I replaced the per-head modules with a single fused QKV projection and batched all heads into one set of matmuls. That cut the number of kernel launches and made a full-context forward pass 1.8× faster.

## Performance

Measured on an RTX 5090 with PyTorch 2.13 in FP32, at batch size 1. Each generation run produces 971 tokens from a 53-character prompt, which fills the context window.

| | |
|---|---|
| Generation with KV cache | **1,063 tok/s** |
| Generation without cache | 759 tok/s |
| Prefill (53 tokens) | 1.34 ms |
| Decode per token (mean / p95) | 0.99 ms / 1.12 ms |
| Forward pass, 1024 tokens: per-head attention → vectorised | 3.28 ms → **1.80 ms** |
| Training throughput (batch 8 × 1024) | ~206k tok/s |

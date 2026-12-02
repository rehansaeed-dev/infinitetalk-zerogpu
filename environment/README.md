# Known-working environment snapshot

This directory records one deployment that ran, with package versions pinned to that snapshot. It is not a universal lockfile and it is not a promise that a future ZeroGPU image will accept the same set.

## What has to agree

Python, Torch, the CUDA wheel tag, FlashAttention, xFormers, and the platform ABI have to be built for the same interpreter and the same GPU architecture. A wheel compiled for another Python or another CUDA major version can install and then fail at import. Native extensions are not portable across those boundaries.

The snapshot below was recorded as:

| Component | Version |
| --- | --- |
| Python | 3.12.12 |
| Gradio | 6.30.0 |
| Torch | 2.12.1 |
| torchvision | 0.27.1 |
| torchaudio | 2.11.0 |
| Transformers | 5.20.2 |
| optimum-quanto | 0.2.7 |
| kernels | 0.17.2 |
| xfuser | 0.4.1 |
| FFmpeg | system package, see `packages.txt` |

FlashAttention and xFormers have to match that Torch build. This snapshot does not pin a wheel URL. The historical deployment used these build identities:

- FlashAttention 2.8.3, cp312, Torch 2.12 / CUDA 13 build family
- xFormers 0.0.34+3da0fc92.d20260528, cp39-abi3, Torch 2.12 / CUDA 13 build family

Those identities record what ran. They are not guaranteed to remain available or to load on a future ZeroGPU image. `spaces` stays platform-managed and is not listed in the requirements file.

## Platform-managed pieces

`spaces` is omitted from `requirements-space.snapshot.txt`. ZeroGPU installs and versions that package. Pinning it in the Space requirements can fight the platform runtime.

Import order matters. `import spaces` happens before `import torch`. Model objects are constructed at module scope, and `.to("cuda")` at module scope is how tensors are registered for packing. Under emulation that call does not mean a physical GPU is attached to the parent process.

A real GPU is allocated only when a function decorated with `@spaces.GPU` is called. The decorator is effect-free outside ZeroGPU, which is useful for local imports and misleading if you treat a local import as a hardware test.

`torch.compile` is not supported in the normal ZeroGPU worker. Ahead-of-time Inductor (AoTI) is the supported compilation direction, and it has to be built as a separate artifact. This case study does not ship a compiled graph.

FFmpeg is required for the final media mux. Decoding and encoding stay off the GPU reservation; pixels are copied back to CPU first.

## What this snapshot does not prove

Local CPU tests do not prove that a Space builds or that a GPU worker can restore the packed tensors. Hub revisions for a real deployment should be pinned. The hardware names, VRAM sizes, and quota multipliers on the public ZeroGPU page can change. Read the official documentation before deploying:

https://huggingface.co/docs/hub/spaces-zerogpu

As checked on 2026-12-02, that page described `large` as the smaller allocation (half a Blackwell-generation card, 48 GB, 1× quota) and `xlarge` as the larger allocation (full card, 96 GB, 2× quota). Those numbers are documentation, not constants in the router.

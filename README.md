# InfiniteTalk on ZeroGPU: an engineering case study

A CPU-testable case study of how a large audio-driven avatar pipeline was adapted to Hugging Face ZeroGPU, covering fork-safe startup, quantized tensor packing, capacity routing, and privacy-safe timings.

This repository is an independent study. It is not a distribution of InfiniteTalk, and it is not affiliated with or endorsed by the upstream maintainers. Model code, checkpoints, and media are not included. Upstream projects and licenses are listed in `NOTICE.md`.

## Problem

ZeroGPU does not give a Space a persistent GPU. The parent process starts on CPU, may run for a long time, and must later be forkable. A real GPU appears only inside a decorated call, then goes away. A 14B-class audio-driven video pipeline is large enough that startup order, quantization metadata, VAE decode memory, and the number of seconds requested from the scheduler all decide whether a visitor is admitted.

## What was engineered

The historical deployment separated ten problems that a normal single-process GPU server folds together:

1. Import and parent-process lifecycle constraints, including `import spaces` before Torch.
2. Module-level model construction and emulated `.to("cuda")` registration.
3. A fork-safe quantization import that suppresses an optional CUDA probe and restores it afterward.
4. Packing the physical leaves of a quantized tensor without discarding scale or dtype metadata, including shared parameters.
5. Three deployment profiles: INT8 DiT with FP8 text and a BF16 low-rank speed adapter, BF16 with that adapter, and dense BF16 at 40 steps.
6. Routing between the smaller (`large`) and larger (`xlarge`) allocations.
7. Dynamic duration reservations, with a configurable quota multiplier.
8. VAE decoder memory pressure, which is why 720p stopped using the smaller allocation after a decode failure.
9. Stage timings for cold start, packing, worker restoration, and inference.
10. A hard split between owner observations and anything public CI actually runs.

The package `zerogpu_case_study` reimplements that control logic with fakes. It does not load the avatar model.

## ZeroGPU lifecycle

```text
container startup on CPU
    -> import spaces
    -> download pinned artifacts
    -> construct/quantize models
    -> module-scope CUDA registration under emulation
    -> ZeroGPU packs tensors
    -> UI becomes ready without a real allocated GPU
    -> request chooses size and duration
    -> decorated call allocates/forks worker
    -> tensors restored to VRAM
    -> inference
    -> pixels copied to CPU for encoding
    -> activations/request caches cleared
    -> GPU allocation released
```

A warm worker may then serve another request. Restoration timing for that reuse can be zero. The validator in `lifecycle.py` accepts `warm_worker_reuse` only after `gpu_release`, and it rejects Torch imported before `spaces`.

## Why startup differs from a persistent GPU server

On a persistent server, importing Torch and moving a model to CUDA just allocates VRAM in the same process that will call the model. On ZeroGPU the parent must stay fork-safe. An import-time CUDA probe can register a bad-fork handler before any worker exists. Module-scope `.to("cuda")` is a registration hook under emulation, not a transfer onto a card the parent holds. The platform packs the registered storages, and a later worker restores them. Decoding the video and muxing it with FFmpeg happen after pixels are back on the CPU, outside the GPU reservation.

## Experiment matrix

These are deployment experiments. They are not quality-equivalent models, and INT8 is not claimed to be faster or visually identical.

| Profile | DiT | Text encoder | Speed adapter | Sampling | 480p route | 720p route |
| --- | --- | --- | --- | --- | --- | --- |
| `int8-lightning` | INT8 | FP8 | BF16 low-rank residual | four-step | `large` | `xlarge` |
| `bf16-lightning` | BF16 | BF16 | enabled | four-step experiment | `xlarge` | `xlarge` |
| `bf16-base` | BF16 | BF16 | none | native 40-step baseline | `xlarge` | `xlarge` |

The profile table is data in `profiles.py`. Routing reads it instead of scattering precision checks through the call path.

## Quantized packing and fork safety

`quant_compat.py` is dependency-injected:

- While a quantization package is imported, `cuda.is_available` is temporarily forced false, then restored on success and on exception.
- A quantized wrapper is rebuilt from its flatten metadata. Only the data and scale leaves are moved. The wrapper's own `.to` is not called.
- Parameters that are the same object stay one object after packing.
- A fork probe reads a bad-fork flag through an injected child runner and refuses to run if CUDA initialization is already observed.

This boundary existed because an import-time CUDA probe could mark the parent unsafe before ZeroGPU forked a worker, and because a generic quantized `.to("cuda")` could replace the wrapper with a metadata-free tensor. That is a description of the failure that motivated the helper. It is not a claim about every Quanto or Spaces release.

## Capacity routing

`large` means the smaller allocation. `xlarge` means the larger one. For the quantized profile, 480p stays on `large`. 720p goes directly to `xlarge` because a smaller allocation was observed to finish 720p sampling and then fail in the VAE decoder. The optional `auto` policy may try `large` once for that 720p case and retry on `xlarge` only after a recognized memory failure. The exact geometry is cached. Queue, quota, timeout, invalid-input, and other runtime errors are not retried. A retry is a second admission. It does not reduce quota use.

VRAM and quota figures are not constants in the router. As checked on 2026-12-02, the ZeroGPU documentation described `large` as 48 GB at 1× quota and `xlarge` as 96 GB at 2× quota on the then-current Blackwell-generation card. Confirm the live table before relying on it: https://huggingface.co/docs/hub/spaces-zerogpu

## Dynamic reservation and quota planning

`reservations.gpu_duration` has the callable shape expected by `@spaces.GPU(duration=gpu_duration)`. The estimate uses resolution, frame rate, duration, sampling steps, denoiser evaluations per step, temporal windows, a fixed overhead, and a safety headroom. More work cannot produce a smaller reservation, and the result is never clipped to look admissible.

Two owner observations anchor the seed: about 96.0 seconds at 20 steps and about 169.3 seconds at 40 steps, both for a one-second 720p dense BF16 base run. An exact match is labeled `historical-owner-observation`. Every other shape is labeled `extrapolated-from-historical-seed`. Quota-equivalent seconds are reservation seconds times a caller-supplied multiplier. The 2× factor for `xlarge` is available as `platform_quota_multiplier`, dated 2026-12-02, and is not buried in the formula.

## Cold-start and restoration observability

`timing.py` records dependency import, artifact download, checkpoint read, dtype conversion, model construction, emulated CUDA registration, ZeroGPU packing, the allocation call, worker CUDA init, tensor restoration, conditioning, denoising, VAE decode, encoding, and cleanup. Durations use `time.perf_counter`. Timestamps are UTC. Startup stages may overlap and the report refuses to sum them. A missing SDK timing is null. A reused worker can record zero new restoration. The JSON schema keeps stage names, durations, the profile id, resolution, frame count, and success or failure. Prompts, paths, repository ids, tokens, and raw exception text are rejected.

## Known-working environment snapshot

`environment/README.md` records Python 3.12.12, Gradio 6.30.0, Torch 2.12.1, and the related library versions that were known to load together. `spaces` is intentionally absent from the requirements file. Treat that directory as a dated snapshot, then read the current ZeroGPU docs before deploying.

## Minimal lifecycle example

`examples/zerogpu_probe_app.py` imports `spaces` before Torch, builds a one-parameter module at import time, calls `.to("cuda")` at module scope, and registers two decorated functions with one dynamic duration callback. It does not download a model and it does not run InfiniteTalk. The comment at the top of the file says the same thing. CI audits the import order by reading the file. CI does not execute it.

## Evidence

| Claim | Where it stands |
| --- | --- |
| Several ZeroGPU Space variants were built and both quantized and BF16 profiles were exercised | Historical owner observation. Not reproduced in this repository. |
| Fork-safety and quantized leaf packing were tested on the deployment | Historical owner observation. This repository tests the same control flow with fakes. |
| 720p sampling fit a smaller allocation and VAE decode did not | Historical owner observation. The public router encodes that route. It does not measure VRAM. |
| Larger-allocation routing and startup/restoration timers were instrumented | Historical owner observation. Public tests cover the router and the sanitized timer. |
| Quantized packed footprint about 29.1 GB, dense BF16 packed tensors about 52.4 GB | Historical owner observations. Not CI benchmarks. |
| Lifecycle order, import audit, fake quantization behavior, routing, reservations, and timing JSON | Covered by CPU tests in this repository. |
| Real InfiniteTalk generation, visual or lip-sync quality, speedup, live queue behavior, live quota admission, GPU memory, and current Torch/Quanto/Spaces compatibility | Not demonstrated by public CI. Still requires a live ZeroGPU validation. |

## Failure modes and lessons learned

- Importing Torch, or a library that probes CUDA, before `spaces` can make the parent unsafe to fork. The lifecycle audit fails that order.
- Calling `.to("cuda")` on a quantized wrapper can drop the scale and dtype. Pack the leaves and rebuild the wrapper.
- The platform caches `@spaces.GPU` by function identity. The smaller and larger allocations need two functions.
- A 720p denoiser pass fitting in memory does not mean the VAE decoder will. The quantized profile routes 720p to `xlarge` for that reason, not because every future 720p workload must.
- Retrying a quota, queue, or timeout error spends another admission decision and does not give quota back.
- A static long `duration` can reject visitors whose remaining quota would have covered the real run. The callable reservation is there so the request tracks the work.
- Overlapping startup timers look larger if they are added. The report keeps them separate.
- A warm worker reporting zero restoration is a success for that request and a bad cold-start metric if it is the only sample you keep.
- `torch.compile` in the normal worker is the wrong tool. AoTI has to be produced separately, and this repository does not do that.

## Reproduction boundaries

CPU tests check pure functions and fakes. They do not allocate a GPU, import Torch, or download weights. Reproducing a Space means pinning Hub revisions, matching the Python/Torch/CUDA/FlashAttention/xFormers ABI, letting the platform provide `spaces`, and confirming the current size and quota table. Placeholder repository ids, when a deployment needs them, should look like `OWNER_OR_ORG/MODEL_REPO`.

## Privacy and third-party materials

No prompts, media, logs, signed URLs, tokens, or private Space identifiers are stored. Timing export rejects those fields. Third-party code is linked, not vendored. See `NOTICE.md`.

## Limitations

- There is no guaranteed performance, no quality parity between INT8, the four-step adapter, and dense BF16, and no universal ZeroGPU compatibility.
- 720p does not always require a particular capacity. The route records one observed VAE failure.
- Quantization is not automatically a speedup.
- Passing the CPU tests does not mean the deployed hardware will behave the same way.
- The reservation seed is a two-point historical fit plus a shape heuristic. Extrapolations are labeled and are not measurements.
- Platform VRAM, queue policy, and quota multipliers change. The figures cited above were checked on 2026-12-02.

## License and upstream acknowledgements

Original case-study code is MIT, copyright Rehan Saeed. InfiniteTalk, Wan, LightX2V, optimum-quanto, and ZeroGPU remain under their own terms. Acknowledgements and links are in `NOTICE.md`.

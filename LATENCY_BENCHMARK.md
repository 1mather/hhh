# Checkpoint-free UWM latency benchmark

From the repository root, run:

```bash
./run_latency.sh
```

The first invocation creates `.venv-latency`, installs the minimal pinned
environment, and runs the benchmark. Later invocations reuse that environment.
If Python 3.10/3.11 is not already available, the wrapper downloads the official
`uv` installer from `https://astral.sh/uv/install.sh` into the repository-local
`.latency-tools/` directory and uses it to provision Python 3.10. Set
`UWM_LATENCY_AUTO_BOOTSTRAP_UV=0` to disable that behavior.
The default command uses fixed synthetic tensor shapes for the local latency
comparison: batch size 1, AMP-FP16, two views, two observation frames,
224×224 model input, 19 actions, 10-step joint DDIM sampling, 100 warm-up
calls, and 1,000 measured calls.

No UWM checkpoint, SDXL VAE checkpoint, or dataset is downloaded. The benchmark
uses the official `UnifiedWorldModel` and sampling methods, but injects a
random-weight ResNet18 observation encoder with the same architecture and
declares the latent shape directly. Dense inference latency does not depend on
the learned weight values.

It does not initialize LIBERO, DROID, a simulator, a dataloader, or a rollout
environment.

## Sampling modes

```bash
# A+V query (default)
./run_latency.sh --mode joint

# Official deployed marginal-action path (A only)
./run_latency.sh --mode action
```

`joint` calls `sample_joint()` and returns actions plus a future visual latent.
`action` calls `sample_marginal_action()` and returns actions only.

## What is timed

The default `--scope full` measurement includes:

- resident synthetic uint8 observations;
- resize, center crop, and normalization;
- a random-weight ResNet18 observation encoder;
- the official UWM denoiser and DDIM scheduler operations.

It excludes dataset I/O, host-to-device transfer, checkpoint loading, VAE RGB
decoding, and output transfer back to the CPU. UWM predicts a visual latent
during `sample_joint()`; it does not decode that latent to RGB in the online
query.

Both synchronized wall-clock and CUDA Event measurements are reported. The JSON
file under `latency_results/` contains environment metadata and every raw timing
sample.

To isolate only the DiT/DDIM core:

```bash
./run_latency.sh --scope denoiser
```

Do not present `--scope denoiser` as complete model-query latency.

## Optional `torch.compile`

The default benchmark uses upstream-style eager execution. To test an optimized
denoiser separately:

```bash
./run_latency.sh --scope denoiser --compile --warmup 100 --runs 100
```

This compiles `noise_pred_net` with `torch.compile(mode="reduce-overhead")`.
Compilation happens during warm-up and is excluded from measured samples. The
first warm-up can take several minutes. A lightweight adapter moves the
upstream scheduler's CPU timestep onto the GPU before entering the compiled
module, allowing the denoiser graph itself to remain CUDA-only. Keep eager and
compiled results labeled separately because the UWM paper and released
evaluation code do not specify `torch.compile`.

## Environment controls

The benchmark pins the upstream software generation:

- Python 3.10 or 3.11;
- PyTorch 2.2.2 and torchvision 0.17.2;
- CUDA 12.1 PyTorch wheels on Linux;
- the minimal versions listed in `requirements-latency.txt`.

The NVIDIA host needs a compatible driver, but not a separately installed CUDA
toolkit. Override environment discovery when needed:

```bash
UWM_LATENCY_PYTHON=/path/to/python3.10 ./run_latency.sh
UWM_LATENCY_VENV=/path/to/venv ./run_latency.sh
UWM_LATENCY_REINSTALL=1 ./run_latency.sh
```

For a non-comparable CPU plumbing check:

```bash
./run_latency.sh --device cpu --dtype fp32 --smoke-test
```

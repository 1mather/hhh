#!/usr/bin/env python3
"""Synthetic, checkpoint-free latency benchmark for the official UWM model.

The benchmark injects an observation encoder with the same ResNet18 architecture
as upstream UWM but random weights. It declares the SDXL latent shape directly,
because online ``sample_joint`` predicts latents and does not call the VAE.
"""

from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import json
import os
import platform
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

# Nothing in this benchmark should fetch model weights.
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import torch
import torch.nn as nn
import torchvision
import torchvision.transforms.functional as tvf

from models.common.vision import get_resnet
from models.uwm.uwm import UnifiedWorldModel


REPO_DIR = Path(__file__).resolve().parents[1]

DEFAULT_SHAPES: dict[str, int] = {
    "num_views": 2,
    "obs_frames": 2,
    "input_height": 128,
    "input_width": 128,
    "resize_height": 240,
    "resize_width": 240,
    "crop_size": 224,
    "future_frames": 2,
    "action_len": 19,
    "action_dim": 7,
    "num_registers": 8,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Benchmark official UWM sampling with synthetic inputs and random "
            "weights. No checkpoint or dataset is downloaded."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--mode",
        choices=("joint", "action"),
        default="joint",
        help="joint returns A+V latent; action is upstream marginal-action sampling.",
    )
    parser.add_argument(
        "--scope",
        choices=("full", "denoiser"),
        default="full",
        help="full includes uint8 preprocessing and ResNet18; denoiser uses cached features.",
    )
    parser.add_argument("--device", choices=("cuda", "cpu", "mps"), default="cuda")
    parser.add_argument(
        "--dtype",
        choices=("fp16", "bf16", "fp32"),
        default="fp16",
        help="fp16/bf16 use one persistent AMP autocast context.",
    )
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--warmup", type=int, default=100)
    parser.add_argument("--runs", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--num-inference-steps", type=int, default=10)
    parser.add_argument("--num-train-steps", type=int, default=100)
    parser.add_argument("--embed-dim", type=int, default=768)
    parser.add_argument("--timestep-embed-dim", type=int, default=512)
    parser.add_argument("--depth", type=int, default=12)
    parser.add_argument("--num-heads", type=int, default=12)
    parser.add_argument("--mlp-ratio", type=float, default=4.0)
    parser.add_argument("--latent-channels", type=int, default=4)
    parser.add_argument("--latent-patch-t", type=int, default=2)
    parser.add_argument("--latent-patch-h", type=int, default=4)
    parser.add_argument("--latent-patch-w", type=int, default=4)
    parser.add_argument(
        "--compile",
        dest="compile_model",
        action="store_true",
        help="Compile the UWM noise-prediction network before timing.",
    )
    parser.add_argument(
        "--compile-mode",
        choices=("default", "reduce-overhead", "max-autotune"),
        default="reduce-overhead",
        help="torch.compile mode; only used with --compile.",
    )
    parser.add_argument(
        "--allow-tf32",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Allow TF32 for FP32 matmuls/convolutions.",
    )
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Use a tiny model and two queries to validate plumbing; not a benchmark.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="JSON destination; defaults to latency_results/<timestamp>.json.",
    )

    for name in (
        "num_views",
        "obs_frames",
        "input_height",
        "input_width",
        "resize_height",
        "resize_width",
        "crop_size",
        "future_frames",
        "action_len",
        "action_dim",
        "num_registers",
    ):
        parser.add_argument(
            f"--{name.replace('_', '-')}",
            dest=name,
            type=int,
            default=None,
            help=f"Override the synthetic benchmark's {name}.",
        )
    return parser.parse_args()


def resolve_config(args: argparse.Namespace) -> dict[str, Any]:
    config: dict[str, Any] = dict(DEFAULT_SHAPES)
    for name in DEFAULT_SHAPES:
        value = getattr(args, name)
        if value is not None:
            config[name] = value
    config.update(
        {
            "mode": args.mode,
            "scope": args.scope,
            "device": args.device,
            "dtype": args.dtype,
            "batch_size": args.batch_size,
            "warmup": args.warmup,
            "runs": args.runs,
            "seed": args.seed,
            "num_inference_steps": args.num_inference_steps,
            "num_train_steps": args.num_train_steps,
            "embed_dim": args.embed_dim,
            "timestep_embed_dim": args.timestep_embed_dim,
            "depth": args.depth,
            "num_heads": args.num_heads,
            "mlp_ratio": args.mlp_ratio,
            "latent_channels": args.latent_channels,
            "latent_patch_shape": [
                args.latent_patch_t,
                args.latent_patch_h,
                args.latent_patch_w,
            ],
            "compile": args.compile_model,
            "compile_mode": args.compile_mode,
            "allow_tf32": args.allow_tf32,
            "smoke_test": args.smoke_test,
        }
    )
    config["latent_height"] = config["crop_size"] // 8
    config["latent_width"] = config["crop_size"] // 8

    if args.smoke_test:
        config.update(
            {
                "input_height": 64,
                "input_width": 64,
                "resize_height": 64,
                "resize_width": 64,
                "crop_size": 64,
                "future_frames": 2,
                "action_len": 4,
                "num_registers": 2,
                "warmup": 1,
                "runs": 2,
                "num_inference_steps": 2,
                "embed_dim": 96,
                "timestep_embed_dim": 64,
                "depth": 2,
                "num_heads": 4,
                "mlp_ratio": 2.0,
                "latent_height": 8,
                "latent_width": 8,
            }
        )

    positive_names = (
        "num_views",
        "obs_frames",
        "input_height",
        "input_width",
        "resize_height",
        "resize_width",
        "crop_size",
        "future_frames",
        "action_len",
        "action_dim",
        "batch_size",
        "runs",
        "num_inference_steps",
        "num_train_steps",
        "embed_dim",
        "timestep_embed_dim",
        "depth",
        "num_heads",
        "latent_channels",
    )
    bad = [name for name in positive_names if config[name] <= 0]
    if bad:
        raise ValueError(f"These settings must be positive: {', '.join(bad)}")
    if config["warmup"] < 0 or config["num_registers"] < 0:
        raise ValueError("warmup and num_registers must be non-negative")
    if config["embed_dim"] % config["num_heads"] != 0:
        raise ValueError("embed_dim must be divisible by num_heads")

    pt, ph, pw = config["latent_patch_shape"]
    latent_shape = (
        config["future_frames"],
        config["latent_height"],
        config["latent_width"],
    )
    patch_shape = (pt, ph, pw)
    if any(size % patch != 0 for size, patch in zip(latent_shape, patch_shape)):
        raise ValueError(
            f"latent T/H/W {latent_shape} must be divisible by patch {patch_shape}"
        )

    visual_tokens = (
        config["num_views"]
        * (config["future_frames"] // pt)
        * (config["latent_height"] // ph)
        * (config["latent_width"] // pw)
    )
    config["visual_tokens"] = visual_tokens
    config["total_denoiser_tokens"] = (
        config["action_len"] + visual_tokens + config["num_registers"]
    )
    return config


class RandomResNetObservationEncoder(nn.Module):
    """Upstream-equivalent ResNet18 encoder without pretrained weights."""

    def __init__(self, config: dict[str, Any]):
        super().__init__()
        self.config = config
        self.rgb_keys = [f"view_{index}" for index in range(config["num_views"])]
        self.model = get_resnet(
            "resnet18",
            config["embed_dim"],
            weights=None,
            replace_batch_norm=True,
        )
        self.register_buffer(
            "image_mean",
            torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1),
            persistent=False,
        )
        self.register_buffer(
            "image_std",
            torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1),
            persistent=False,
        )

    def feat_dim(self) -> int:
        return (
            self.config["num_views"]
            * self.config["obs_frames"]
            * self.config["embed_dim"]
        )

    def latent_img_shape(self) -> tuple[int, ...]:
        return (
            self.config["num_views"],
            self.config["latent_channels"],
            self.config["future_frames"],
            self.config["latent_height"],
            self.config["latent_width"],
        )

    def encode_curr_obs(self, obs_dict: dict[str, torch.Tensor]) -> torch.Tensor:
        images = torch.stack([obs_dict[key] for key in self.rgb_keys], dim=1)
        batch, views, frames, height, width, channels = images.shape
        if channels != 3:
            raise ValueError(f"Expected RGB input, received {channels} channels")
        images = (
            images.permute(0, 1, 2, 5, 3, 4)
            .reshape(batch * views * frames, channels, height, width)
            .float()
            .div_(255.0)
        )
        images = tvf.resize(
            images,
            [self.config["resize_height"], self.config["resize_width"]],
            antialias=True,
        )
        images = tvf.center_crop(
            images, [self.config["crop_size"], self.config["crop_size"]]
        )
        images = (images - self.image_mean) / self.image_std
        features = self.model(images)
        return features.reshape(batch, views * frames * self.config["embed_dim"])


class CachedFeatureObservationEncoder(nn.Module):
    """Encoder used to isolate the DiT/DDIM core from image preprocessing."""

    def __init__(self, config: dict[str, Any]):
        super().__init__()
        self.config = config

    def feat_dim(self) -> int:
        return (
            self.config["num_views"]
            * self.config["obs_frames"]
            * self.config["embed_dim"]
        )

    def latent_img_shape(self) -> tuple[int, ...]:
        return (
            self.config["num_views"],
            self.config["latent_channels"],
            self.config["future_frames"],
            self.config["latent_height"],
            self.config["latent_width"],
        )

    def encode_curr_obs(self, obs_dict: dict[str, torch.Tensor]) -> torch.Tensor:
        return obs_dict["cached_features"]


def make_model_and_input(
    config: dict[str, Any], device: torch.device
) -> tuple[UnifiedWorldModel, dict[str, torch.Tensor]]:
    if config["scope"] == "full":
        obs_encoder: nn.Module = RandomResNetObservationEncoder(config)
        obs_dict = {
            f"view_{index}": torch.randint(
                0,
                256,
                (
                    config["batch_size"],
                    config["obs_frames"],
                    config["input_height"],
                    config["input_width"],
                    3,
                ),
                dtype=torch.uint8,
                device=device,
            )
            for index in range(config["num_views"])
        }
    else:
        obs_encoder = CachedFeatureObservationEncoder(config)
        obs_dict = {
            "cached_features": torch.randn(
                config["batch_size"],
                obs_encoder.feat_dim(),
                dtype=torch.float32,
                device=device,
            )
        }

    model = UnifiedWorldModel(
        action_len=config["action_len"],
        action_dim=config["action_dim"],
        obs_encoder=obs_encoder,
        embed_dim=config["embed_dim"],
        timestep_embed_dim=config["timestep_embed_dim"],
        latent_patch_shape=tuple(config["latent_patch_shape"]),
        depth=config["depth"],
        num_heads=config["num_heads"],
        mlp_ratio=config["mlp_ratio"],
        qkv_bias=True,
        num_registers=config["num_registers"],
        num_train_steps=config["num_train_steps"],
        num_inference_steps=config["num_inference_steps"],
        beta_schedule="squaredcos_cap_v2",
        clip_sample=True,
    )
    return model.to(device).eval(), obs_dict


class DeviceTimestepAdapter(nn.Module):
    """Keep scheduler timesteps outside the compiled CUDA-only graph."""

    def __init__(
        self,
        module: nn.Module,
        num_train_steps: int,
        device: torch.device,
    ):
        super().__init__()
        self.module = module
        self.register_buffer(
            "timestep_values",
            torch.arange(num_train_steps, dtype=torch.long, device=device),
            persistent=False,
        )

    def _prepare(
        self,
        timestep: torch.Tensor,
        batch_size: int,
    ) -> torch.Tensor:
        if timestep.device == self.timestep_values.device:
            prepared = timestep.to(dtype=torch.long)
        elif timestep.numel() == 1:
            prepared = self.timestep_values[int(timestep.item())]
        else:
            prepared = timestep.to(
                device=self.timestep_values.device,
                dtype=torch.long,
            )
        if prepared.ndim == 0:
            prepared = prepared.expand(batch_size)
        return prepared

    def forward(
        self,
        global_cond: torch.Tensor,
        action: torch.Tensor,
        action_t: torch.Tensor,
        next_obs: torch.Tensor,
        next_obs_t: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        action_t = self._prepare(action_t, action.shape[0])
        next_obs_t = self._prepare(next_obs_t, next_obs.shape[0])
        return self.module(
            global_cond,
            action,
            action_t,
            next_obs,
            next_obs_t,
        )


def compile_denoiser(
    model: UnifiedWorldModel, config: dict[str, Any]
) -> UnifiedWorldModel:
    if not config["compile"]:
        return model
    if not hasattr(torch, "compile"):
        raise RuntimeError("--compile requires PyTorch with torch.compile support")
    compiled_denoiser = torch.compile(
        model.noise_pred_net,
        mode=config["compile_mode"],
        dynamic=False,
    )
    device = next(model.parameters()).device
    model.noise_pred_net = DeviceTimestepAdapter(
        compiled_denoiser,
        num_train_steps=model.num_train_steps,
        device=device,
    )
    return model


def output_shapes(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        return list(value.shape)
    if isinstance(value, (tuple, list)):
        return [output_shapes(item) for item in value]
    if isinstance(value, dict):
        return {key: output_shapes(item) for key, item in value.items()}
    return str(type(value).__name__)


def sample_std(values: list[float]) -> float:
    return statistics.stdev(values) if len(values) > 1 else 0.0


def summarize(values: list[float]) -> dict[str, Any]:
    array = np.asarray(values, dtype=np.float64)
    mean = float(array.mean())
    return {
        "count": int(array.size),
        "mean_ms": mean,
        "sample_std_ms": sample_std(values),
        "median_ms": float(np.median(array)),
        "p95_ms": float(np.percentile(array, 95)),
        "min_ms": float(array.min()),
        "max_ms": float(array.max()),
        "nominal_rate_hz": 1000.0 / mean,
        "raw_samples_ms": values,
    }


def git_commit() -> str | None:
    try:
        return subprocess.check_output(
            ["git", "-C", str(REPO_DIR), "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def nvidia_smi_metadata() -> dict[str, str] | None:
    try:
        output = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,driver_version",
                "--format=csv,noheader",
                "--id=0",
            ],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        name, driver = [item.strip() for item in output.split(",", maxsplit=1)]
        return {"name": name, "driver_version": driver}
    except (OSError, subprocess.CalledProcessError, ValueError):
        return None


def cuda_backend_metadata() -> dict[str, Any]:
    backend = torch.backends.cuda

    def call_bool(name: str) -> bool | None:
        function = getattr(backend, name, None)
        return bool(function()) if callable(function) else None

    return {
        "flash_sdp_enabled": call_bool("flash_sdp_enabled"),
        "mem_efficient_sdp_enabled": call_bool("mem_efficient_sdp_enabled"),
        "math_sdp_enabled": call_bool("math_sdp_enabled"),
    }


def environment_metadata(device: torch.device) -> dict[str, Any]:
    metadata: dict[str, Any] = {
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "command": [sys.executable, *sys.argv],
        "repo_commit": git_commit(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "cuda_runtime": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "device": str(device),
        "cuda_launch_blocking": os.environ.get("CUDA_LAUNCH_BLOCKING"),
    }
    if device.type == "cuda":
        properties = torch.cuda.get_device_properties(device)
        metadata["gpu"] = {
            "name": properties.name,
            "total_memory_bytes": properties.total_memory,
            "multi_processor_count": properties.multi_processor_count,
            "capability": list(torch.cuda.get_device_capability(device)),
            "nvidia_smi": nvidia_smi_metadata(),
        }
        metadata["cuda_backends"] = cuda_backend_metadata()
    return metadata


def select_device(config: dict[str, Any]) -> torch.device:
    requested = config["device"]
    if requested == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA was requested but torch.cuda.is_available() is false. "
                "Run this benchmark on the NVIDIA host, or use "
                "--device cpu --dtype fp32 --smoke-test only to validate plumbing."
            )
        return torch.device("cuda:0")
    if requested == "mps":
        if not torch.backends.mps.is_available():
            raise RuntimeError("MPS was requested but is unavailable")
        return torch.device("mps")
    return torch.device("cpu")


def autocast_context(config: dict[str, Any], device: torch.device):
    if config["dtype"] == "fp32":
        return contextlib.nullcontext()
    if device.type != "cuda":
        raise RuntimeError("fp16/bf16 benchmark modes require CUDA")
    if config["dtype"] == "bf16" and not torch.cuda.is_bf16_supported():
        raise RuntimeError("The selected CUDA device does not support bfloat16")
    dtype = torch.float16 if config["dtype"] == "fp16" else torch.bfloat16
    return torch.autocast(
        device_type="cuda", dtype=dtype, enabled=True, cache_enabled=True
    )


def run_benchmark(
    model: UnifiedWorldModel,
    obs_dict: dict[str, torch.Tensor],
    config: dict[str, Any],
    device: torch.device,
) -> tuple[dict[str, Any], Any]:
    if config["mode"] == "joint":
        query = lambda: model.sample_joint(obs_dict)
    else:
        query = lambda: model.sample_marginal_action(obs_dict)

    wall_samples: list[float] = []
    event_samples: list[float] = []
    last_output: Any = None

    if device.type == "cuda":
        torch.cuda.synchronize(device)

    with torch.inference_mode(), autocast_context(config, device):
        for _ in range(config["warmup"]):
            last_output = query()
        if config["warmup"] == 0:
            last_output = query()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            memory_before = torch.cuda.memory_allocated(device)
            torch.cuda.reset_peak_memory_stats(device)
            event_pairs = [
                (
                    torch.cuda.Event(enable_timing=True),
                    torch.cuda.Event(enable_timing=True),
                )
                for _ in range(config["runs"])
            ]
            for start_event, end_event in event_pairs:
                torch.cuda.synchronize(device)
                wall_start = time.perf_counter_ns()
                start_event.record()
                last_output = query()
                end_event.record()
                end_event.synchronize()
                wall_end = time.perf_counter_ns()
                wall_samples.append((wall_end - wall_start) / 1_000_000.0)
                event_samples.append(float(start_event.elapsed_time(end_event)))
            memory = {
                "allocated_before_query_bytes": memory_before,
                "peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
                "peak_increment_bytes": (
                    torch.cuda.max_memory_allocated(device) - memory_before
                ),
                "peak_reserved_bytes": torch.cuda.max_memory_reserved(device),
            }
        else:
            for _ in range(config["runs"]):
                wall_start = time.perf_counter_ns()
                last_output = query()
                wall_end = time.perf_counter_ns()
                wall_samples.append((wall_end - wall_start) / 1_000_000.0)
            memory = None

    timing: dict[str, Any] = {
        "synchronized_wall_clock": summarize(wall_samples),
        "cuda_event": summarize(event_samples) if event_samples else None,
        "cuda_memory": memory,
    }
    return timing, last_output


def print_header(
    config: dict[str, Any],
    metadata: dict[str, Any],
    parameter_count: int,
) -> None:
    print("=" * 72)
    print("UWM synthetic latency benchmark (no checkpoint, no real data)")
    print("=" * 72)
    print(f"Repository commit : {metadata['repo_commit']}")
    print(f"Sampling mode     : {config['mode']}")
    print(f"Scope             : {config['scope']}")
    execution = (
        f"torch.compile({config['compile_mode']})"
        if config["compile"]
        else "eager"
    )
    print(f"Execution         : {execution}")
    precision = (
        config["dtype"].upper()
        if config["dtype"] == "fp32"
        else f"AMP-{config['dtype'].upper()}"
    )
    print(f"Device / dtype    : {metadata['device']} / {precision}")
    print(f"Torch / CUDA      : {metadata['torch']} / {metadata['cuda_runtime']}")
    if "gpu" in metadata:
        print(f"GPU               : {metadata['gpu']['name']}")
    print(f"Parameters        : {parameter_count:,}")
    print(
        "Denoiser tokens  : "
        f"{config['total_denoiser_tokens']} "
        f"(A={config['action_len']}, V={config['visual_tokens']}, "
        f"registers={config['num_registers']})"
    )
    print(
        "Sampling          : "
        f"{config['num_inference_steps']} DDIM steps, "
        f"warmup={config['warmup']}, runs={config['runs']}"
    )
    print(
        "Timed scope       : resident synthetic input -> preprocessing/ResNet18 "
        "-> sampling"
        if config["scope"] == "full"
        else "Timed scope       : cached features -> DiT/DDIM sampling"
    )
    print(
        "Excluded          : H2D transfer, dataset I/O, checkpoint loading, "
        "VAE RGB decode, output D2H copy"
    )
    if metadata["cuda_launch_blocking"]:
        print(
            "WARNING           : CUDA_LAUNCH_BLOCKING is set; this changes timing."
        )
    if config["smoke_test"]:
        print("WARNING           : smoke-test uses a tiny model; results are not latency data.")
    print("-" * 72)


def print_summary(timing: dict[str, Any], output_path: Path) -> None:
    wall = timing["synchronized_wall_clock"]
    print(
        "Synchronized wall : "
        f"{wall['mean_ms']:.3f} ± {wall['sample_std_ms']:.3f} ms "
        f"(median {wall['median_ms']:.3f}, p95 {wall['p95_ms']:.3f})"
    )
    print(f"Nominal query rate: {wall['nominal_rate_hz']:.3f} Hz (=1000/mean)")
    event = timing["cuda_event"]
    if event is not None:
        print(
            "CUDA event        : "
            f"{event['mean_ms']:.3f} ± {event['sample_std_ms']:.3f} ms "
            f"(median {event['median_ms']:.3f}, p95 {event['p95_ms']:.3f})"
        )
    print(f"Raw result JSON   : {output_path}")


def main() -> int:
    args = parse_args()
    config = resolve_config(args)
    device = select_device(config)

    torch.manual_seed(config["seed"])
    np.random.seed(config["seed"])
    if device.type == "cuda":
        torch.cuda.manual_seed_all(config["seed"])
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = config["allow_tf32"]
        torch.backends.cudnn.allow_tf32 = config["allow_tf32"]

    metadata = environment_metadata(device)
    model, obs_dict = make_model_and_input(config, device)
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    model = compile_denoiser(model, config)
    print_header(config, metadata, parameter_count)

    timing, last_output = run_benchmark(model, obs_dict, config, device)
    result = {
        "benchmark": "uwm_synthetic_latency",
        "architecture_only": True,
        "checkpoint_loaded": False,
        "real_data_used": False,
        "environment": metadata,
        "config": config,
        "model": {
            "parameter_count": parameter_count,
            "output_shapes": output_shapes(last_output),
        },
        "scope": {
            "included": (
                [
                    "resident synthetic uint8 input",
                    "resize and center crop",
                    "random-weight ResNet18 observation encoder",
                    "official UWM sample path",
                    "DDIM scheduler operations",
                ]
                if config["scope"] == "full"
                else [
                    "resident cached observation features",
                    "official UWM sample path",
                    "DDIM scheduler operations",
                ]
            ),
            "excluded": [
                "host-to-device transfer",
                "dataset loading",
                "checkpoint loading",
                "future-latent VAE decoding",
                "device-to-host output copy",
            ],
        },
        "timing": timing,
    }

    if args.output is None:
        timestamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
        output_path = (
            REPO_DIR
            / "latency_results"
            / f"uwm-synthetic-{config['mode']}-{timestamp}.json"
        )
    else:
        output_path = args.output.expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print_summary(timing, output_path)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (RuntimeError, ValueError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(2) from error

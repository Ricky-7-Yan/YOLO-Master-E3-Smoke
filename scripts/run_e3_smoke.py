"""Run the E3 admission Smoke without modifying YOLO-Master core code."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import os
import platform
import random
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def to_jsonable(value: Any) -> Any:
    """Convert tensors and nested containers to stable JSON-compatible values."""
    if hasattr(value, "detach") and hasattr(value, "cpu"):
        value = value.detach().cpu()
        if getattr(value, "ndim", 0) == 0:
            return value.item()
        return value.tolist()
    if isinstance(value, dict):
        return {str(key): to_jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_jsonable(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    return value


def routing_metrics(expert_usage: Any) -> dict[str, Any]:
    """Return normalized load, entropy and concentration metrics."""
    usage = np.asarray(to_jsonable(expert_usage), dtype=np.float64).reshape(-1)
    usage = np.nan_to_num(usage, nan=0.0, posinf=0.0, neginf=0.0)
    usage = np.clip(usage, 0.0, None)
    total = float(usage.sum())
    probabilities = usage / total if total > 0.0 else np.zeros_like(usage)
    positive = probabilities[probabilities > 0.0]
    entropy = float(-(positive * np.log(positive)).sum()) if positive.size else 0.0
    max_entropy = math.log(len(probabilities)) if len(probabilities) > 1 else 0.0
    normalized_entropy = entropy / max_entropy if max_entropy > 0.0 else 0.0
    if total <= 0.0 or len(usage) == 0:
        gini = 0.0
    else:
        ordered = np.sort(usage)
        index = np.arange(1, len(ordered) + 1, dtype=np.float64)
        gini = float(
            2.0 * np.sum(index * ordered) / (len(ordered) * np.sum(ordered))
            - (len(ordered) + 1.0) / len(ordered)
        )
        gini = float(np.clip(gini, 0.0, 1.0))
    return {
        "expert_load": probabilities.tolist(),
        "expert_load_sum": float(probabilities.sum()),
        "routing_entropy_nats": entropy,
        "routing_entropy_normalized": normalized_entropy,
        "load_gini": gini,
        "dominant_expert_share": float(probabilities.max()) if probabilities.size else 0.0,
    }


@dataclass
class HookCollector:
    """Collect post-forward snapshots while leaving model outputs untouched."""

    family: str
    schema_version: str
    run_id: str
    records: list[dict[str, Any]] = field(default_factory=list)
    handles: list[Any] = field(default_factory=list)

    def register(self, model: Any, module_class: str) -> list[str]:
        names: list[str] = []
        for module_name, module in model.named_modules():
            if module.__class__.__name__ != module_class:
                continue

            def capture(current_module: Any, inputs: Any, output: Any, name: str = module_name) -> None:
                snapshot = getattr(current_module, "last_routing_snapshot", {})
                if not isinstance(snapshot, dict) or not snapshot:
                    return
                usage = snapshot.get("expert_usage", snapshot.get("mean_router_probs", []))
                metrics = routing_metrics(usage)
                output_shape = list(output.shape) if hasattr(output, "shape") else None
                aux_value = snapshot.get("aux_loss")
                aux_number = float(aux_value) if aux_value is not None else None
                self.records.append(
                    {
                        "schema_version": self.schema_version,
                        "run_id": self.run_id,
                        "captured_at": datetime.now().astimezone().isoformat(timespec="seconds"),
                        "family": self.family,
                        "module_name": name,
                        "module_type": current_module.__class__.__name__,
                        "num_experts": int(snapshot.get("num_experts", len(metrics["expert_load"]))),
                        "top_k": int(snapshot.get("top_k", 0)),
                        **metrics,
                        "mean_mixing_weights": metrics["expert_load"],
                        "aux_loss": {
                            "state": "observed_eval_forward",
                            "value": aux_number,
                            "finite": bool(math.isfinite(aux_number)) if aux_number is not None else None,
                        },
                        "usage_scope": snapshot.get("usage_scope", "rank_local"),
                        "global_usage_available": bool(snapshot.get("global_usage_available", False)),
                        "output_shape": output_shape,
                        "source_snapshot_keys": sorted(snapshot.keys()),
                        "source_snapshot": to_jsonable(snapshot),
                    }
                )
                return

            self.handles.append(module.register_forward_hook(capture))
            names.append(module_name)
        return names

    def remove(self) -> None:
        for handle in self.handles:
            handle.remove()
        self.handles.clear()


def setup_logger(log_path: Path) -> logging.Logger:
    logger = logging.getLogger("e3_smoke")
    logger.handlers.clear()
    logger.setLevel(logging.INFO)
    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    console = logging.StreamHandler(sys.stdout)
    console.setFormatter(formatter)
    file_handler = logging.FileHandler(log_path, encoding="utf-8", mode="w")
    file_handler.setFormatter(formatter)
    logger.addHandler(console)
    logger.addHandler(file_handler)
    return logger


def resolve_dataset_image(dataset_name: str, split: str, sample_index: int) -> tuple[Path, dict[str, Any]]:
    from ultralytics.data.utils import check_det_dataset

    dataset = check_det_dataset(dataset_name, autodownload=True)
    split_value = dataset[split]
    roots = split_value if isinstance(split_value, list) else [split_value]
    image_extensions = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}
    candidates: list[Path] = []
    for root in roots:
        root_path = Path(root)
        if root_path.is_file() and root_path.suffix.lower() == ".txt":
            candidates.extend(Path(line.strip()) for line in root_path.read_text(encoding="utf-8").splitlines() if line.strip())
        elif root_path.is_file():
            candidates.append(root_path)
        elif root_path.is_dir():
            candidates.extend(path for path in root_path.rglob("*") if path.suffix.lower() in image_extensions)
    candidates = sorted(path.resolve() for path in candidates)
    if not candidates:
        raise FileNotFoundError(f"No images found for dataset={dataset_name!r}, split={split!r}")
    if not 0 <= sample_index < len(candidates):
        raise IndexError(f"sample_index {sample_index} outside [0, {len(candidates) - 1}]")
    return candidates[sample_index], {"dataset_root": dataset.get("path"), "sample_count": len(candidates)}


def load_tensor(image_path: Path, image_size: int, torch_module: Any) -> tuple[Any, dict[str, Any]]:
    image = Image.open(image_path).convert("RGB")
    original_size = list(image.size)
    resized = image.resize((image_size, image_size), Image.Resampling.BILINEAR)
    array = np.asarray(resized, dtype=np.float32).transpose(2, 0, 1) / 255.0
    tensor = torch_module.from_numpy(array).unsqueeze(0).contiguous()
    return tensor, {
        "path": str(image_path),
        "sha256": sha256_file(image_path),
        "original_size_wh": original_size,
        "smoke_resize_wh": [image_size, image_size],
        "normalization": "RGB uint8 / 255.0",
    }


def save_plot(records: list[dict[str, Any]], output_path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = [record["module_name"] for record in records]
    loads = np.asarray([record["expert_load"] for record in records], dtype=np.float64)
    entropies = [record["routing_entropy_normalized"] for record in records]
    ginis = [record["load_gini"] for record in records]
    fig, axes = plt.subplots(1, 2, figsize=(12, max(4.2, 0.65 * len(labels) + 2.0)), constrained_layout=True)
    heatmap = axes[0].imshow(loads, aspect="auto", cmap="Blues", vmin=0.0, vmax=max(0.5, float(loads.max())))
    axes[0].set_title("MoT expert load by hooked module")
    axes[0].set_xlabel("Expert index")
    axes[0].set_ylabel("C2fMoT module")
    axes[0].set_xticks(range(loads.shape[1]), [f"E{i}" for i in range(loads.shape[1])])
    axes[0].set_yticks(range(len(labels)), labels)
    for row in range(loads.shape[0]):
        for col in range(loads.shape[1]):
            axes[0].text(col, row, f"{loads[row, col]:.3f}", ha="center", va="center", fontsize=8)
    fig.colorbar(heatmap, ax=axes[0], label="Normalized load share")

    positions = np.arange(len(labels))
    width = 0.36
    axes[1].barh(positions - width / 2, entropies, height=width, color="#3973B7", label="Normalized entropy")
    axes[1].barh(positions + width / 2, ginis, height=width, color="#D99A35", label="Gini")
    axes[1].set_yticks(positions, labels)
    axes[1].set_xlim(0.0, 1.0)
    axes[1].set_xlabel("Metric value")
    axes[1].set_title("Routing balance diagnostics")
    axes[1].legend(loc="lower right")
    axes[1].grid(axis="x", color="#D9DDE3", linewidth=0.8)
    fig.suptitle("E3 admission Smoke: one coco8 image, random-init MoT-n, CPU", fontsize=13)
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def collect_environment(torch_module: Any, baseline_root: Path) -> dict[str, Any]:
    try:
        git_status = subprocess.run(
            ["git", "status", "--short"], cwd=baseline_root, check=True, capture_output=True, text=True
        ).stdout.strip()
        git_head = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=baseline_root, check=True, capture_output=True, text=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        git_status, git_head = "unavailable", "unavailable"
    import matplotlib
    import PIL
    import ultralytics

    return {
        "captured_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "platform": platform.platform(),
        "python": sys.version,
        "python_executable": sys.executable,
        "torch": torch_module.__version__,
        "ultralytics": ultralytics.__version__,
        "matplotlib": matplotlib.__version__,
        "pillow": PIL.__version__,
        "torch_cuda_available": bool(torch_module.cuda.is_available()),
        "torch_num_threads": int(torch_module.get_num_threads()),
        "processor": platform.processor(),
        "baseline_root": str(baseline_root),
        "baseline_git_head": git_head,
        "baseline_git_status_short": git_status,
    }


def write_manifest(run_dir: Path) -> None:
    entries = []
    for path in sorted(run_dir.rglob("*")):
        if path.is_file() and path.name != "manifest.sha256.json":
            entries.append({"path": path.relative_to(run_dir).as_posix(), "bytes": path.stat().st_size, "sha256": sha256_file(path)})
    (run_dir / "manifest.sha256.json").write_text(json.dumps(entries, indent=2, ensure_ascii=False), encoding="utf-8")


def run(config_path: Path) -> Path:
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    run_dir = PROJECT_ROOT / "artifacts" / "smoke" / str(config["run_id"])
    run_dir.mkdir(parents=True, exist_ok=True)
    log_path = run_dir / "full.log"
    logger = setup_logger(log_path)
    shutil.copy2(config_path, run_dir / "config.resolved.yaml")
    (run_dir / "command.txt").write_text("run_smoke.cmd\n", encoding="utf-8")

    baseline_root = (PROJECT_ROOT / config["baseline_root"]).resolve()
    if not baseline_root.is_dir():
        raise FileNotFoundError(f"baseline_root does not exist: {baseline_root}")
    sys.path.insert(0, str(baseline_root))

    import torch
    from ultralytics import YOLO

    random.seed(int(config["seed"]))
    np.random.seed(int(config["seed"]))
    torch.manual_seed(int(config["seed"]))
    logger.info("scope=E3 admission Smoke only; P0 not claimed")
    logger.info("family=%s device=%s seed=%s", config["family"], config["device"], config["seed"])
    logger.info("official_base_ref=%s", config["official_base_ref"])
    logger.info("local_source_ref=%s", config["local_source_ref"])

    image_path, dataset_meta = resolve_dataset_image(config["dataset"], config["dataset_split"], int(config["sample_index"]))
    sample, input_meta = load_tensor(image_path, int(config["image_size"]), torch)
    input_meta.update(to_jsonable(dataset_meta))
    (run_dir / "input.json").write_text(json.dumps(input_meta, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info("dataset=%s split=%s sample=%s sha256=%s", config["dataset"], config["dataset_split"], image_path, input_meta["sha256"])

    model_config = baseline_root / config["model_config"]
    wrapper = YOLO(model_config)
    model = wrapper.model.to(config["device"]).eval()
    parameters = sum(parameter.numel() for parameter in model.parameters())
    collector = HookCollector(config["family"], config["schema_version"], config["run_id"])
    hooked_modules = collector.register(model, config["hook_module_class"])
    if not hooked_modules:
        raise RuntimeError(f"No modules matched hook_module_class={config['hook_module_class']!r}")
    logger.info("registered_hooks=%d modules=%s", len(hooked_modules), hooked_modules)

    started = time.perf_counter()
    try:
        with torch.inference_mode():
            output = model(sample.to(config["device"]))
    finally:
        collector.remove()
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    if len(collector.records) != len(hooked_modules):
        raise RuntimeError(f"Expected {len(hooked_modules)} records, captured {len(collector.records)}")
    if collector.handles:
        raise RuntimeError("Hook handles were not removed")
    if not all(abs(record["expert_load_sum"] - 1.0) < 1e-6 for record in collector.records):
        raise RuntimeError("At least one expert load vector does not sum to 1")

    records_path = run_dir / "routing_snapshot.jsonl"
    with records_path.open("w", encoding="utf-8") as stream:
        for record in collector.records:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
    save_plot(collector.records, run_dir / "routing_snapshot.png")
    environment = collect_environment(torch, baseline_root)
    (run_dir / "environment.json").write_text(json.dumps(environment, indent=2, ensure_ascii=False), encoding="utf-8")

    output_type = type(output).__name__
    summary = {
        "status": "PASS",
        "scope": "E3 8.24 admission Smoke; one MoT family; not P0",
        "run_id": config["run_id"],
        "family": config["family"],
        "dataset": config["dataset"],
        "sample": input_meta,
        "hook_module_class": config["hook_module_class"],
        "hooked_modules": hooked_modules,
        "captured_records": len(collector.records),
        "hooks_removed": True,
        "model_parameters": parameters,
        "output_type": output_type,
        "single_forward_elapsed_ms_smoke_only": elapsed_ms,
        "metric_ranges": {
            "normalized_entropy_min": min(record["routing_entropy_normalized"] for record in collector.records),
            "normalized_entropy_max": max(record["routing_entropy_normalized"] for record in collector.records),
            "gini_min": min(record["load_gini"] for record in collector.records),
            "gini_max": max(record["load_gini"] for record in collector.records),
            "dominant_expert_share_min": min(record["dominant_expert_share"] for record in collector.records),
            "dominant_expert_share_max": max(record["dominant_expert_share"] for record in collector.records),
        },
        "interpretation_limits": [
            "The model is randomly initialized; routing values do not establish trained-model quality.",
            "The single-forward elapsed time is a Smoke observation, not the P1 overhead benchmark.",
            "Only MoT is covered; MoE/Latent schema closure remains future P0 work.",
        ],
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    write_manifest(run_dir)
    (PROJECT_ROOT / "artifacts" / "smoke" / "LATEST.txt").write_text(config["run_id"] + "\n", encoding="utf-8")
    logger.info("captured_records=%d model_parameters=%d output_type=%s", len(collector.records), parameters, output_type)
    logger.info("single_forward_elapsed_ms_smoke_only=%.3f", elapsed_ms)
    logger.info("result=PASS artifacts=%s", run_dir)
    write_manifest(run_dir)
    return run_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs" / "e3_smoke.yaml")
    return parser.parse_args()


if __name__ == "__main__":
    os.chdir(PROJECT_ROOT)
    run(parse_args().config.resolve())

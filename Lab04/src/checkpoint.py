"""Versioned MLP checkpoints, including support for legacy artifacts."""

import torch
from .model import MLP


def save_mlp(model, path):
    torch.save({"format_version": 1, "architecture": model.architecture,
                "state_dict": model.state_dict()}, path)


def load_mlp(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    version = checkpoint.get("format_version", 0)
    if version == 0:
        architecture = {"input_dim": checkpoint["input_dim"], "hidden": checkpoint["hidden"]}
    elif version == 1:
        architecture = checkpoint["architecture"]
    else:
        raise ValueError(f"Unsupported checkpoint version: {version}")
    model = MLP(**architecture)
    model.load_state_dict(checkpoint["state_dict"])
    return model.eval()


def publish_models(run, destination):
    """Copy one successful experiment's artifacts before publishing its pointer."""
    import json
    from shutil import copytree

    destination.mkdir(parents=True, exist_ok=True)
    snapshot = destination / run.name
    if not snapshot.exists():
        copytree(run / "models", snapshot)
    metadata = {"run_id": run.name, "directory": run.name,
                "source": f"results/{run.name}/models",
                "schema": json.loads((snapshot / "schema.json").read_text(encoding="utf-8"))}
    temporary = destination / f".latest-{run.name}.tmp"
    temporary.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    temporary.replace(destination / "latest.json")

import json
from pathlib import Path

import torch

from src.evaluation.benchmark_cpu import MODELS, load_model


ROOT = Path(__file__).resolve().parents[2]

EXPORT = ROOT / "app" / "model_weights"

EXPORT.mkdir(parents=True, exist_ok=True)


def main():

    torch.set_num_threads(2)

    selection = json.loads(
        (ROOT / "configs/deployment_models.json").read_text()
    )

    registry = {
        name: (model_class, experiment)
        for name, task, model_class, experiment in MODELS
    }

    manifest = {}
    total_bytes = 0

    print("=" * 65)
    print("PhotoReviveAI - Model Export")
    print("=" * 65)

    for task, config in selection.items():

        name = config["model"]

        model_class, experiment = registry[name]

        assert experiment == config["experiment"]

        model, epoch = load_model(model_class, experiment)

        assert epoch == config["best_epoch"]

        state = {
            key: value.detach().cpu().contiguous()
            for key, value in model.state_dict().items()
        }

        path = EXPORT / f"{task}.pt"

        torch.save(state, path)

        # Verify exported weights
        exported = torch.load(
            path,
            map_location="cpu",
            weights_only=True
        )

        assert state.keys() == exported.keys()

        assert all(
            torch.equal(state[key], exported[key])
            for key in state
        )

        size = path.stat().st_size

        total_bytes += size

        manifest[task] = {
            "model": name,
            "checkpoint_epoch": epoch,
            "filename": path.name,
            "parameters": sum(
                p.numel() for p in model.parameters()
            ),
            "size_mib": size / 1024**2
        }

        print("\nTask:", task)
        print("Model:", name)
        print("Checkpoint epoch:", epoch)
        print("Exported file:", path)
        print("File size MiB:", round(size / 1024**2, 4))
        print("Weight verification: PASSED")

        del model, state, exported

    (EXPORT / "manifest.json").write_text(
        json.dumps(manifest, indent=4)
    )

    print("\n" + "=" * 65)
    print("Models exported:", len(manifest))
    print("Total size MiB:", round(total_bytes / 1024**2, 4))
    print("ALL DEPLOYMENT MODELS EXPORTED SUCCESSFULLY")
    print("=" * 65)


if __name__ == "__main__":
    main()

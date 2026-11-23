"""Save and resume the policy, optimizer and reproducible session schedule."""

import torch


def save_checkpoint(checkpoint, model, optimizer, step, provenance):
    tmp = checkpoint.with_suffix(".tmp")
    torch.save(
        {
            "policy": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "step": step,
            "provenance": provenance,
        },
        tmp,
    )
    tmp.replace(checkpoint)


def restore_checkpoint(checkpoint, model, optimizer, provenance):
    saved = torch.load(checkpoint, weights_only=True, map_location="cpu")
    # Preserve the original sample sequence when resuming a text-only run.
    if "sampler" not in saved["provenance"]:
        provenance.pop("sampler")
    if (
        "source_keys" not in saved["provenance"]["config"]
        and not provenance["config"]["source_keys"]
    ):
        provenance["config"].pop("source_keys")
    if saved["provenance"] != provenance:
        raise ValueError("Resume requires matching config, data and hyperparameters")
    model.load_state_dict(saved["policy"])
    optimizer.load_state_dict(saved["optimizer"])
    return saved["step"]

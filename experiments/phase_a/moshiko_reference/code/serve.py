"""Start Kyutai's full-duplex reference server on loopback with pinned speech weights."""
import argparse
import subprocess
import sys

REPO = "kyutai/moshiko-pytorch-bf16"
REVISION = "2bfc9ae6e89079a5cc7ed2a68436010d91a3d289"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8998)
    args = parser.parse_args()
    from huggingface_hub import hf_hub_download
    weights = {}
    for flag, name in (("--moshi-weight", "model.safetensors"),
                       ("--mimi-weight", "tokenizer-e351c8d8-checkpoint125.safetensors"),
                       ("--tokenizer", "tokenizer_spm_32k_3.model")):
        weights[flag] = hf_hub_download(REPO, name, revision=REVISION)
    command = [sys.executable, "-m", "moshi.server", "--host", "127.0.0.1",
               "--port", str(args.port), "--hf-repo", REPO]
    for flag, path in weights.items():
        command.extend((flag, path))
    return subprocess.call(command)


if __name__ == "__main__":
    sys.exit(main())

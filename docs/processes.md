# Processes

## Record a change

Update the relevant topic page when an interface, data split, inference behavior or evaluation criterion changes. Record the decision, its rationale and the experiment that could overturn it. Keep current priorities in the project plan. Keep runnable code, input manifests and measured reports together under `experiments/<phase>/<experiment>/{code,data,results}`. [Project plan](../plan.md) · [Pilot example](../experiments/phase_b/remote_policy/README.md)

For a result, record the Git revision, preset, input manifest, checkpoint or initialization, device and command. Link the run’s report from the topic page. For example, the remote kit verification report includes the archive SHA-256 and the checks reproduced after unpacking. [Bundle](../experiments/phase_b/remote_policy/results/source-keys-kit/remote-policy.tar.gz) · [Verification](../experiments/phase_b/remote_policy/results/source-keys-kit/verification.json)

## Working directories

Paths in commands are relative to the repository root.

| Directory | Contents |
| --- | --- |
| `work/` | Reusable local inputs and scratch work. The evidence encoder defaults to `work/bert-tiny/`, corpus previews live in `work/data-review/`, and a regenerated B1 fixture can go in `work/b1-new/`. |
| `runs/<name>/` | New training and replay outputs, including checkpoints, logs and generated audio. Use a fresh name for a new run and the same directory to resume it. |
| `models/<release>.json` | Versioned map from source checkpoints to named inference files, with hashes and evaluation provenance. |
| `models/weights/<release>/` | Verified local inference weights for serving and replay. Copy the directory when backing up or moving hosts. [Release commands](../models/README.md) |
| `experiments/<phase>/<experiment>/results/` | Published experiment measurements and selected examples. Historical experiment scripts also default to their own results directory. |

Git ignores `work/`, `runs/` and `models/weights/`. Python checks use the system temporary directory (usually `/tmp` on Linux) for self-cleaning intermediate files. To keep those files on the project volume for a session, run the following from the repository root. Atomic writers stage beside their selected output so a completed file or directory can be renamed into place.

```bash
mkdir -p work/tmp
export TMPDIR="$PWD/work/tmp"
```

## Which artifacts belong in Git?

Keep code, acquisition and generation recipes, manifests, checksums and reviewed reports in Git. If a file can be downloaded or regenerated, leave it out by default. Record the source revision or generation command alongside the manifest so another contributor can reproduce it. The root ignore rules cover tensor files such as `*.pt` anywhere in the tree, model weights, codec shards, corpus downloads, archives and run outputs. [Repository ignore rules](../.gitignore)

The following exceptions support reproducible runs.

- Small WAV inputs in the two named evidence panels and historical experiment data let contributors replay the same audio. Keep new caller and target-voice recordings in ignored `work/`; version reviewed manifests under `datasets/`. Local experiment recordings belong under `data/local/`.
- The named tensor fixtures back the shipped manifests and let offline checks run from a fresh checkout. New shards beside them are ignored.
- Three published remote kits have recorded digests so earlier transfers can be verified. New archive names are ignored.

For a new exception, add the narrowest matching path to the root `.gitignore` and document why the fixture or release needs those exact bytes. Use `git check-ignore -v --no-index -- path/to/file` to inspect the matching rule, even for a tracked file. A pattern beginning with `!` marks an exception.

## Compare and publish baselines

Develop the model in `src/` and update its datasets, evaluations and handbook in place. Record the exact revision with `git rev-parse HEAD`. When a baseline is ready, tag its commit and add the tag, distinguishing behavior and measured result to the release table. Use a separate worktree when comparing models. [Release history and historical checkout commands](README.md#release-history)

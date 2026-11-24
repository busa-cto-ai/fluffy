# Processes

## Record a change

Update the relevant topic page when an interface, data split, inference behavior or evaluation criterion changes. Record the decision, its rationale and the experiment that could overturn it. Keep current priorities in the project plan. Keep runnable code, input manifests and measured reports together under `experiments/<phase>/<experiment>/{code,data,results}`. [Project plan](../../plan.md) · [Pilot example](../../experiments/phase_b/remote_policy/README.md)

For a result, record the Git revision, preset, input manifest, checkpoint or initialization, device and command. Link the run’s report from the topic page. For the 0.1 remote kit, the verification report includes the archive SHA-256 and the checks reproduced after unpacking. [Bundle](../../experiments/phase_b/remote_policy/results/source-keys-kit/remote-policy.tar.gz) · [Verification](../../experiments/phase_b/remote_policy/results/source-keys-kit/verification.json)

## Which artifacts belong in Git?

Keep code, acquisition and generation recipes, manifests, checksums and reviewed reports in Git. If a file can be downloaded or regenerated, leave it out by default. Record the source revision or generation command alongside the manifest so another contributor can reproduce it. The root ignore rules cover tensor files such as `*.pt` anywhere in the tree, model weights, codec shards, corpus downloads, archives and run outputs. [Repository ignore rules](../../.gitignore)

The following exceptions support reproducible runs.

- Small WAV inputs under versioned datasets and experiment data let contributors replay the same audio. Put local experiment recordings under `data/local/` and generated replay audio under `results/`.
- The named tensor fixtures back the shipped manifests and let offline checks run from a fresh checkout. New shards beside them are ignored.
- Three published remote kits have recorded digests so earlier transfers can be verified. New archive names are ignored.

For a new exception, add the narrowest matching path to the root `.gitignore` and document why the fixture or release needs those exact bytes. Use `git check-ignore -v --no-index -- path/to/file` to inspect the matching rule, even for a tracked file. A pattern beginning with `!` marks an exception.

## Compare and publish baselines

Maintain one current model under `src/fluffy/`. Update the matching `datasets/fluffy/`, `experiments/fluffy/`, `evals/fluffy/` and `docs/fluffy/` trees in place. Use a detached Git worktree for comparisons with an earlier revision. When a new baseline is ready, update the release table in the index, commit the affected pages with their supporting changes, and create an annotated tag such as `fluffy-v0.2`. Use a new tag for each baseline so earlier decisions and results remain retrievable. [Release history](README.md)

```bash
git tag --list 'fluffy-v*'
git show fluffy-v0.1:docs/fluffy/architecture.md
git diff fluffy-v0.1-source..HEAD -- docs/fluffy src/fluffy
```

The portable source baseline uses the tag `fluffy-v0.1-source`. To transfer just that directory, run `git archive --format=tar.gz --output=fluffy-0.1.tar.gz fluffy-v0.1-source:src/fluffy/0.1`. Release contents (`git show fluffy-v0.1-source:src/fluffy/0.1/README.md`)

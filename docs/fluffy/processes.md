# Processes

## Record a change

Update the relevant topic page when an interface, data split, inference behavior or evaluation criterion changes. Record the decision, its rationale and the experiment that could overturn it. Keep current priorities in the project plan. Keep runnable code, input manifests and measured reports together under `experiments/<phase>/<experiment>/{code,data,results}`. [Project plan](../../plan.md) · [Pilot example](../../experiments/phase_b/remote_policy/README.md)

For a result, record the Git revision, preset, input manifest, checkpoint or initialization, device and command. Link the run’s report from the topic page. For the 0.1 remote kit, the verification report includes the archive SHA-256 and the checks reproduced after unpacking. [Bundle](../../experiments/phase_b/remote_policy/results/source-keys-kit/remote-policy.tar.gz) · [Verification](../../experiments/phase_b/remote_policy/results/source-keys-kit/verification.json)

## Compare and publish baselines

Edit these pages in place between releases. When a new baseline is ready, update the release table in the index, commit the affected pages with their supporting changes, and create an annotated tag such as `fluffy-v0.2`. Use a new tag for each baseline so earlier decisions and results remain retrievable. [Release history](README.md)

```bash
git tag --list 'fluffy-v*'
git show fluffy-v0.1:docs/fluffy/architecture.md
git diff fluffy-v0.1-source..HEAD -- docs/fluffy src/fluffy/0.1
```

The portable source baseline uses the tag `fluffy-v0.1-source`. To transfer just that directory, run `git archive --format=tar.gz --output=fluffy-0.1.tar.gz fluffy-v0.1-source:src/fluffy/0.1`. [Release contents](../../src/fluffy/0.1/README.md)

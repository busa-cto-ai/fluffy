# Repository Guidelines

## Project Structure & Module Organization

This is currently a documentation repository for a proposed speech-native model with asynchronous tool grounding.

- `Retargetable_Speech_Native_Tool_Models_Consolidated_v0.2.md` contains the architecture, dataset strategy, training curriculum, evaluation plan, decision log, and references.
- `.idea/` contains IDE project settings; keep personal workspace changes out of contributions.
- No application source, test suite, asset directory, or dependency manifest is present. Treat implementation phases in the specification as planned work.

## Development & Validation Commands

There are no configured build, development-server, or automated-test commands. For documentation changes:

- Run `rg -n '^#{1,4} ' Retargetable_Speech_Native_Tool_Models_Consolidated_v0.2.md` to inspect the section hierarchy.
- Preview the Markdown in an editor with Mermaid and mathematical-notation support.
- Check affected tables, code fences, equations, links, and numbered references before submitting.

If executable code is introduced, document its setup and validation commands alongside it.

## Style & Naming Conventions

Use descriptive Markdown headings and preserve the specification's numbered sections. Keep paragraphs concise, use hyphenated bullets, and label fenced examples with their language (`python`, `json`, or `mermaid`). Use four-space indentation in Python examples and two spaces in formatted JSON. No formatter or linter is configured.

Preserve exact interface names such as `SEARCH` and `READ`. Distinguish settled decisions, hypotheses, proposed budgets, and externally reported results. Add numbered citations with matching reference entries for research claims. Coordinate filename or version changes with the document's metadata.

## Testing & Review Guidelines

No testing framework or coverage threshold is configured. Documentation review should verify that examples and diagrams agree with the surrounding design. When changing architecture, check the nonnegotiable invariants, parameter totals, evaluation criteria, and decision log for consistency. Clearly label schematic code and unvalidated performance targets.

## Commit & Pull Request Guidelines

Git history is unavailable in this checkout, so no existing commit convention can be verified. Use concise, imperative messages such as `docs: clarify evidence memory limits`.

Pull requests should describe the change and rationale, identify affected sections, link relevant issues or sources, and state validation performed. Include rendered screenshots when changing diagrams or complex formatting.

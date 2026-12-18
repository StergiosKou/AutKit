<!-- Thanks for contributing to AutKit. Please complete the checklist. -->

## Summary

<!-- What does this change do, and why? -->

## Type of change

- [ ] Bug fix (correctness)
- [ ] Performance / native kernel change
- [ ] Public API change
- [ ] Docs / packaging
- [ ] Other

## Checklist

- [ ] Added or updated a test covering the changed behavior.
- [ ] `make lint` passes.
- [ ] Regenerated docs with `make docs` if docstrings, CLI flags, or low-weight parameters changed.
- [ ] Public API or stub change updates runtime code, `.pyi`, docs, and tests together.
- [ ] Local Markdown links resolve (`tests/repository/test_doc_examples.py::test_local_markdown_links_resolve`).
- [ ] Payloads match the run (no heuristic labeled certified/exact; reported timeouts and parameters match what ran).

## Native / performance changes only

- [ ] Deterministic output preserved where expected.
- [ ] nanobind vs subprocess parity checked where relevant.
- [ ] Ran at least one small and one medium benchmark and attached results.

## Evidence

<!-- Paste relevant test, lint, or benchmark output. -->

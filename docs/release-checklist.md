# Release checklist

Use this checklist before publishing a velox-serve release.

## Before tagging

- [ ] Confirm the workspace version in `Cargo.toml` matches the intended release.
- [ ] Run `cargo test` for the workspace and fix any failures.
- [ ] Run the benchmarks that cover changed code paths and note any regressions.
- [ ] Build the release binary and smoke test the server and bundled UI.
- [ ] Review `deploy` configuration for changes that operators need to know about.

## After publishing

- [ ] Confirm the release assets download and start correctly.
- [ ] Publish release notes covering fixes, breaking changes and upgrade steps.
- [ ] Update the roadmap items completed by the release.

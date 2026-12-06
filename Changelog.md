# Changelog — xray-gradcam

Dates from git history.

## Unreleased (branch `docs/claude-docs-and-model-cards`)
- Docs: add `CLAUDE.md`, `overview_architecture.md`, this changelog.

## 2026-12-04
- CI: pytest with coverage gate; ruff violations fixed and lint job made blocking; class-scoped fixtures made classmethods in `test_model.py`.

## 2026-09-06
- Add MIT license.

## 2026-05-16
- Audit fixes (deprecated API, stubs, import, version, matplotlib guard); silence backward-hook UserWarning.

## 2026-04-16
- Initial implementation of Grad-CAM for chest X-ray DenseNet.

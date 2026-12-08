# Contributing to MovieRoll

[中文](./CONTRIBUTING_CN.md) · [Back to README](../README.md)

Thank you for your interest in contributing to **MovieRoll**! This guide covers our contribution workflow, Pull Request (PR) format, verification expectations, and licensing terms.

---

## 1. Licensing

All external contributions to MovieRoll are accepted under the repository's existing [LICENSE](../LICENSE) (**inbound = outbound**). By submitting a Pull Request, you agree that your contributions will be licensed under the same `TENCENT HUNYUAN COMMUNITY LICENSE AGREEMENT`.

No separate CLA or DCO sign-off is required at this time.

---

## 2. Contribution Workflow

1. **Fork & Branch:** Fork the repository to your personal GitHub account and create a feature/fix branch from `main`.
2. **Open a PR directly:** For bug fixes, docs, tests, or self-contained features, you may open a PR directly without opening an issue first. For large architectural changes, please open a short issue first to align on design and scope.
3. **Keep PRs focused:** Prefer small, well-scoped PRs that address a single concern. Mixing unrelated refactors with bug fixes or features slows down review.
4. **Merge strategy:** We prefer standard **merge commits** (`merge`) rather than squashing, so please keep your commit history clean and readable.
5. **Draft PRs:** If you want early feedback on an interface or design, open a **Draft PR** and clearly note what is still WIP.

---

## 3. Pull Request Format

### 3.1 PR Title Convention

Follow the structured title format used across systems like SGLang and vLLM:

```text
[Type] <scope>: <concise imperative summary>
```

**Allowed Types:**

| Type | When to use |
| --- | --- |
| `[Feat]` | New feature or user-facing capability |
| `[Fix]` | Bug fix (crash, wrong output, edge case) |
| `[Perf]` | Performance or memory optimization |
| `[Refactor]` | Code restructuring without behavior changes |
| `[Test]` | Adding or updating unit/integration tests |
| `[CI]` | GitHub Actions, workflow, or tooling changes |
| `[Docs]` | Documentation, README, comments, examples |
| `[Chore]` | Dependencies, formatting, repo maintenance |

**Common Scopes:**
`inference`, `train`, `distill`, `kv-cache`, `attention`, `cli`, `sglang`, `vllm-omni`, `gradio`, `streaming`, `docs`, `ci`

**Examples:**
- `[Fix] cli: reject incomplete rows in --prompt-csv before loading weights`
- `[Feat] gradio: add interactive multi-event T2V/I2V demo`
- `[Test] kv-cache: add CPU unit tests for hierarchical cache eviction`
- `[Refactor] attention: make optional attention backends lazy-loaded`

### 3.2 PR Description

Every PR must fill out the [Pull Request Template](./PULL_REQUEST_TEMPLATE.md), including:

1. **Motivation:** What problem does this solve, or what feature does it add? For bug fixes, briefly explain the **root cause** and link related issues (`Fixes #<id>` / `Closes #<id>`).
2. **Modifications:** A concise bulleted list of the key changes, citing the relevant files/modules.
3. **Verification & Results:** Concrete evidence that the change works (exact test commands, pytest output, numerical diffs, benchmarks, or screenshots/video clips for UI/visual features).
4. **AI Assistance Disclosure:** If AI tools were used to generate or substantially modify code in the PR, check the corresponding box in the template and ensure you have reviewed and verified all generated changes yourself.

---

## 4. Verification & Testing Expectations

**You do not need high-end GPU hardware or full model weights to submit a PR.** We apply a **two-tier verification standard** depending on the nature of the change:

### Tier 1 — Required for All Code PRs (Contributor)

- **Logic / CLI / Utility changes:** Verify with CPU-only tests (no GPU or checkpoints needed), and report the test environment, exact verification command/steps, and results in the PR description.
- **Numeric or Core changes (attention, KV-cache, window denoising, loss/distillation):**
  - Run a **self-contained test on a small, randomly-initialized config** verifying numerical parity against the reference path (e.g., reporting max absolute / relative error via `torch.testing.assert_close`) or exact structural/indexing invariants.
  - Ensure **zero regression on the default path**: existing default training and inference behavior must remain unchanged unless explicitly intended and documented.

> **Note on test files:** To keep the `main` branch lean and avoid file bloat, we do not merge standalone `tests/` files into `main`. You may either include a short verification command/script in the PR description, or temporarily attach a test file in the PR so maintainers can run it easily during review — any temporary test files will be removed before merging into `main`.

### Tier 2 — End-to-End / Real-Weight Validation (Conditional / Maintainer-Assisted)

- For changes that affect model outputs, numerical precision, or long-rollout behavior (e.g., attention backends, KV-cache recomputation/eviction, inference optimizations):
  - If you have access to the released weights and GPU hardware, please include a fixed-seed before/after check over a **multi-chunk rollout** (e.g., latent-level diff / PSNR or visual comparison), since drift in long-video generation surfaces across chunks.
  - If you do **not** have access to the full weights or sufficient GPU resources, clearly state this in the PR description — as long as Tier 1 unit tests are clean and passing, maintainers can run the final end-to-end reference verification during review before merging.
- For **performance / memory PRs** (`[Perf]`): Include hardware info (GPU model, CUDA/PyTorch version), exact launch command/config, and before/after throughput (FPS or sec/chunk) and peak VRAM.

---

## 5. Code Quality Guidelines

- **Minimal surface area:** Keep changes minimal and avoid modifying unrelated files.
- **Clear error messages:** Validate user inputs (CLI flags, CSV formats, missing optional backends) early — before spending time loading large checkpoints.
- **Documentation & examples:** If you add or change CLI flags, profiles, or installation requirements, update the corresponding section in `README.md`, `README_CN.md`, or `docs/` in the same PR.
- **No large binaries:** Do not commit checkpoints, large media files, or temporary outputs to Git.

---

## 6. Review Process

1. Ensure your PR follows the title convention, template, and Tier 1 verification guidelines above.
2. Maintainers will review code design, test coverage, and (when applicable) run end-to-end reference checks.
3. Address review comments with clean follow-up commits (avoid force-pushing during active review unless rebasing onto `main` to resolve conflicts).
4. Once approved and all required checks pass, a maintainer will merge your PR.

Thank you for helping make MovieRoll better!

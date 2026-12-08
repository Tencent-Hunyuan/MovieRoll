<!--
Thank you for contributing to MovieRoll!
Before submitting, please read docs/CONTRIBUTING.md (中文: docs/CONTRIBUTING_CN.md).

PR Title Format:
  [Type] <scope>: <concise imperative summary>
  Allowed Types: [Feat], [Fix], [Perf], [Refactor], [Test], [CI], [Docs], [Chore]
  Examples:
    [Fix] cli: reject incomplete rows in --prompt-csv before loading weights
    [Feat] gradio: add interactive multi-event T2V/I2V demo
-->

### Motivation

<!--
Concisely describe the problem, root cause (for bug fixes), or goal of this PR.
Link related issues if applicable (e.g., Fixes #123). Keep the explanation self-contained.
-->

### Modifications

<!--
Provide a concise bulleted list of the changes made, referencing specific files or modules.
-->
-

### Verification & Results

<!--
Provide concrete, reproducible evidence that your change works.
- Unit tests: exact command, pass summary, and commit SHA.
- Numeric/core changes (attention, KV-cache, rollout): small random-config parity results (max abs/rel error).
  If you do not have access to full weights or sufficient GPU resources, note it here so maintainers can run the final end-to-end check.
- Performance/memory changes: GPU model, config, and before/after latency & peak VRAM.
- UI/demo changes (e.g., Gradio, streaming): screenshots or short clip.
- Note: temporary test files attached for review will not be merged into main; a brief reproducible command/steps in this section is also sufficient.
-->

- **Hardware / Env:** <!-- e.g., CPU-only / RTX 4090 / H100, PyTorch X.Y, CUDA X.Y -->
- **Tests run:**
  ```bash
  # e.g., pytest -q
  ```
- **Numerical / Accuracy check:** <!-- N/A, small-config diff, or multi-chunk rollout latent PSNR -->
- **Performance / Memory benchmark:** <!-- N/A or before/after table -->

### Details (Optional)

<!--
Include any additional design trade-offs, follow-up items, or edge cases only if needed.
-->

---

### Checklist

- [ ] **Title & Scope:** PR title follows `[Type] <scope>: <summary>` and the diff stays focused on a single concern.
- [ ] **No Default Regression:** Existing default training and inference behavior is unchanged unless explicitly intended and documented.
- [ ] **Tests & Validation:** Verification steps, test environment, and results are reported above (any temporary test files will be removed before merging into main).
- [ ] **Docs & Examples:** Updated `README.md` / `README_CN.md` / `docs/` if CLI arguments, requirements, or user-facing behavior changed.
- [ ] **License:** I agree that my contribution is licensed under the repository's existing `LICENSE`.
- [ ] **AI Assistance:** Check this box if AI tools were used to author or substantially edit this PR (and confirm all generated code has been human-reviewed and verified).

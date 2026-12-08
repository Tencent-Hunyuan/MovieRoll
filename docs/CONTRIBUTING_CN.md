# MovieRoll 贡献指南

[English](./CONTRIBUTING.md) · [返回 README](../README_CN.md)

感谢你关注并愿意为 **MovieRoll** 贡献代码！本文档说明项目的贡献流程、Pull Request（PR）格式规范、测试与验证标准以及开源协议条款。

---

## 1. 开源协议

所有提交到 MovieRoll 的外部贡献均默认遵循本仓库现有的 [LICENSE](../LICENSE)（**inbound = outbound**）。提交 Pull Request 即表示你同意所提交的贡献按照同一份 `TENCENT HUNYUAN COMMUNITY LICENSE AGREEMENT` 进行许可。

目前无需额外签署 CLA 或 DCO。

---

## 2. 贡献流程

1. **Fork 与分支：** 将本仓库 Fork 到你的个人 GitHub 账号下，并基于 `main` 分支创建开发或修复分支。
2. **直接提交 PR：** 对于 Bug 修复、文档更新、单元测试或独立功能，无需先提 Issue，可以直接提交 PR。如果涉及较大的架构改动，建议先提一个简短的 Issue 对齐设计与范围。
3. **保持 PR 聚焦：** 建议每次提交尽量小而聚焦，一个 PR 只解决一个问题。将不相关的重构与 Bug 修复或新功能混在一起会大幅增加 Review 成本。
4. **合并方式：** 本仓库偏好标准的 **merge commit（`merge`）** 而非 squash，请在提交前保持你的 commit 历史清晰可读。
5. **Draft PR：** 如果希望在早期就接口或设计方案征求反馈，可以先创建 **Draft PR**，并在描述中注明尚未完成的部分。

---

## 3. Pull Request 格式规范

### 3.1 PR 标题格式

参考 SGLang、vLLM 等社区的通用约定，PR 标题采用如下结构化格式：

```text
[Type] <scope>: <简明祈使句摘要>
```

**允许的 Type：**

| Type | 适用场景 |
| --- | --- |
| `[Feat]` | 新增功能或面向用户的能力 |
| `[Fix]` | Bug 修复（崩溃、输出异常、边界条件等） |
| `[Perf]` | 性能或显存优化 |
| `[Refactor]` | 不改变外部行为的代码重构 |
| `[Test]` | 新增或更新单元测试 / 集成测试 |
| `[CI]` | GitHub Actions、工作流或工程工具改动 |
| `[Docs]` | 文档、README、注释或示例更新 |
| `[Chore]` | 依赖管理、代码格式化或仓库日常维护 |

**常用 Scope：**
`inference`、`train`、`distill`、`kv-cache`、`attention`、`cli`、`sglang`、`vllm-omni`、`gradio`、`streaming`、`docs`、`ci`

**标题示例：**
- `[Fix] cli: reject incomplete rows in --prompt-csv before loading weights`
- `[Feat] gradio: add interactive multi-event T2V/I2V demo`
- `[Test] kv-cache: add CPU unit tests for hierarchical cache eviction`
- `[Refactor] attention: make optional attention backends lazy-loaded`

### 3.2 PR 描述内容

提交 PR 时请完整填写 [Pull Request 模板](./PULL_REQUEST_TEMPLATE.md)，包含以下部分：

1. **Motivation（动机）：** 说明该 PR 解决的问题或新增的功能。对于 Bug 修复，请简要说明 **根因（root cause）** 并关联对应 Issue（如 `Fixes #<id>` / `Closes #<id>`）。
2. **Modifications（修改内容）：** 用简洁的条目列出核心改动，并注明涉及的文件或模块。
3. **Verification & Results（验证与结果）：** 提供可复现的验证依据，包括测试命令、pytest 结果、数值误差对比、性能基准，或 UI/可视化功能的截图与短视频。
4. **AI 辅助声明：** 若在编写或大幅修改代码过程中使用了 AI 工具，请勾选模板中的对应选项，并确保所有生成代码均已经过你本人审核与验证。

---

## 4. 测试与验证标准

**提交 PR 并不要求你必须具备高端 GPU 环境或完整模型权重。** 我们根据改动类型采用 **两级验证标准（Two-tier verification）**：

### 第一级（Tier 1）—— 所有代码 PR 必选（贡献者完成）

- **通用逻辑 / CLI / 工具类改动：** 在纯 CPU 环境下完成验证（无需 GPU 与模型权重），并在 PR 描述中写明测试环境、验证命令/步骤与结果摘要。
- **数值或核心模块改动（attention、KV-cache、窗口去噪、训练/蒸馏损失等）：**
  - 使用**小尺寸、随机初始化配置**运行自包含验证，检查与参考实现的数值一致性（如通过 `torch.testing.assert_close` 报告最大绝对误差 / 相对误差），或验证索引与结构不变量。
  - 保证**默认路径零回归**：除非明确预期并写入文档，否则在未开启新选项时，原有的默认训练与推理行为必须保持不变。

> **关于测试文件的说明：** 为保持 `main` 分支精简、防止仓库文件数量膨胀，独立的 `tests/` 测试文件不会合入 `main` 分支。你可以在 PR 描述中附上简短的验证命令/步骤，也可以在 PR 中临时附带测试脚本方便维护者在 Review 时复跑——合入 `main` 前临时测试文件会被移除。

### 第二级（Tier 2）—— 端到端 / 真实权重验证（按条件补充或由维护者协助）

- 对于会影响模型输出、数值精度或长视频滚动生成表现的改动（如 attention 后端、KV-cache 重算/淘汰策略、推理加速等）：
  - 如果你已获取开源权重并拥有可用的 GPU 环境，建议补充一组固定随机种子下**多 chunk rollout** 的改动前后对比（如 latent 层面的误差 / PSNR 或视频效果对比），因为长视频中的误差漂移往往在跨 chunk 时显现。
  - 如果你**没有**完整权重或足够算力的 GPU 环境，只需在 PR 描述中明确注明；只要第一级（Tier 1）单元测试清晰且通过，维护团队会在 Review 合并前补充端到端参考一致性校验。
- 对于**性能 / 显存优化类 PR**（`[Perf]`）：请注明硬件环境（GPU 型号、CUDA / PyTorch 版本）、完整启动命令/配置，以及改动前后的推理速度（FPS 或秒/chunk）和峰值显存对比。

---

## 5. 代码质量要求

- **最小化改动面：** 尽量保持改动精简，避免顺手修改不相关的文件。
- **清晰的错误提示：** 对用户输入（CLI 参数、CSV 格式、缺失的可选后端等）尽早做校验，避免加载完大权重后才报错。
- **同步更新文档与示例：** 如果新增或修改了命令行参数、配置 profile 或安装依赖，请在同一个 PR 中同步更新 `README.md`、`README_CN.md` 或 `docs/` 下的对应说明。
- **禁止提交大体积二进制文件：** 请勿将模型权重、大体积音视频文件或临时输出提交到 Git 仓库。

---

## 6. Review 与合并流程

1. 确认你的 PR 符合上述标题规范、模板要求及第一级（Tier 1）验证标准。
2. 维护者将对代码设计、测试覆盖进行 Review，并在需要时运行端到端参考一致性验证。
3. 根据 Review 意见通过清晰的后续 commit 进行修改（Review 期间尽量避免 force-push，除非需要 rebase 到 `main` 解决冲突）。
4. 获得批准且所有必要检查通过后，维护者将合并你的 PR。

再次感谢你为 MovieRoll 社区贡献力量！

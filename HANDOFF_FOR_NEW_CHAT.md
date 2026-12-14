# 新对话交接说明：QGEA 823 代码整理与发布

更新时间：2026-12-14（Asia/Shanghai）

## 当前任务

当前工作是把多模态实体对齐 Agent 的关键代码和说明整理成一份便于其他 AI 阅读的独立代码包，并提交到 GitHub。用户明确说过不要求代码一键复现实验结果，优先把框架逻辑讲清楚；不得改动原实验项目和论文目录，应在额外目录中工作。

这项工作不等于继续跑大规模实验、训练模型或调参。此前对提高指标、扩大数据集和训练 Planner 的大量历史要求属于早期研究阶段，当前发布整理任务没有授权重新启动这些工作。

## 工作区与 Git 状态

- 独立工作副本：`/gly/tongqiang/dongyufeng/QGEA`
- GitHub：`MagicalShadowSSS/Agent`
- 工作分支：`qgea-823`
- 该副本的 `main` 对应上游提交 `115cb64`。发布整理在独立分支进行，没有在原实验目录或论文目录中操作。
- 最近已知本地提交：`c2bb3bf`，提交说明为 `Record published QGEA handoff state`。发布包的主要提交是 `c6bb4ab`，提交说明为 `Package QGEA 823 Agent framework`。
- 远端地址使用 SSH：`git@github.com:MagicalShadowSSS/Agent.git`。新会话接手时先运行 `git status -sb`、`git log -3 --oneline --decorate` 和 `git branch -vv`，确认本地与远端是否一致，再决定是否还要推送。

原始实验代码和论文文件不在这个独立工作副本中，避免对它们做修改。发布包根目录中的 `qgea/`、`docs/`、`README.md` 等是这份独立副本的整理内容。

## 发布包内容

- `qgea/`：两轮 Agent 主循环、Planner/Choice 接口、M/N Predictor、EVSI、Reader、证据读出、资产加载和记录轨迹回放。
- `docs/architecture.md`：方法流程、组件接口和状态变化。
- `docs/assets-and-setup.md`：外部数据、模型及本地资源布局。
- `docs/source-map.md`：整理后的模块与原研究代码位置的对应关系。
- `docs/evidence-and-limitations.md`：冻结评测数字、证据边界和已知局限。
- `configs/`：回放配置示例和候选代码路径示例。
- `scripts/`、`tests/`：轻量检查和协议配置测试。
- `HANDOFF_STATUS.md`：较短的发布状态摘要。本文件是给新对话使用的完整交接说明。

发布包的定位是让读者理解框架和代码结构。它没有带入私有数据、权重、完整在线 VLM 服务、训练入口或完整的冻结 v69 候选生成实现。`qgea.replay` 使用历史 Planner/Choice 记录并重算中间决策，不会自行调用在线 Planner/Choice 模型。

## 框架逻辑

候选生成被视为上游冻结输入，Agent 接收固定 Top-10 和有限 Preview。Gold 只用于离线训练、构造标签和评估，不进入 Planner、Predictor、Reader 或 Choice 的在线输入。

每个源实体最多进行两轮证据读取。Planner 根据候选 Preview、历史真实 Receipt、已执行操作和剩余预算返回 `STOP` 或 `CONTINUE`，并给出可执行的问题操作池。Planner 负责提出问题和判断是否继续，最终执行哪道问题由 Predictor 与 EVSI 决定。

Predictor 输出每个候选在 Match 与 Non-match 假设下观察到 Support、Conflict、Unknown 的条件概率。EVSI 比较当前首选候选与竞争候选，枚举九种观察组合来估算候选问题对当前决策的预期价值。首轮使用二元先验，第二轮利用首轮 Receipt 的可用观测更新比较状态。Reader 执行选中的操作，返回候选级 Observation、原始证据测量、引用和可用图像。Choice 及学习型证据读出使用累计 Receipt 更新候选选择。第二轮 Planner 能读取真实的第一轮 Receipt。

操作集合为 `attribute`、`incident_roles`、`neighbor_roles`、`source_photo`、`next_source_photo`、`outgoing`、`incoming`。每种操作不能重复执行，`next_source_photo` 受 `source_photo` 前置条件限制。`Unjudgeable` 表示证据不可判读，不应并入 S/C/U。

除 Planner 的 `STOP`、没有合法问题、EVSI 无有效正收益和两轮预算耗尽外，冻结流程还包含首轮后的校准 margin early exit，阈值为 `4.452734096836643`。该停止策略的独立泛化证据有限，写作时应如实说明。

详细信息以发布包中的 `docs/architecture.md`、`docs/evidence-and-limitations.md` 和源代码为准。本段是便于新会话快速恢复上下文的概述。

## 已有结果及其解释边界

冻结报告记录的是 FBDB15K 上曾反复用于开发的 1,000 条样本：Top-10 Gold 覆盖 833 条，Direct 为 763，Full 两轮为 823，只执行第一轮为 814，五个 Random 种子的平均值为 813.8，使用完整合法模板池加 EVSI 为 824。第二轮改对 12 条、改错 3 条，净增 9 条。

这些数字来自重复开发集，开发过程中比较过多个版本，不是独立测试结果。完整合法模板池达到 824，高于动态问题池的 823，因此当前证据不能支持“动态问题池优于完整固定问题池”的结论。项目没有合格的独立留出测试数据可以据此宣称泛化。

## 已做的检查

先前发布整理记录称，已完成 Python 编译/语法检查、3 个协议与配置测试、QGEA 模块导入检查、回放 CLI 帮助检查和候选 CLI 帮助检查。未进行训练、完整数据评估或新的独立测试。`sentence-transformers` 在执行轻量检查的 `hashkg` 环境中不可用，因此候选生成没有运行。

如果新会话要复核这些检查，可在独立副本中执行：

```bash
cd /gly/tongqiang/dongyufeng/QGEA
python scripts/check_repo.py
python -m unittest discover -s tests -v
python -m qgea.replay --help
```

不要把轻量测试表述为完整复现或实验验收。

## 用户约束与操作边界

- 原项目、原实验数据和论文目录保持不动。所有整理只在独立 QGEA 副本中进行。
- 用户明确不要求此发布包能独立复现实验，重点是使其他 AI 能读懂框架逻辑和代码。
- 不把开发集结果写成独立测试结论，不隐去静态问题池略高于 Full 的结果。
- 不提交私有数据、模型权重、凭据、服务地址秘密或大型实验缓存。提交前检查 Git diff 与待提交文件。
- 若后续确需下载资源，先遵守工作区 `AGENTS.md` 中的下载规则。下载不得经过用户 VPN 或代理；预计新增量达到 1 GB 时必须先获得明确授权。当前发布整理不需要下载。
- 推送 GitHub 时沿用已验证的直连 SSH 配置并绕过所有代理环境变量。直连失败就报告，不得切换到用户 VPN 或代理。

## 接手后的建议顺序

1. 阅读本文件、`HANDOFF_STATUS.md`、`README.md`、`docs/architecture.md`、`docs/evidence-and-limitations.md` 和 `docs/source-map.md`。
2. 检查 `qgea-823` 分支工作区与远端状态，确认本文件是否已提交、远端分支是否已包含此前发布提交。
3. 如果用户只需要代码包与框架说明，确认交付目录和 GitHub 分支即可，不启动训练或大规模评测。
4. 如果用户要求继续完善发布包，先检查只读 `git diff`，只修改独立副本中的目标文件，运行轻量检查，再提交到 `qgea-823`，不改 `main`。
5. 若后续要做真实在线复现或研究实验，先明确需要恢复的外部数据、权重、VLM 提示词与服务调用实现。当前包并不包含这些依赖，不能仅靠现有代码声称结果可复现。

## 尚未完成或未验证事项

- 需要新会话核对 GitHub 上 `qgea-823` 的远端 HEAD 与本地提交是否同步。
- 当前包没有在线 Planner/Choice 模型适配器和完整原始训练入口。
- 没有重新进行全量轨迹回放、训练或独立测试。
- 候选目录提供的是原始数据候选生成研究路径，不是生成冻结评测所用 v69 Top-10 的完整实现。

这些事项属于后续范围，除非用户在新对话中明确要求，否则不应自动扩大工作范围。

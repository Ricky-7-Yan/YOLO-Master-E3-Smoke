# E3 五族混合系统路由透视镜：8.24 准入 Smoke

Owner：严瑞琦（GitHub：`Ricky-7-Yan`）

状态：**PASS — 仅完成准入 Smoke，不宣称完成 P0。**

本仓库是 E3 准入审核包：在已部署 YOLO-Master 上，以非侵入 forward hook 对 MoT 单族采集一次 coco8 routing snapshot，提供结构化日志、静态图、字段字典、开销测量方案与风险降级。没有修改 YOLO-Master 核心 `forward`，没有提交上游 PR。

## 准入材料映射

| 准入项 | 材料 |
| --- | --- |
| 环境安装 | `artifacts/smoke/admission-20260824/environment.json` |
| 基线/最小任务 | 本 README“版本与边界”及 `docs/requirements.md` |
| 复现命令 | `run_smoke.cmd`；单元测试 `run_tests.cmd` |
| 配置文件 | `configs/e3_smoke.yaml` 与运行时副本 |
| 完整日志 | `artifacts/smoke/admission-20260824/full.log` |
| 结果证据 | `summary.json`、`routing_snapshot.jsonl/png`、`manifest.sha256.json` |
| 设计说明/字段字典 | `docs/smoke-design-and-schema.md` |
| 开销方案/风险降级 | `docs/overhead-and-risk-plan.md` |

## 一条命令复现

本仓库的 E3 目录与已部署的 `YOLO-Master-baseline` 目录同级。在 Windows CMD 中执行：

```bat
cd /d "C:\path\to\E3-五族混合系统路由透视镜"
run_smoke.cmd
```

单元测试：

```bat
run_tests.cmd
```

脚本自动使用相邻 `YOLO-Master-baseline\.venv`。首次运行若本地没有 coco8，会下载约 433 KB 数据。

## 实测结果

- 数据：coco8 val 第 1 张图，SHA-256 `4c28394898302bef227834d63498a0fc54e4295f11c590c8a8ebcba51347bc03`。
- 模型：随机初始化 MoT-n，2,927,512 参数，CPU，`imgsz=64`。
- hook：4 个 `C2fMoT` 模块均生成快照，前向后 hook 全部移除。
- 结果：3/3 单元测试通过；4/4 路由记录通过负载归一化和有限值检查。
- 输出：专家负载、路由熵、归一化熵、Gini、主导专家占比、混合权重、aux loss 状态、Top-K 与原始快照。
- 最终归档运行的单次 forward 观察值为 40.448 ms。该值没有 off 对照、warm-up 与重复，**不作为 P1“训练减速<10%”结论**。
- 随机初始化单图的负载只证明采集链路，不用于判断训练后路由坍塌或模型精度。

![E3 准入 Smoke 静态图](artifacts/smoke/admission-20260824/routing_snapshot.png)

## 版本与边界

- 官方公共基线：`acce839c7e895d6b179de7f7093fa879e237cc7b`。
- 本地运行源码：`2b546c86a9574d794238bcf901fb9fd8f61ef01d`；上游已有路由接口不计作个人新增。
- `e3-routing-smoke/v0.1-candidate` 仅是准入候选字段，不是已冻结的 P0 三族统一 schema。
- 当前只覆盖 MoT；MoE/Latent 适配、实时面板和 token 原图热图均属于后续阶段。


# 准入 Smoke 设计与字段字典

## 1. 目标与非目标

目标：证明在锁定版本相关代码上，能对 coco8 的真实图像完成一次 MoT 前向，使用 forward hook 获取结构化 routing snapshot，并生成可审查静态图和完整证据包。

非目标：不训练模型、不评估 mAP、不判断路由是否坍塌、不统一三族、不证明训练减速<10%、不提交上游 PR。

## 2. 数据流

```text
coco8 val image
  -> RGB/255 + 64x64 Smoke resize
  -> random-init MoT-n eval forward on CPU
  -> C2fMoT post-forward hooks (4 modules)
  -> detached source snapshot
  -> candidate normalizer + invariant checks
  -> JSONL + summary + PNG + full log + SHA256 manifest
```

hook 回调返回 `None`，不替换模型输出；`try/finally` 保证句柄移除。单元测试使用 toy `C2fMoT` 验证输出前后完全一致且 `_forward_hooks` 归零。

## 3. 候选字段字典（v0.1，仅用于 Smoke）

| 字段 | 类型/单位 | 定义 | 缺失/边界规则 |
| --- | --- | --- | --- |
| `schema_version` | string | `e3-routing-smoke/v0.1-candidate` | 仅候选，不代表 P0 已冻结 |
| `run_id` | string | 复现运行标识 | 同一次运行保持一致 |
| `captured_at` | ISO-8601 | 带时区采集时间 | 不用于性能排序 |
| `family` | enum | 当前 `mot` | 其他族尚未支持 |
| `module_name/type` | string | `named_modules()` 路径和类名 | 必须能定位源码对象 |
| `num_experts` | int | 当前模块专家总数 | 必须 >0 |
| `top_k` | int | 每样本激活专家数 | 必须满足 `1<=K<=E` |
| `expert_load` | float[E] | 非负 usage 归一化后的专家占比 | 总和误差须 <1e-6；原 usage 留在 source snapshot |
| `expert_load_sum` | float | 归一化后总和 | 用于机器校验，应为 1 |
| `routing_entropy_nats` | float | `-Σ p_i ln p_i` | 自然对数；无有效负载时为 0 |
| `routing_entropy_normalized` | float[0,1] | 熵除以 `ln(E)` | 允许浮点 `-0.0`，展示按 0 处理 |
| `load_gini` | float[0,1] | 专家负载 Gini，0 越均匀 | 需与专家数一起解释 |
| `dominant_expert_share` | float[0,1] | 最大专家负载占比 | 单 batch Top-1 为 1 不等于长期坍塌 |
| `mean_mixing_weights` | float[E] | 当前 MoT wrapper 的平均路由权重 | Smoke 中与 normalized load 同源；未来适配器可区分 |
| `aux_loss.state` | string | 本次是 `observed_eval_forward` | eval 的 0 不可外推训练状态 |
| `aux_loss.value/finite` | float/bool | 来源 snapshot 的 aux 值与有限性 | 不可用时显式 null/unsupported |
| `usage_scope` | enum | rank-local/global 等 | 本次 rank-local |
| `global_usage_available` | bool | 是否做过跨 rank 聚合 | 本次 false |
| `output_shape` | int[] | 被 hook wrapper 的输出 shape | 仅诊断定位 |
| `source_snapshot_keys` | string[] | 原始快照键列表 | 用于发现字段漂移 |
| `source_snapshot` | object | detached 原始快照 | 保存族特有 dispatch/finite/scene 信息 |

## 4. 派生指标公式

令非负负载 `u_i`，`p_i=u_i/Σu_i`，专家数为 `E`：

- 路由熵：`H=-Σ p_i ln(p_i)`；归一化熵 `H/ln(E)`。
- 主导专家占比：`max_i p_i`。
- Gini：对负载升序 `x_(i)`，`G = 2Σ i*x_(i)/(EΣx) - (E+1)/E`。

Smoke 测试包含均匀 `[1,1,1]` 与极端 `[1,0,0]` 两个已知分布，分别验证归一化熵/Gini 为 `1/0` 与 `0/2/3`。

## 5. 成功判据

1. 命令退出码 0，日志以 `result=PASS` 结束；
2. 真实 coco8 文件路径和 SHA-256 被记录；
3. 4 个 `C2fMoT` 均产生一条快照；
4. 所有 load 非负、归一化和为 1、aux/概率有限值诊断正常；
5. hook 在前向后全部移除，基线 Git 工作树无改动；
6. JSONL、PNG、config、environment、summary、full log 和 manifest 同时存在。

## 6. 静态图契约

- 左图：模块×专家的负载热图，逐格显示精确占比；适合观察稀疏选择矩阵。
- 右图：同模块的归一化熵与 Gini 横向对比；两种颜色并配 legend，避免只依赖颜色。
- 标题明确“one coco8 image / random-init / CPU”，防止图被脱离上下文误用。
- 数据不足以画趋势图，因此不使用折线图；精确值仍保留在 JSONL。

## 7. 当前实测解释

前三个模块为 Top-2，正好有两个专家各 0.5；最后模块为 Top-1，仅一个专家为 1.0。这个结果与配置中 K 值和 sample-sparse dispatch 一致，证明 collector 能区分路由稀疏程度。它不证明 E2 从未被使用：只测了 1 张图、batch=1，且模型随机初始化。


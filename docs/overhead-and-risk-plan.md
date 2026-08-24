# P0–P2 后续路线（尚未实施）

状态声明：本文是 8.24 设计与降级方案，不表示对应功能已经开发。正式工作从导师锁题和协作边界确认后开始。

## 1. P0 设计：先形成三族最小闭环

建议增量顺序：MoT 适配器固化 → Latent → MoE → schema 评审冻结 → 三族相同输入/相同输出目录 → 静态图与契约测试。每一步都保留 unsupported 字段，不为了“统一”丢失族特有信息。

P0 候选最小公共字段：run/model/data/step/module identity、family、granularity、num_experts/top_k、expert_load、routing_entropy、mixing_weights、aux state、finite diagnostics、source fields、schema version。MoT/MoE/Latent 各至少一个真实 coco8/mini 模型完成结构化日志与静态图。

P0 完成线：三族均有同一命令入口、同一 JSON Schema 校验、相同图表接口、正/负契约测试、已知 unsupported 列表；不能只把三个旧脚本放进同一目录。

## 2. 开销测量方案（准入必交，尚未执行正式 benchmark）

### 2.1 研究问题

hook/标准化/落盘分别增加多少延迟、CPU/GPU 内存和磁盘量？P1 的“训练减速<10%”应比较完整训练 step，而不是只比较一次 forward。

### 2.2 配对实验矩阵

| 因子 | 水平 |
| --- | --- |
| instrumentation | off；hook+in-memory；hook+JSONL；hook+JSONL+图（图按 epoch，不按 step） |
| family | MoT、MoE、Latent |
| phase | inference forward；training forward+backward+optimizer |
| device | 本机 CPU 做开发；统一 NVIDIA GPU 做正式 P1，设备分开报告 |
| batch/imgsz | 固定至少一组 mini 配置；正式值在锁题后与导师确认 |
| seed/input order | 固定 seed 与样本顺序；同进程 ABBA/BAAB 交替 |

### 2.3 测量协议

1. 同一进程构建模型和数据，先 warm-up 20 step；正式记录至少 100 step，重复 5 轮。
2. GPU 用 CUDA events 并在边界 synchronize；CPU 用 `perf_counter_ns`。同时记录 total wall time。
3. 训练比较必须包含 forward、loss、backward、optimizer；图表生成移到 epoch 末并单独计时。
4. 记录 median、P95、均值、标准差、每轮原始值；计算配对 slowdown `(on/off-1)*100%` 和 bootstrap 95% CI。
5. GPU 记录 `max_memory_allocated/reserved`，CPU 记录进程 RSS 峰值；记录 JSONL 字节/step 与图表字节/epoch。
6. 同时验证统计等价性：开关观测前后模型输出/损失在容差内一致、hook 数量归零、不持有计算图。

### 2.4 P1 判读线

- Go：三族 training step 的配对 slowdown 中位数均 <10%，且 95% CI 上界不显著超过 10%；输出/损失等价性和内存增长检查通过。
- Needs optimization：中位数 <10% 但 CI 穿过 10%，增加重复或降低日志频率后重测。
- No-go/降级：仍 ≥10%，降级为采样记录（每 N step）、epoch 聚合、异步落盘；静态图绝不每 step 生成。
- CPU 数据只作开发证据；正式 GPU 结论必须写真实型号、驱动、CUDA/PyTorch、功耗/共享状态，不能用估算冒充实测。

最终归档 Smoke 的 40.448 ms 是单次 on 观察值，缺少 off 对照和 warm-up，明确排除在上述 P1 判读之外。

## 3. P1 设计：实时面板但保持数据面独立

建议先实现 writer-neutral event stream，再接 TensorBoard/W&B/本地 Web 面板中的一种。consumer 只读 schema，不导入模型内部类；若 UI 故障，训练与 JSONL 仍应继续。高频 step 只记录数值，热图/直方图降频聚合。

## 4. P2 设计：token 热图先设可行性门

只有当某路由族真实提供 token/空间位置到专家的分配矩阵时，才能叠加原图。建议可行性门：

1. 明确路由张量 `[B,H,W,E]` 或可逆 token→空间映射；
2. 验证 resize/stride/letterbox 坐标变换；
3. 同一图片不同层/专家可切换；
4. 输出与原始分配的一致性可单测；
5. 2 分钟 demo 能从命令启动、选择样本、展示层/专家并导出证据。

若 MoT 当前只有 sample-level sparse usage，则把它标注为不支持 token overlay，不插值伪造空间热图；P2 主路线转向具备 token logits 的族，MoT 保留 layer/sample 视图。

## 5. 风险与降级

| 风险 | 可观测信号 | 主处理 | 降级交付 |
| --- | --- | --- | --- |
| 各族字段语义不同 | 同名字段 shape/粒度不一致 | 适配器+granularity+source keys | 先支持 MoE/MoT/Latent，其他族 explicit unsupported |
| hook 引入训练开销 | slowdown/内存越线 | 降频、聚合、异步 writer | 仅 epoch snapshot 与静态图 |
| snapshot 持有计算图 | RSS/显存随 step 增长 | 强制 detach/cpu/scalar，泄漏测试 | 只记录摘要，不保留 logits |
| aux=0 被误解 | eval 与 train 混用 | `state/training/enabled` 分字段 | unknown/null，不写 0 |
| token 映射不可得 | 无空间路由 tensor | 只支持有真实映射的族 | layer×expert 热图，不伪造原图 overlay |
| 本地无 CUDA GPU | 无法完成正式训练开销 | CPU 开发，申请统一 GPU 窗口 | 先交 P0/P1 工程闭环，GPU benchmark 排期固化 |
| 与其他课题接口冲突 | consumer 自建字段 | schema RFC、版本与迁移文档 | 冻结最小 v1，扩展字段走 optional namespace |

## 6. 推荐下一步（锁题后）

第一步不是做 UI，而是提交 schema RFC：列出三族原始字段映射、粒度、缺失语义和 JSON Schema。预期效果是把“能采集”升级为“能稳定被下游使用”，并提前暴露 token/scene/aux 等不可强行统一的边界。随后才实现三族适配器和同预算开销 harness。

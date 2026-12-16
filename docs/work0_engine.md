# Work0 引擎结构与冒烟测试

调用方继续使用 `OffloadEngine`。引擎负责请求调度、前向和采样。两个显存模块通过 mixin 共享引擎状态，保留原来的方法名和调用方式。

| 入口 | 职责 |
|---|---|
| [moe_loader](../nanovllm/engine/moe_loader.py) | 选择模型，加载各层权重，绑定专家 |
| [offload_runtime](../nanovllm/engine/offload_runtime.py) | Qwen3、DeepSeek、Instella 共用的专家存储、缓存与运行时初始化。未绑定的占位模块会报错 |
| [hbm_arena](../nanovllm/engine/hbm_arena.py) | 分配 KV 与专家池，处理混合驻留，执行 grow_cap 和 shrink_cap |
| [hbm_policy](../nanovllm/engine/hbm_policy.py) | 按周期或 KV 余量决定何时调整分区 |
| [offload_engine](../nanovllm/engine/offload_engine.py) | 组织推理步骤，调用分区策略，汇总指标 |

## 回归范围

[运行脚本](../scripts/work0_regress.sh) 按顺序检查缓存、Qwen3 MoE 子模块、四种模拟布局和完整模型。每项限时 96 小时。运行目录放置源码包 source.tar.gz 和脚本 run.sh，在同目录重新执行可校验输入和已完成结果。完整模型测试只用稠密专家。压缩、增量秩块、整份秩块仅检查共享显存布局及分区转换。

[完整模型冒烟](../scripts/work0_smoke.py) 在单卡加载 Qwen3-30B-A3B BF16，使用一条手写英文提示 The capital of France is，在起点提交，生成 4 个 token。检查输出长度、词表范围、换入次数、在线扩容和手动缩容后的分配器不变量。单次 TTFT 仅用于诊断。

## 2026-12-16 验收

longjing-1 GPU 2，退出码 0，四项日志和 smoke.json 校验通过。缓存 10/10，MoE 子模块最大绝对误差 1.16e-10，四种布局均通过。完整模型加载 48 层，输入 5 token，生成 ` Paris. The capital`。单次 TTFT 7.90 秒，专家换入 2,102 次。76 个共享单元中专家占用从 48 自动增至 52，手动回收后恢复 48。未测其他模型和持续负载。

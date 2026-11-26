# longjing-1 冒烟测试与论文实验覆盖情况

日期 2026-11-26。远端环境为 `.venv-torch27`。本次补跑在 `longjing-1` 的 GPU 0（RTX 3090）上依次执行，每项使用独立进程。模型路径在运行时覆盖，测试源码未修改。

## 已取得的测试结果

| 测试 | 结果 | 证据 |
|---|---|---|
| DeepSeek-MoE-16B-Base offload | 通过 | 两条手写输入均生成文本，约 9.5 s，TTFT 均为 4.43 s，decode 9.1 tok/s，进程退出码 0 |
| CPU attention 吞吐 | 失败 | 单次实测 4.8 tok/s，断言要求严格超过 10 tok/s |
| Qwen3 offload | 通过 | 两条请求均完成，9.6 s，TTFT 均为 5.73 s，decode 7.7 tok/s，端到端 3.1 tok/s，退出码 0 |
| Qwen3 prefetch correctness | 通过 | 512 个 token 覆盖第 0 层 128 个专家。余弦相似度 1.000000（日志精度），平均绝对差 7.5088e-06，相对差 5.26e-05，无 NaN，`VERDICT: OK`，退出码 0 |
| Instella offload | 通过 | 两条请求均完成，5.5 s，TTFT 均为 2.33 s，decode 14.6 tok/s，端到端 8.4 tok/s，退出码 0 |

DeepSeek 使用 FP8 专家卸载。共享模型目录的专家缓存文件写入失败，该次推理仍通过 RAM 缓存完成。CPU attention 与 DeepSeek 沿用此前实测结果。

### 生成冒烟测试的批次耗时

```text
Qwen3     ███████████████████  9.6 s
DeepSeek  ███████████████████  9.5 s
Instella  ███████████          5.5 s
```

各次运行只处理两条手写请求。Qwen3 使用 BF16 专家和 16 token 生成上限，DeepSeek 与 Instella 使用 FP8 专家和 24 token 上限。图展示脚本报告的单批次耗时，配置差异限制了横向比较。

Qwen3 的第一条续写以 `Paris` 开头，第二条继续列举多种颜色。Instella 两条输出分别以 `Paris` 和 `red, blue, yellow.` 开头，随后重复了角色标记 `<｜Assistant｜>`。这两项通过的依据是推理链路完成并生成文本。Qwen3 prefetch 的余弦比较范围为单层专家输出，只覆盖本次预取同步路径。

测试读取 `~/models/Qwen3-30B-A3B` 和 `~/models/Instella-MoE-16B-A3B-DPO`，分别生成了 BF16 和 FP8 的专家缓存文件。两次模型生成测试报告的 `disk_misses` 均为 0。

## 论文主张与实验入口

| 主张 | 当前入口与证据 | 仍需验证 |
|---|---|---|
| C1 阶段对 HBM 切分的偏好不同 | `bench_serving.py` 支持 cap、KV 和 fetch 策略扫描，仓库有历史曲面和受约束切分图 | 在同一 HBM 预算下重建切分曲线，并加入 batch=1 对照，才能支持“仅批量时可见” |
| C2 streaming 存在 cap floor | benchmark 包含 top-k 与 streaming，提纲记录历史阈值及 TTFT 差异 | 在本机跨阈值重复测量，并验证 streaming depth 对阈值的影响 |
| C3 动态分页与控制 | `SuperCellAllocator` 已实现，benchmark 有 `adaptive --unified` 路径 | 当前 adaptive 每步依据空闲 KV 水位调节，不能直接作为提纲所述 cost-model hill-climb 已接通的证据。需验证分页开销、调整频率和控制器行为 |
| C4 端到端优于最佳静态及 prior work | 有内部静态和动态比较入口 | 需要公平的最佳静态扫描、同预算对照、多次重复和可验证的 WiSP / DuoServe 基线。本副本未找到这些外部基线的可复现入口 |
| 数值正确性与公平性 | 有 prefetch 正确性脚本，提纲记录了 logit cosine 与 prefix-cache 隔离方法 | 需针对论文所用配置重测，确认缓存清理和同一输入在各 benchmark arm 中生效 |

提纲开头记录了 **4090 / Gen4 上动态方案未胜过所有静态切分**。摘要式结论中的普遍胜出需要收窄，再对明确的工作负载验证最大遗憾或过载场景收益。提纲引用的 `summary_4090.md` 和 `repro_4090.md` 未在本地副本找到。

## 仓库已有的历史图

下图来自仓库历史数据，本轮没有重测曲线。

![历史 cap 与 KV 受约束切分结果](../docs/figures/cap_kv_constrained.png)

[图对应的数据](../docs/figures/cap_kv_constrained_data.json) · [论文提纲](../docs/paper_outline.md) · [Benchmark 入口](../scripts/bench_serving.py)

## 复现实验的前置条件

模型文件已就绪。当前账号的家目录中尚未找到原实验的 DeepSeek 请求池。需要取得原始池或按固定版本、tokenizer、种子和 token 映射重建。重建后保存输入清单、benchmark JSON、逐次日志和聚合报告。先补冒烟与正确性测试，再按同预算、相同请求与到达过程比较静态和动态配置。

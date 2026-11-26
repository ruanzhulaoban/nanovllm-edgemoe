下面按我们刚讨论的方案写完整数据流：**单张低显存 GPU 负责 attention、router 和采样，CPU 与 GPU 各自常驻一部分完整专家。路由到 CPU 专家的 token 激活按批送到 CPU，CPU 算完一组就流式回传。** 这是拟议设计。当前 Nano-vLLM 分支的默认专家路径是把权重搬到 GPU 后计算，现有 `CPU lane` 负责的是部分长序列的 decode attention。 [当前专家计算路径](/D:/bandori-op/GMY/nano-vllm-mm_20261123_225135/nanovllm/engine/expert_offload.py:681) · [CPU lane](/D:/bandori-op/GMY/nano-vllm-mm_20261123_225135/docs/cpu_lane.md)

## 1. 启动时放好权重和缓冲区

| 位置 | 放什么 |
|---|---|
| **磁盘** | 模型 checkpoint 和 tokenizer 文件。启动时从这里加载权重。 |
| **CPU DRAM** | CPU 常驻专家的 `gate/up/down` 权重，按 CPU kernel 所需布局预打包。另有请求队列、调度元数据，以及用于收发激活的页锁定缓冲区。 |
| **GPU 显存** | Embedding、attention、router、GPU 常驻专家、LM head、KV cache 池，以及打包和合并用的临时缓冲区。 |

静态放置下，引擎为每层保存一张 `expert_id → 执行设备、本地权重位置` 的表。权重加载完成后，常规 serving 的 PCIe 数据主要是**激活、路由元数据和 CPU 专家输出**。GPU 专家可按 kernel 的 tile 布局打包，静态驻留时可以直接放进预先分配好的空间。

## 2. 请求进入，调度器组一轮 batch

1. **CPU 接收请求并分词。** 为每条请求记录 prompt token IDs、已处理位置、生成长度和采样参数。
2. **调度器根据 token 预算和空闲 KV 块选请求。** Prefill 一次可以带多个请求的 prompt token。低显存下也可以切成多个 prefill chunk。Decode 通常为每条活跃序列带入一个新 token。启用混合调度时，一轮可以同时包含两类 token。
3. **准备 KV 块表和输入元数据。** 若命中前缀缓存，复用已有 KV 块，本轮主要计算尚未处理的后缀。把本轮 token IDs、位置、块表及写入位置等输入准备到 GPU。 [本项目块管理器](/D:/bandori-op/GMY/nano-vllm-mm_20261123_225135/nanovllm/engine/block_manager.py) · [本项目调度器](/D:/bandori-op/GMY/nano-vllm-mm_20261123_225135/nanovllm/engine/scheduler.py)

## 3. 每层先在 GPU 算 attention，再把 FFN 工作分流

```text
GPU 上的 hidden state
    ↓
Attention：读取历史 KV，写入当前 token 的 KV
    ↓
Router：为每个 token 产出专家 ID 和路由权重
    ├─ GPU 路径：按专家分组 → GPU 专家 FFN → 加权累加 ───────────┐
    └─ CPU 路径：打包激活和任务表 → PCIe 下传                    │
                              → CPU 按专家合批执行 FFN           │
                              → 按 token 加权累加 → PCIe 回传 ──┤
                                                               ↓
                                            GPU 合并两侧输出 → 下一层
```

**GPU 的 attention** 用当前层的 hidden state 算 Q、K、V。Prefill 按因果掩码处理本轮输入，并写入这些 token 的 KV。Decode 写入新 token 的 KV，同时读取该序列已有的 KV。随后 router 给每个 token 选出 top-k 专家。**同一 token 可以同时命中 CPU 专家和 GPU 专家，两边各算自己的贡献。**

CPU 分支可以这样组织：

| 步骤 | 数据怎么走 |
|---|---|
| **GPU 打包** | 从 `[本轮 token 数, hidden_size]` 收集 CPU 需要的激活行，形成一块连续缓冲区。任务表记录 `激活行号、专家 ID、路由系数`。同一个 token 命中多个 CPU 专家时，可以只拷贝一份输入，让多条任务引用它。 |
| **GPU → CPU** | 将激活和任务表异步拷到页锁定内存。传输完成事件触发 CPU 读取。GPU 在此期间执行自己那组专家。 |
| **CPU 计算** | CPU 按专家把 token 合成小矩阵，用本地权重做 FFN。然后乘上各自的路由系数，按 token 累加到 CPU 输出缓冲区。 |
| **CPU → GPU** | 一组 token 的 **CPU 专家贡献全部齐了**，就可以回传这组 token 的部分输出及对应行号。GPU 收到一组就能开始合并。 |
| **GPU 合并** | 按原 token 位置把 CPU 部分输出加到 GPU 部分输出上。按整批逐层执行时，这一层所需结果齐备后才推进到下一层。 |

这里有个关键的调度取舍。**按专家合批**有利于 CPU 复用权重，**按 token 完成度回传**有利于尽早交回结果。如果一个 token 同时命中两个 CPU 专家，等两份贡献先在 CPU 加起来可以少传一行，但也可能延迟第一份结果。实现上可以用双缓冲，让第 1 组回传时 CPU 继续算第 2 组。缓冲区要等异步拷贝完成事件后才能复用。

## 4. 最后一层之后，采样并继续 decode

- **Prefill 完成的请求**取最后一个 prompt 位置的输出，经 GPU 上的 LM head 和采样得到第一个生成 token。分块 prefill 的请求要等最后一段输入处理完才进入这一步。
- **Decode 请求**每轮得到一个新 token。采样结果回到 CPU，用于更新请求状态、检查 EOS 或长度上限、增量反分词并流式返回用户。未完成的请求参加后续轮次，生成的 token 成为下一轮输入。
- **请求结束**后，调度器释放它对 KV 块的引用。共享前缀块继续按引用计数和缓存策略管理，腾出的容量可以接纳其他请求。 [推理步入口](/D:/bandori-op/GMY/nano-vllm-mm_20261123_225135/nanovllm/engine/offload_engine.py:572) · [KV 块释放逻辑](/D:/bandori-op/GMY/nano-vllm-mm_20261123_225135/nanovllm/engine/block_manager.py:98)

## 5. 这条路径上实际传了多少数据

假设 hidden size 为 **2048**，输入和返回都用 **BF16**。一个 token 的激活行是 **4 KiB**。如果它命中 CPU 专家，且能做到**输入去重、CPU 侧先合并所有贡献**，那么每个 MoE 层约传 **4 KiB 下行 + 4 KiB 上行**，另加少量元数据。比如本层有 **256 个不同 token** 走 CPU 分支，激活和结果合计约 **2 MiB**。这笔流量在每个实际走 CPU 分支的 MoE 层都会发生。

因此，高并发时值得盯住的是**每层有多少不同 token 跨 PCIe、每个 CPU 专家聚到了多少 token、GPU 在合并前等了多久**。合批减少反复读取同一权重和提交小拷贝的成本，流式回传把部分传输藏到后续 CPU 计算里。对低显存部署，GPU 常驻专家省出的空间可以留给 KV，但只要 CPU 分支更晚完成，下一层仍会被它拖住。
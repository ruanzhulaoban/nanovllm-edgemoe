# Instella 输入 batch 变化：90 点准备与单点验证

状态：**准备完成，单点验证通过**。已生成 10 个输入 batch，冻结 90 点计划；`short_seed2_cap8` 已完成，随后剩余 89 点已按[两台服务器执行记录](2026-10-22_instella_input_variation_two_server_run.md)启动。

## 固定设计

沿用 [3090 实验 A](2026-10-14_instella_experiment_a_3090_results.md) 的输入构造和运行配置，分别生成 5 个新的 batch，每批 48 个请求，每个请求固定输出 256 tokens。采样种子预先指定为 2–6，运行 seed 固定为 0，不根据长度均值或性能挑选输入。

| 输入组 | 原 tokenizer 长度窗口 | seeds 2–6 的实际平均 prompt tokens |
|---|---|---|
| long（约 12k） | 8192–16384 | 12202.354、11709.396、12105.542、12162.125、11642.771 |
| short（约 4k） | 2048–6144 | 4090.917、4404.208、3745.313、4010.708、4185.813 |

12k / 4k 是原实验的长度组名称，并非将每条输入截成固定长度。每个 batch 内无重复；跨 batch 保留随机抽样自然产生的重合，明细见输入 manifest。

| cap | 2 | 4 | 8 | 12 | 16 | 20 | 24 | 28 | 32 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| KV blocks | 326 | 307 | 274 | 241 | 208 | 175 | 142 | 109 | 76 |

共 2 × 5 × 9 = **90 点，每点只运行一次**。同一 batch 在所有 cap 下复用完全相同的请求和顺序。FP8 权重、BF16 计算、串行 miss、无预取，沿用应用内 NVTX/CUDA event/CPU 计时；不录制 CUDA trace。

## 输入来源与验证

从全部 4750 条 LongBench 记录按文件名和行号排序，再用 `random.Random(seed).shuffle`，分别选长度窗口内前 48 条。使用原 Qwen tokenizer 编码 `context + '\n\n' + input`，随后 token ID `% 128896`，保持原实验的数据构造方式。

- LongBench 固定版本：`zai-org/LongBench@5e628be450b7e67fb7ae6e201bd6d8f7056f7672`；压缩包 SHA256 `cb45b11a4133c6bc1d6a44b0f8e701335ff1e543195db1103472e575857f7f64`。
- Qwen tokenizer 固定版本：`Qwen/Qwen3-30B-A3B@ad44e777bcd18fa416d9da3bd8f70d33ebb85d39`；SHA256 `aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4`。
- 全部原始 JSONL 文件哈希与历史 seed1 manifest 一致。用新生成器重建 seed1，长短两组的全部 prompt token 数组均与历史归档逐项相同。
- [10 个输入池及采样明细](artifacts/2026-10-22_instella_input_variation/pools/pool_manifest.json)，[重建验证](artifacts/2026-10-22_instella_input_variation/pool_generation_verification.json)。

## 当前服务器与持久化

2026-10-22 检查：RTX 3090 24 GiB，UUID `GPU-eb3dd5dd-9ef9-feb5-448b-faee03315104`，driver 550.54.15，初始 GPU 空闲。本轮仅验证环境，不与上一台 3090 作性能比较。

`/cephfs/dongjiangbin` 为 Ceph 持久化挂载，用户目录属 UID/GID 1005，检查时剩余约 226 GiB。新任务全部放在 `/cephfs/dongjiangbin/instella-input-variation`。模型及已迁移环境复用 `/cephfs/dongjiangbin/instella-exp-a`；使用 venv 的绝对 Python 路径，不调用带旧 shebang 的入口脚本。Python/Torch/FlashAttention 导入与真实 CUDA tensor 运算通过。

历史迁移 receipt 记录 22177 个普通文件和 4 个符号链接，rsync 校验无差异。本次不修改历史原始结果，不使用 `/localssd`。

## 多服务器执行原则

所有 worker 使用同一份冻结 plan、输入和源码；以零起始 shard index 分配互不重叠的点。每台卡串行执行其分片。已有输出拒绝覆盖，失败立即停止且保留日志，不自动重试。GPU UUID、模型配置、输入和源码哈希、计时、miss 计数及遥测随每点保存。

不同 GPU 的速度差异可能与输入效应混杂，后续分析须按 GPU/软件环境分组。随机分片不能消除机器差异；n=1 也不能把运行噪声与输入效应完全分离。此设计测量的是原长度窗口内整批输入变化（包括实际长度、请求顺序、路由和调度）的共同影响。

## 脚本与执行命令

源码修改只在独立 profile worktree；本目录保存冻结副本，可直接部署：

- [生成输入](artifacts/2026-10-22_instella_input_variation/code/build_input_variation_pools.py)
- [执行与分片](artifacts/2026-10-22_instella_input_variation/code/run_input_variation.py)
- [跨服务器汇总](artifacts/2026-10-22_instella_input_variation/code/summarize_input_variation.py)
- [冻结的 90 点计划](artifacts/2026-10-22_instella_input_variation/plan.json)
- [完整运行源码与测试快照](artifacts/2026-10-22_instella_input_variation/runtime_source.tar.gz)
- [worker 启动脚本](artifacts/2026-10-22_instella_input_variation/launch_worker.sh)

源码快照逐文件符合 plan 中全部 63 个 Python 文件的 SHA256；源树摘要 `cc495dd10dc3d34dca28c35c8c63babecfb4b4558282d243d33835074b1920c0`。各服务器不要重新生成 plan 或修改已冻结运行源码。

### 新服务器准备

确认该服务器实际分配的 CephFS 目录，设置 `TASK_ROOT`，使用 rsync 复制 `plan.json`、`launch_worker.sh`、`inputs/pools/` 和完整 `repo/`；也可将快照解压到 `repo/`。原始数据压缩包、tokenizer 和采样 provenance 可一起备份，但执行只需要已冻结 pools。

准备同一固定版本模型 `amd/Instella-MoE-16B-A3B-DPO@851def9943d321fcf659bbc737d5caca6110e94b`，按旧实验 [权重哈希清单](artifacts/2026-10-14_instella_experiment_a_3090/model_setup/weights_manifest.json) 校验。保留 `.expert_layer_blocks_fp8.pt` 可避免重新生成缓存。使用兼容的软件栈，见本次 [environment.json](artifacts/2026-10-22_instella_input_variation/setup/environment.json)。迁移 venv 后用其绝对 Python 路径验证 Torch、FlashAttention 和 CUDA 运算；不要假设旧 pip/激活脚本里的绝对路径仍有效。

当前 worker 默认路径已配好：

```bash
TASK_ROOT=/cephfs/dongjiangbin/instella-input-variation
bash "$TASK_ROOT/launch_worker.sh" --point-id short_seed2_cap8
```

上面的单点已经用于本次验证，完成后不可再次执行到同一输出目录。

### 正式多服务器运行

例如 3 台服务器分别使用 `WORKER_INDEX=0/1/2`。每台执行前设置自身路径；所有服务器使用相同 `--num-shards 3`。以下命令排除本次已测单点，剩余共 89 点，没有自动补跑失败点。

```bash
export TASK_ROOT=/cephfs/dongjiangbin/instella-input-variation
export MODEL_DIR=/cephfs/dongjiangbin/instella-exp-a/models/Instella-MoE-16B-A3B-DPO
export RUNTIME_PYTHON=/cephfs/dongjiangbin/instella-exp-a/venv/bin/python
WORKER_INDEX=0
# 先查看当前分片，不占用 GPU。
bash "$TASK_ROOT/launch_worker.sh" --num-shards 3 --shard-index "$WORKER_INDEX" \
  --exclude-point short_seed2_cap8 --list
# 每台只启动一次；--gpu 可用本机物理 GPU index 或 UUID。
nohup bash "$TASK_ROOT/launch_worker.sh" --num-shards 3 --shard-index "$WORKER_INDEX" \
  --exclude-point short_seed2_cap8 --gpu 0 \
  > "$TASK_ROOT/setup/worker_${WORKER_INDEX}.log" 2>&1 < /dev/null &
```

同一个 plan 的随机排列按索引取模分片，测试覆盖多种 worker 数，保证各片互斥且覆盖全部点；排除单点后覆盖剩余 89 点。共享结果目录时每点原子创建目录，避免重复占领。独立机器的独立目录没有跨网络全局锁，必须分配不同 shard index；汇总器会检测重复 ID 并将其排除，而不是重复计数。

### 回传与汇总

使用 rsync 将每台机器的 `results/` 分别放到本地 `worker0/`、`worker1/` 等目录，保留原文件和 SHA receipt。汇总时可指定任意多个目录：

```bash
python code/summarize_input_variation.py --plan plan.json \
  --results results --results worker0 --results worker1 --results worker2 --out summary
```

得到 `summary/report.md` 与 `summary/points.csv`。完整性、输入、源码或配置校验失败的点，以及重复点，不进入统计。未完成点保留空值。每点目录包括 `status.json`、`telemetry.csv`、`run.log`、`sha256_manifest.json`，以及 `profile/` 中原始输出、模块计时、逐 decode step 和分析文件。

## 已完成测试

- 输入生成器 4 项测试；额外重建历史 seed1 两组 token 数组完全一致。
- 执行器 5 项测试：分片完整覆盖、排除已测点、错误计划拒绝、失败保留与拒绝覆盖、配置和结果验收。
- 汇总器 6 项测试：pending、有效结果、缺失/失败、重复点、篡改和源码不匹配。
- 现有 profiler/reporting 14 项本地测试通过。
- 远端 profiler 17 项测试通过，包含真实 CUDA event；见 [测试日志](artifacts/2026-10-22_instella_input_variation/setup/profiler_tests.log)。

## 单点执行记录

北京时间 2026-10-22 15:58:46 启动 `short_seed2_cap8`，48 请求 × 256 输出；新 GPU UUID 如上，模型进程 880。启动时源码和输入哈希检查通过，只有该点被选中。最终验收以结果完整、12288 个输出 token、D=H+M、miss=swap-in、profile quality 和回传哈希检查为准。

### 本地盘运行缓存（用户追加授权）

16:05 检查初始进程：先前 Transformers 导入多次等待 CephFS 元数据，随后停在读取 `.expert_layer_blocks_fp8.pt`，GPU 尚未进入正式推理。用户允许将权重复制到 `/root` 本地盘；检查 `/root` 剩余约 442 GiB。

显式终止初始 driver，确认其子进程退出后，将未完成产物保留在远端 `attempts/initial_ceph/short_seed2_cap8`，失败状态记录 SIGTERM。该次没有完成测量，不计入 n=1。随后用 rsync 将环境、模型和冻结代码复制到 `/root/instella-input-variation-cache`；CephFS 原件保留。仅切换运行路径，不修改冻结 Python 代码或输入。复制/校验脚本和日志保存在 `setup/`。

启用本地运行缓存时，启动前额外设置：

```bash
export MODEL_DIR=/root/instella-input-variation-cache/models/Instella-MoE-16B-A3B-DPO
export RUNTIME_PYTHON=/root/instella-input-variation-cache/venv/bin/python
export RUNTIME_REPO=/root/instella-input-variation-cache/repo
export RUNTIME_CACHE_ROOT=/root/instella-input-variation-cache/cache
```

输入、plan、日志、输出和验证记录仍在 `TASK_ROOT` 的 CephFS 目录。`/root` 副本是可重建运行缓存，不是持久化备份。正式多机部署同样可以采用这一方式。

### 重新生成输入（仅用于校验，勿覆盖已冻结 pools）

在本轮 artifact 根目录下，使用已安装 `tokenizers` 的 Python：

```bash
python code/build_input_variation_pools.py \
  --data-dir source/data --tokenizer source/tokenizer.json --archive source/data.zip \
  --reference-manifest source/reference_seed1/pool_manifest.json \
  --reference-pool source/reference_seed1/long_pool_seed1.json \
  --reference-pool source/reference_seed1/short_pool_seed1.json \
  --out-dir pools_regenerated
```

生成器遇到已存在输出目录会拒绝覆盖。正式执行只消费冻结 pools，不在各 worker 临时重采样。

若未来主要比较固定 cap 下 5 个输入的差异，推荐将同一 `(workload, cap)` 的 5 个 seed 分配给同一 GPU。执行器允许重复传入 `--point-id` 来指定这样的完整组；默认随机分片提供互斥任务分配，但不保证组内同卡。跨卡的现有单点也应单独标记，不能把机器差异全部归因于输入。

16:18：本地缓存复制及校验完成。6 个原模型分片 SHA256 全部匹配固定版本；缓存源码匹配冻结 plan；venv 符号链接一致；FP8 缓存记录独立 SHA。证据见 [本地缓存 receipt](artifacts/2026-10-22_instella_input_variation/setup/local_cache_receipt.json)。原 venv 的内容同步复核为 0 literal bytes，源文件仍保留在 CephFS。

16:18:20：从 `/root` 缓存重新启动同一个点，约 42 秒时已完成模型加载并使用 GPU（显存约 22 GiB）；日志确认 FP8 layer-block cache 从本地读取。此变化仅说明本次路径可正常运行，不作为严格的存储性能对照实验。

遥测里的宿主 PID 与容器 PID 可能不同。本轮沿用“启动前 GPU 空闲、启动后唯一新增 GPU PID”的对应关系推定，并记录映射方法及额外 PID；这不是严格的跨 namespace 身份验证。没有额外 PID 也不能排除所有系统干扰。

[batch_statistics.csv](artifacts/2026-10-22_instella_input_variation/batch_statistics.csv) 提供每批实际长度、总 prompt tokens、KV 需求与 pool 哈希，可按 workload/seed 与逐点性能表联结。


## 单点最终结果

北京时间 **16:27:04** 完成。模型、环境和代码从 `/root` 缓存读取，输入及所有结果保存在 CephFS。GPU 进程已退出，没有自动开始其他点。

| 指标 | 实测值 |
|---|---:|
| 输入 / cap / KV | short_seed2 / 8 / 274 |
| 请求数 × 每请求输出 | 48 × 256 |
| 总输出 tokens | 12288 |
| 整个点的进程耗时（含初始化及报告） | 524.186 s |
| serving makespan | 494.391 s |
| prefill 累计时间 | 40.037 s |
| decode 累计时间 | 448.177 s |
| decode steps | 1009 |
| decode batch 平均 / 最大 | 12.128 / 17 |
| D / H / M | 775527 / 142012 / 633515 |
| runtime disk misses | 0 |

48 条请求均完成；D=H+M、decode miss=swap-in、profiler quality 与配置/源码/输入校验通过。总输出中 12237 tokens 由 decode 产生，51 tokens 由 prefill 产生，其中包括 3 个 re-prefill token，不将它们误算为 decode。遥测没有采集错误或额外 GPU PID。

- [原始 results.json](artifacts/2026-10-22_instella_input_variation/results/short_seed2_cap8/profile/results.json)
- [运行状态与配置](artifacts/2026-10-22_instella_input_variation/results/short_seed2_cap8/status.json)
- [逐点汇总报告](artifacts/2026-10-22_instella_input_variation/summary/report.md)
- [90 点状态和模块数据 CSV](artifacts/2026-10-22_instella_input_variation/summary/points.csv)

本次证明的是所选完整点可以运行并通过验收；没有声称其他 cap 已通过实机测试。正式分片命令默认排除此点，剩余 89 点待运行。

回传已完成：本地 12 个结果文件逐一匹配远端 SHA256 receipt；汇总器独立复核后为 1 complete / 89 pending，audit warnings 为空。见 [交付校验](artifacts/2026-10-22_instella_input_variation/delivery_status.json)。

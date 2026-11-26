# Instella 输入变化：两台 3090 后台执行记录

状态：**两台后台 worker 均已启动**。沿用 [准备与单点验证](2026-10-22_instella_input_variation_setup.md) 中已冻结的源码、输入和 90 点计划；本次执行剩余 89 点，每点一次。

## 分配

| Worker | 服务器 | long caps | short caps | 新执行点数 |
|---|---|---|---|---:|
| 1 | 10.210.22.208:31533 | 2,8,16,24,32 | 4,8,20,28 | 44 |
| 2 | 10.210.22.210:32161 | 4,12,20,28 | 2,12,16,24,32 | 45 |

每个 workload/cap 的 seeds 2–6 全部分配到同一台 GPU。已有 `short_seed2_cap8` 在 worker1 的同一 GPU 上完成，因此 worker1 不再重复此点。两组互斥，合并已有单点正好覆盖 90 点；各组执行顺序保留冻结 plan 的相对顺序。

[明确分配清单](artifacts/2026-10-22_instella_input_variation/two_server_assignment.json)；[后台启动入口](artifacts/2026-10-22_instella_input_variation/launch_assigned_worker.py)。没有修改被冻结的运行 Python 源码或重新采样输入。

此分配便于固定 cap 下的输入比较，但不同 cap 可能在不同 GPU 上运行；跨 cap 曲线仍需考虑机器差异。每点 n=1，不能独立估计重复运行噪声。

## 路径与持久化

两台共享 CephFS `/cephfs/dongjiangbin/instella-input-variation`：

- `results/<point_id>/`：原始结果、状态、日志、遥测、SHA receipt。
- `setup/server1/worker.log`、`setup/server2/worker.log`：各 worker 后台日志。
- `setup/server2/`：第二台准备、环境和校验记录。
- `/root/instella-input-variation-cache`：每台各自的本地模型、环境和源码运行缓存；CephFS 保留持久化原件。

后台使用 nohup + setsid，与 SSH 会话分离。每点有 7200 秒超时；失败保留产物并停止该 worker，不自动重试。原子创建点目录防止共享文件系统上重复执行已有点。未选中的其他 worker 点不会被执行。

## 启动记录

Worker1：2026-10-22 16:57:06（北京时间）启动，driver PID3039，首点 `short_seed4_cap4`。GPU UUID `GPU-eb3dd5dd-9ef9-feb5-448b-faee03315104`，RTX3090 24GiB。启动前 GPU 空闲。

Worker2：RTX3090 24GiB，driver550.54.15，启动前空闲；CephFS 用户目录 UID/GID1005，约225GiB可用，`/root` 约750GiB可用。正在准备与第一台相同的本地运行缓存，完成校验后再启动。

17:00:58 检查：worker1 已完成256个调度 step，当前decode batch18，GPU利用率约73%、显存约22GiB；driver的PPID=1、SID=3039、无TTY，确认脱离SSH会话。worker2 GPU UUID为 `GPU-6b4795e1-cea6-1ecc-758c-64acf29d958c`，正在完成缓存与环境校验。


## 第二台配置验收与启动

第二台六个权重分片、FP8缓存、63个源码文件及10个输入池哈希全部通过；FP8缓存哈希与第一台相同。17项profiler测试全部通过，真实FP8→BF16 Triton运算与Torch逐项相同。Python3.10.12、Torch2.6.0+cu124、FlashAttention2.7.4.post1；CPU配额32核、内存200GiB、GPU功耗上限350W，与第一台一致。

记录：[server2环境](artifacts/2026-10-22_instella_input_variation/setup/server2/environment.json)、[缓存校验](artifacts/2026-10-22_instella_input_variation/setup/server2/local_cache_receipt.json)、[profiler测试](artifacts/2026-10-22_instella_input_variation/setup/server2/profiler_tests.log)。

Worker2于 **2026-10-22 17:06:00（北京时间）** 启动，driver PID1346，PPID=1、SID=1346、无TTY。首点 `short_seed4_cap32`，共45点。

Worker1于17:05:46完成 `short_seed4_cap4` 并通过完整验收（serving494.295s、decode454.280s），随即自动开始 `short_seed3_cap28`。此前已有验证点 `short_seed2_cap8` 没有重跑。

## 结束交互监看时的状态

17:07:23 核验：两个后台worker均正常运行，各自当前点都已完成256个调度step并进入decode。worker1运行 `short_seed3_cap28`，worker2运行 `short_seed4_cap32`；遥测错误和额外GPU PID均为空。两台都从本地盘加载权重，显存约22GiB。

全矩阵目前已完成2点（含此前验证点），2点运行中，其余86点待执行。此次结束的是交互监看，**远端实验继续后台运行**。没有等待全部实验结束，也没有为失败点设置自动重试。

[后台启动状态快照](artifacts/2026-10-22_instella_input_variation/two_server_launch_status.json)。后续以共享CephFS的各点 `status.json` 和两份 `worker.log` 为实时状态；本地回传报告是本次检查时的快照，不是持续自动更新。

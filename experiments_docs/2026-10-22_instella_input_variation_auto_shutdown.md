# Instella 输入变化实验：完成后自动释放服务器

## 启动记录

- 启动时间：2026-10-22 23:48:32，Asia/Shanghai。
- 本地后台进程 PID：`20940`，独立 session，无控制终端。
- 每轮检查两台服务器，然后等待 600 秒；分别完成、分别释放。
- 首轮：worker 1 完成 33/45、运行中 1、待运行 11；worker 2 完成 36/45、运行中 1、待运行 8。worker 1 包含启动前完成的 smoke 点。
- 两台全部释放后，监看进程自动退出。本地机器需保持运行，并能访问服务器及控制面板。

## 文件与操作

目录：`experiments_docs/artifacts/2026-10-22_instella_input_variation/auto_shutdown/`

- `watch.py`：监看脚本，默认只检查；后台启动时显式使用 `--execute`。
- `watch.log`：每轮进度、错误类型及释放记录。
- `state.json`：最新进度和释放状态；`watch.pid`：启动 PID。
- `test_watch.py`：6 项保护逻辑单测已通过；真实服务器只读检查及后台首轮检查均成功。
- 停止自动关机监看：`kill -TERM 20940`。该 PID 为本地监看进程，不是远端实验进程。

## 完成与释放条件

核对固定 plan、assignment 哈希；服务器 1 检查其 44 个分配点及原 smoke 点，服务器 2 检查其 45 个分配点。只有所有状态 complete 后才验证结果文件 SHA256、输入池与源码哈希、cap/KV 配置、48 个 completion 和 12288 个输出 token、profile 完整性及 miss 计数一致性。最后确认 GPU 无计算进程、实验驱动已退出。

持久结果目录为 `/cephfs/dongjiangbin/instella-input-variation`。监看脚本校验该目录中的结果，不依赖 `/root` 缓存保存结果；不额外保存实例镜像。

释放前再次核对实例 id、entity_id、创建时间、地址、端口、租户及 GPU 数量，避免误操作重建后的同名实例：

| worker | id | entity_id | SSH |
| --- | --- | --- | --- |
| 1 | dongjiangbin1-0 | dongjiangbin1-0-1792654648 | root@10.210.22.208:31533 |
| 2 | dongjiangbin2-0 | dongjiangbin2-0-1792659060 | root@10.210.22.210:32161 |

调用普通平台 `DELETE /api/vm`，每次仅提交一个目标 id，`backup_zero=false`（与这两个实例的 UI 默认值一致）。这会释放实例，丢弃本地 `/root`，共享 CephFS 保留。提交前记录状态；若响应不明确，不自动重复提交删除，只继续观察平台状态。

认证从 `scripts/token.txt` 内部读取，不输出 token 明文，每次请求重新读取；启动时有效期约剩余 40 小时。测试失败、认证/网络错误或身份核验失败时不释放对应实例，记录错误类型；不设置到时强制关闭。

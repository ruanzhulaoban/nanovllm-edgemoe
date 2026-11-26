# Instella 固定版本下载与完整性校验（2026-09-15）

## 结果

远端模型 `/root/models/Instella-MoE-16B-A3B-DPO` 已于 **2026-09-15 13:16:04 +08:00** 完整就绪。六个权重文件共 31,726,245,216 字节（29.547 GiB），全部经过整文件 SHA256 校验。父任务随后启动 GPU 复现实验；本文只记录下载与完整性检查，不代表实验数值已复现。

- 仓库：`amd/Instella-MoE-16B-A3B-DPO`。
- 固定 Hugging Face revision：`851def9943d321fcf659bbc737d5caca6110e94b`。
- 权重下载源：ModelScope 同名仓库的文件 API，`Revision=master`。下载前已对照固定 HF revision 确认六文件大小与 SHA 相同，下载后再次按固定 manifest 全文件校验；因此最终权重内容由固定 SHA 约束。
- 13 个配置、tokenizer、模型 Python 文件、LICENSE 与 README 文件直接来自 HF 固定 revision。逐文件 SHA 见归档的 `metadata_manifest.json`。
- `AutoTokenizer.from_pretrained(..., local_files_only=True, trust_remote_code=False)` 成功；类为 `PreTrainedTokenizerFast`，词表大小 128000。

## 权重 SHA256

| 文件 | 字节 | SHA256 |
|---|---:|---|
| `model-00000-of-00006.safetensors` | 5,366,715,936 | `9a3ef9dca3d1ff7c9cbe7400c2245094ba7c38a6b4c2223fc6531aa8db74889a` |
| `model-00001-of-00006.safetensors` | 5,363,581,584 | `ed2b2108c117d8817acb7fddc63158d20988a57099475da52304b41c1b14deb1` |
| `model-00002-of-00006.safetensors` | 5,363,582,160 | `825d83a871214b678851e99d6d5f720ea5e84bef524159409c770d5f8da5a24c` |
| `model-00003-of-00006.safetensors` | 5,363,582,168 | `51e0c5dae8f50d37f33f951607b6b86be0cac91c388ae042530eae85ce60a04d` |
| `model-00004-of-00006.safetensors` | 5,363,171,496 | `a60489655692a3bfc230af884dadee3839a264b7df7221019c9fb8a6b9e85de7` |
| `model-00005-of-00006.safetensors` | 4,905,611,872 | `bb9ce67697cdd3d4ba1375ed763c15ca2819d17ba5a1929726e37d40a745216c` |

## 空间布局与恢复机制

开始时系统盘可用 30,181,289,984 字节，数据盘可用 5,981,028,352 字节。分片 `model-00000-of-00006.safetensors` 实际放在 `/root/autodl-tmp/models/Instella-MoE-16B-A3B-DPO/`，主模型目录通过软链接访问；其余五片与小文件放在系统盘主模型目录。下载未删除、移动 DeepSeek 模型及其缓存，未修改依赖或运行 GPU。父任务设置的指向 `/dev/shm` 的 FP8 缓存软链接未被下载任务修改。

采用 32 MiB HTTP Range 分段，逐段检查 HTTP 206、完整 Content-Range 和实收字节数，直接 `pwrite` 到对应 `.partial` 稀疏文件。每个完成段 `fdatasync` 后原子更新 `ranges_state.json`；全文件 SHA 匹配后原子 rename 并设置 `verified=true`。最终状态为五片各 160 段、末片 147 段，共 947 段，全部六文件 `verified=true`。24 到 48 并发切换保留已完成段和已验证分片，只重新请求被终止时尚未完成的段。

## 网络诊断与并发比较

| 阶段 | 时间（+08:00） | 日志末次累计吞吐 | 自动重试事件 | HTTP 429 |
|---|---|---:|---:|---:|
| 24 并发 | 12:45:36–12:53:36 | 16.02 MiB/s | 0 | 0 |
| 48 并发续传 | 12:53:45–13:16:04 | 16.87 MiB/s | 70 | 0 |

48 并发稳定吞吐与 24 并发接近，仅约 5% 增加，同时出现超时、连接关闭和不完整响应重试；最高失败日志编号为 attempt=3，随后均成功恢复。该非受控分阶段比较不足以证明平台限速，但未发现明确的 HTTP 429 限流信号，也未支持翻倍并发能翻倍加速。后续同类下载优先考虑 24 并发以减少重试。

权重经 ModelScope 直连下载，不经过 VPN；固定 HF 小文件经远端本机 Clash 代理成功获取，未观察到 VPN 不通。未将代理订阅、登录口令或其他秘密写入报告或归档。

## 归档

本地（相对仓库根目录）：`experiments_docs/artifacts/2026-09-15_instella_seed0_repro/model_setup/`，由 rsync 从远端归档：

- `download_instella_ranges.py`
- `download_24workers.log` 与 `download.log`
- `weights_manifest.json` 与 `metadata_manifest.json`
- `ranges_state.json`

远端原始记录目录：`/root/data/exp/2026-09-15_instella_repro_setup/`。

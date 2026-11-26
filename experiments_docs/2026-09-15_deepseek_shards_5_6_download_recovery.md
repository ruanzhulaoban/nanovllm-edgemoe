# 2026-09-15：DeepSeek 第 5、6 权重分片断点补齐

## 结果

远端 `/root/autodl-tmp/models/deepseek-moe-16b-base` 的第 5、6 分片已补齐，完整 SHA256 与此前固定 Hugging Face revision `521d2bc4fb69a3f3ae565310fcc3b65f97af2580` 的 manifest 一致。校验成功后才从 `.incomplete` 原子重命名为最终文件。

| 分片 | 最终字节数 | SHA256 |
|---|---:|---|
| `model-00005-of-00007.safetensors` | 4997128672 | `d7da53a8b5f088c14ca9765f3ce92da06392281c5f4cc75b1a76f403af6950f2` |
| `model-00006-of-00007.safetensors` | 4997398984 | `89dc70cfd1fb49d07e0914d62693cb66875b9526103b72f37b122f4931bb1722` |

## 下载方式与校验

- 保留 Hugging Face 已下载前缀：第 5 分片 `2684354560` 字节，第 6 分片 `2956984320` 字节。
- 仅下载剩余 `4353188776` 字节；按 32 MiB 分段，共 130 段、12 并发。
- 使用国内直连公开 ModelScope URL：`https://modelscope.cn/api/v1/models/deepseek-ai/deepseek-moe-16b-base/repo?Revision=master&FilePath=<filename>`。
- 事前 ModelScope `Sha256` / `Size` 已与 Hugging Face manifest 一致；本次又对拼接后完整文件核验 SHA256，因此可确认最终字节与固定 Hugging Face 版本一致。
- 每段校验 HTTP 206、精确 `Content-Range`（起止位置和总文件大小）、段文件长度。
- 每个请求连接超时 20 秒、总超时 180 秒；低于 10 KiB/s 持续 30 秒则中止重试，最多 8 次。此次所有 130 段均第一次成功。
- 分段临时文件存放系统盘 `/root/data/download_chunks`，未额外占用模型所在 50 GiB 数据盘；两文件校验成功后全部段文件已删除。

## 时间与恢复入口

- 开始：2026-09-15 11:57:05（UTC+8）。
- 所有段下载完成：12:03:58，共 6 分 53 秒；平均剩余内容下载速度约 10.05 MiB/s。
- 第 5 分片校验完成：12:04:07。
- 第 6 分片校验完成：12:04:15。总耗时 7 分 10 秒。

远端文件：

- 恢复脚本：`/root/data/exp/resume_modelscope_shards.py`
- 日志：`/root/data/exp/resume_modelscope_shards.log`
- 恢复状态：`/root/data/exp/resume_modelscope_shards_state.json`
- Hugging Face manifest：`/root/data/exp/deepseek_weights_manifest.json`
- ModelScope manifest：`/root/data/exp/modelscope_files.json`

脚本支持复用已完成段文件，并在重启时根据保存的原前缀位置续拼；对已经存在的最终文件会先核验完整 SHA256，再跳过。操作范围仅为第 5、第 6 分片。

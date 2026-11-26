# 远端 RTX 4090 小模型实验环境配置与验证

## Material Passport

- 模式：run / 环境复现验收
- 状态：**完成。两组完整实验通过验收，按要求停止。**
- 日期：2026-09-15（Asia/Shanghai）
- 目标：配置远端环境，跑通 `docs/small_model_sweeps.md` 的一至两个配置点后停止。
- 代码版本：`26f2cfdce9761ee57acade0ec8c2745ed9df5a03`
- 输入：仓库实验代码、公开模型及数据；原始实验池未包含在仓库。
- 证据范围：环境可执行性；不以重建池结果声称逐数值复刻原表。

## 验收结果

**远端环境可正常执行本次 DeepSeek-MoE-16B + LongBench FP8 cap×KV 实验。** 两个配置各48条请求均完成，脚本退出码0，结果检查通过。执行时间：2026-09-15 **12:04:54–12:10:10**，共5分16秒，包含首次FP8缓存构建、模型加载、warm-up及两个计时点；下表 makespan 仅为请求负载计时。

| 指标 | cap=8 本次 | cap=8 原文 | cap=16 本次 | cap=16 原文 |
|---|---:|---:|---:|---:|
| KV 池（块） | 263 | 264 | 195 | 198 |
| makespan（秒） | 119.03 | 109 | 89.62 | 92 |
| prefill 总耗时（秒） | 42.48 | 31 | 28.47 | 29 |
| decode 吞吐（tok/s） | 23.03 | 23 | 28.84 | 28 |
| decode 步数 | 400 | 400 | 413 | 412 |
| prefill 波数 | 18 | 18 | 25 | 20 |
| decode 最大并发 | 18 | 18 | 14 | 14 |
| decode 平均并发 | 4.408 | 4（四舍五入） | 4.269 | 4（四舍五入） |
| 专家命中率 | 0.2129 | 0.21 | 0.4188 | 0.40 |
| disk_misses | 0 | 未列 | 0 | 未列 |

- 输出 JSON 含且仅含两条有效 records，无 OOM/SKIP。两个点的 `e2e_tp × makespan` 均为1763，等于前48条输出总数1811扣除48个prefill首token。
- cap 从8增至16时，KV池263→195，专家命中率0.213→0.419，decode吞吐23.03→28.84；预算耦合与专家offload路径均实际运行。
- cap8 的 makespan 较原文约高9.2%，主要差异表现在记录的prefill耗时；未作重复测量或进一步归因。cap16 makespan 较原文约低2.6%。因此结论是**环境验收通过**，不是逐数字复刻原表。
- 按用户要求，两个点成功后停止，没有扩展全量sweep、BF16或Instella运行。12:11检查：GPU利用率0%，显存仅1MiB，无实验进程残留。

### 直接重跑

登录该远端后执行：

```bash
bash /root/run_small_model_validation.sh
```

该脚本会重跑两个点并覆盖同名结果文件；本次结果已另存于本地以下证据目录。需要保留未来多次结果时，请先修改脚本的 `out_dir`。

### 证据文件

- [原始结果 JSON](artifacts/2026-09-15_small_model_validation/ds_longbench48_fp8_cap8_16.json)
- [完整运行和验收日志](artifacts/2026-09-15_small_model_validation/validation_driver.log)
- [启动脚本](artifacts/2026-09-15_small_model_validation/run_small_model_validation.sh)
- [环境清单](artifacts/2026-09-15_small_model_validation/environment.json) / [完整 pip freeze](artifacts/2026-09-15_small_model_validation/environment.freeze.txt)
- [七分片完整哈希验收](artifacts/2026-09-15_small_model_validation/deepseek_weights_verified.json)
- 远端结果目录：`/root/data/exp/2026-09-15_small_model_validation/`。
- FP8缓存已持久化：`/root/models/deepseek-moe-16b-base/.expert_layer_blocks_fp8.pt`（约13.9GiB）；后续加载可复用。数据盘最终余量5.6GiB，系统盘余量29GiB。

## 机器与目录

- 远端：`connect.nmb1.seetacloud.com:15893`，登录信息见 `scripts/sshlogin.txt`。
- GPU：RTX 4090 24GB，驱动 595.71.05，CUDA toolkit 12.8。
- 系统 Python：3.12；预装 torch 2.8.0+cu128 / triton 3.4.0。
- 容器内存限制：120 GiB；系统盘 30 GiB，数据盘 50 GiB。
- 代码同步至 `/root/nano-vllm`（rsync，排除 Git 和凭证文件）。
- 独立环境：`/root/nvmm-env`，复用预装 torch。
- 网络初查：Hugging Face/GitHub 直连失败，hf-mirror.com/PyPI 可达。
- 已验证：DeepSeek-MoE-16B + LongBench，48 请求，FP8，cap=8、16，KV auto。

## 已知复现边界

- DS 需显式 `--num-layers 28`；默认48会错配专家预算。
- 文档未保存 config/gpu-mem-util 等完整命令，本次明确记录选择。
- 原始池缺失；按仓库 `scripts/build_pools.py` 重建 LongBench，再按 DS 词表取模。
- 当前代码默认 batch_miss 优化已开启，可能与文档前部计时版本不同。

## 环境配置进展

已完成 editable 安装及 `pip check`（No broken requirements found），`OffloadEngine` 导入成功。

| 组件 | 版本 |
|---|---|
| Python | 3.12.3（预装 Miniconda） |
| PyTorch | 2.8.0+cu128（复用预装） |
| Triton | 3.4.0 |
| FlashAttention | 2.8.3 |
| Transformers | 4.56.2 |
| tokenizers | 0.22.2 |
| huggingface-hub | 0.36.2 |
| safetensors | 0.8.0 |
| xxhash | 4.0.1 |
| setuptools / packaging | 80.9.0 / 25.0 |

安装中遇到的环境问题：预装 setuptools 69.5.1 不支持 pyproject 的 SPDX license 字符串；更新 setuptools 后又提示 packaging 23.2 缺少 licenses 模块，补齐 packaging 25.0 后安装成功。未修改项目代码解决此问题。

### FlashAttention GPU 检查

使用[官方 2.8.3 wheel](https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3/flash_attn-2.8.3+cu12torch2.8cxx11abiTRUE-cp312-cp312-linux_x86_64.whl)，匹配 Python3.12 / torch2.8 / CUDA12 / CXX11ABI=True。

- wheel SHA256：`f25da18657a87fc83dc1bfb8b7751b82246e9db355510226b674fd437c34b5fb`。
- varlen prefill fp16/bf16 最大绝对误差：0.000736 / 0.006988。
- paged KV decode fp16/bf16 最大绝对误差：0.000196 / 0.001651。
- 对照 float32 SDPA，shape 和有限值检查全部通过。
- 远端检查脚本及 JSON：`/root/wheels/verify_flash_attn.py`、`/root/wheels/verify_flash_attn.json`。

### 网络处理

按本地 `~/clash/clash` 复制配置到远端 `/root/clash`，用 `clash -d /root/clash` 启动；HTTP 代理 `127.0.0.1:7890`，控制端口 `127.0.0.1:9090`，均仅监听回环。使用方式参考 [Clash 镜像官方说明](https://hub.docker.com/r/dreamacro/clash)。节点凭证未写入仓库或结果文档。

- 代理访问 GitHub/HF 均 HTTP200；FlashAttention 244MB 约41秒。
- 阿里云 PyPI 下载约0.6–0.8MB/s；镜像模型下载部分连接很慢，16MB探测出现持续停顿。
- HF resolver 响应显示请求额度仍有剩余，未见 HTTP429 或 Retry-After，不能据此断言平台固定限速；已排除“VPN不可用”。
- 官方 HF 经代理整文件流式探测约4.23MiB/s，切换模型下载到该通路，支持断点续传。

补充平台核查：[AutoDL 官方网络说明](https://www.autodl.com/docs/network/)表示同地区实例共享3–10Gbps带宽，没有实例独享带宽承诺；[软件源说明](https://www.autodl.com/docs/source/)提示阿里云源高峰期可能限速。容器 eth0 报告的10Gbps是虚拟链路速率，不能当作公网保证速度。当前未发现足以确认“本实例固定限速”的证据；共享拥塞/软件源限速是可能因素，代理不可用已通过实测排除。

进一步下载恢复：HF 的第5/6分片反复出现数分钟无写入，重连与更换到香港S02 IEPL节点后仍明显偏慢。核对 ModelScope API 的全部7个分片 SHA256/size 与上述 HF 固定版本逐项相同后，第5/6分片改从 ModelScope 国内源按 HTTP Range 并行补齐剩余字节；其他分片继续 HF。保留原partial前缀，只在完整文件SHA256通过后置为最终文件名。

### 数据与模型

- DeepSeek 模型固定 revision：`521d2bc4fb69a3f3ae565310fcc3b65f97af2580`，来源：[deepseek-ai/deepseek-moe-16b-base](https://huggingface.co/deepseek-ai/deepseek-moe-16b-base/tree/521d2bc4fb69a3f3ae565310fcc3b65f97af2580)。
- 权重目录：`/root/autodl-tmp/models/deepseek-moe-16b-base`；兼容符号链接 `/root/models/deepseek-moe-16b-base` 和 `/root/shared-nvme/models/deepseek-moe-16b-base`。
- FP8 首次加载会生成约14GiB CPU 专家缓存文件，和原始权重共用50GiB数据盘。
- LongBench 池构建完成，详情见 [数据准备说明](2026-09-15_longbench_deepseek_pool_preparation.md)。
- 验证脚本：远端 `/root/run_small_model_validation.sh`，限制 CPU 线程为8，30分钟硬超时（包含首次缓存构建）。本次正常完成，未触发超时。

## 配置命令备忘

以下命令对应本机预装 torch2.8+cu128 的镜像；不要在没有该预装栈的机器上直接复用 `--system-site-packages` 假设。

```bash
/root/miniconda3/bin/python -m venv --system-site-packages /root/nvmm-env
source /root/nvmm-env/bin/activate
pip install --no-cache-dir transformers==4.56.2 tokenizers==0.22.2 \
  huggingface-hub==0.36.2 safetensors==0.8.0 xxhash==4.0.1 \
  einops==0.8.2 ninja==1.13.2 setuptools==80.9.0 packaging==25.0
pip install --no-deps /root/wheels/flash_attn-2.8.3+cu12torch2.8cxx11abiTRUE-cp312-cp312-linux_x86_64.whl
cd /root/nano-vllm
pip install --no-deps --no-build-isolation -e .
pip check
```

模型下载命令（显式使用已启动的代理；实验运行本身不需要联网）：

```bash
HTTPS_PROXY=http://127.0.0.1:7890 HTTP_PROXY=http://127.0.0.1:7890 \
HF_HUB_DISABLE_XET=1 /root/nvmm-env/bin/python - <<'PYCODE'
from huggingface_hub import snapshot_download
snapshot_download(
    "deepseek-ai/deepseek-moe-16b-base",
    revision="521d2bc4fb69a3f3ae565310fcc3b65f97af2580",
    local_dir="/root/autodl-tmp/models/deepseek-moe-16b-base",
    allow_patterns=["*.json", "*.safetensors"],
    max_workers=7,
)
PYCODE
```

## 验证命令与判据

快捷命令：`bash /root/run_small_model_validation.sh`。

完整启动脚本保存在本地 [run_small_model_validation.sh](artifacts/2026-09-15_small_model_validation/run_small_model_validation.sh)，含环境激活、预检、超时与结果检查。核心实验命令：

```bash
source /root/nvmm-env/bin/activate
cd /root/nano-vllm
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
export PYTHONPATH=/root/nano-vllm
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python -u scripts/bench_serving.py \
  --model /root/models/deepseek-moe-16b-base --num-layers 28 \
  --caps 8 16 --kv auto --configs topk --nreq 48 --quant fp8 \
  --gpu-mem-util 0.90 --pool /root/data/longbench_pool_ds.json \
  --out /root/data/exp/2026-09-15_small_model_validation/ds_longbench48_fp8_cap8_16.json
```

- JSON 必须正好包含 cap8 / cap16 两条有效 records；退出码为0不足以单独证明成功（脚本可能跳过OOM配置）。
- makespan、prefill_s、decode_tp、dec_steps、waves 均为正，disk_misses=0。
- `e2e_tp × makespan` 应为1763：输入池前48条共1811输出token，每条首token由prefill产生，不计入此脚本 decode 吞吐。
- cap16 的 KV 块数应小于 cap8，证明 cap↔KV 自动预算路径已运行。
- 记录性能指标作环境验收证据；不以这两个点声称完成全部 sweep 或证明 U 形。

ModelScope恢复结果：130个32MiB左右分段均首次成功，下载从11:57:05至12:03:58约6分53秒，12:04:15两文件完整SHA256通过。约4.35GB剩余字节得以补齐，临时段已清理。

## 统计口径与使用备注

- 结果 JSON 的 `args.prompt=768` / `args.gen=112` 是未使用的CLI默认值；设置 `--pool` 后实际prompt和生成长度均来自数据池。
- `bench_common.py` 的 `dec_dB` 默认按48层归一化，DS为27个MoE层，因此本次未采用该列作比较。
- cap8日志中的 `⚠<prefill-floor` 是脚本通用streaming窗口提示，本次配置为topk；实际运行及JSON验收均成功。
- 实际pool预算仍受驱动/PyTorch分配状态影响，不能保证不同进程与不同软件栈的KV块数逐个一致。
- Clash仅用于资源下载，离线实验不依赖代理进程。若容器重启后需要继续联网下载，可执行 `nohup /root/clash/clash -d /root/clash > /root/clash/runtime.log 2>&1 &`，再显式设置HTTP(S)_PROXY。
- 数据重建详情见 [LongBench池准备说明](2026-09-15_longbench_deepseek_pool_preparation.md)；慢分片恢复详情见 [分片5/6下载恢复记录](2026-09-15_deepseek_shards_5_6_download_recovery.md)。

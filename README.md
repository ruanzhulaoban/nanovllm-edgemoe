<p align="center">
<img width="300" src="assets/logo.png">
</p>

<p align="center">
<a href="https://trendshift.io/repositories/15323" target="_blank"><img src="https://trendshift.io/api/badge/repositories/15323" alt="GeeeekExplorer%2Fnano-vllm | Trendshift" style="width: 250px; height: 55px;" width="250" height="55"/></a>
</p>

# Nano-vLLM

A lightweight vLLM implementation built from scratch.

## Key Features

* 🚀 **Fast offline inference** - Comparable inference speeds to vLLM
* 📖 **Readable codebase** - Clean implementation in ~ 1,200 lines of Python code
* ⚡ **Optimization Suite** - Prefix caching, Tensor Parallelism, Torch compilation, CUDA graph, etc.

## Installation

```bash
pip install git+https://github.com/GeeeekExplorer/nano-vllm.git
```

## Model Download

To download the model weights manually, use the following command:
```bash
huggingface-cli download --resume-download Qwen/Qwen3-0.6B \
  --local-dir ~/huggingface/Qwen3-0.6B/ \
  --local-dir-use-symlinks False
```

## Quick Start

See `example.py` for usage. The API mirrors vLLM's interface with minor differences in the `LLM.generate` method:
```python
from nanovllm import LLM, SamplingParams
llm = LLM("/YOUR/MODEL/PATH", enforce_eager=True, tensor_parallel_size=1)
sampling_params = SamplingParams(temperature=0.6, max_tokens=256)
prompts = ["Hello, Nano-vLLM."]
outputs = llm.generate(prompts, sampling_params)
outputs[0]["text"]
```

## Benchmark

See `bench.py` for benchmark.

**Test Configuration:**
- Hardware: RTX 4070 Laptop (8GB)
- Model: Qwen3-0.6B
- Total Requests: 256 sequences
- Input Length: Randomly sampled between 100–1024 tokens
- Output Length: Randomly sampled between 100–1024 tokens

**Performance Results:**
| Inference Engine | Output Tokens | Time (s) | Throughput (tokens/s) |
|----------------|-------------|----------|-----------------------|
| vLLM           | 133,966     | 98.37    | 1361.84               |
| Nano-vLLM      | 133,966     | 93.41    | 1434.13               |


## Star History

[![Star History Chart](https://api.star-history.com/svg?repos=GeeeekExplorer/nano-vllm&type=Date)](https://www.star-history.com/#GeeeekExplorer/nano-vllm&Date)

有。**你可以在本机亲自用 passphrase 解锁私钥，再让 Windows 的 `ssh-agent` 代为签名。** 这样我后续发起 SSH 连接时，如果工具进程能访问同一个 agent，就可以完成认证。你无需把 passphrase 发给我。

在**本机 Windows PowerShell** 运行：

```powershell
Get-Service ssh-agent
```

如果服务已运行，直接执行下面三行。如果服务是 `Stopped` 或 `Disabled`，先在管理员 PowerShell 运行 `Set-Service ssh-agent -StartupType Manual` 和 `Start-Service ssh-agent`，然后回到你平时使用的 PowerShell。

```powershell
ssh-add "$env:USERPROFILE\.ssh\id_ed25519_lab"
ssh-add -l
ssh -o BatchMode=yes longjing-1 hostname
```

`ssh-add` 提示时，你自己在终端输入 passphrase。`ssh-add -l` 只列出已加载密钥的指纹。最后一条如果输出 `longjing-1`，就确认你的 PowerShell 可以通过 agent 完成非交互登录。然后告诉我“验证通过”即可，我可以再测试工具会话能否访问同一个 agent。上次的远端执行请求还需要你在授权提示里批准，agent 解决的是 SSH 认证这一步。

如果你没有权限启动 Windows 服务，可以继续使用**已经登录的 VS Code 远端终端**。它已有可用的 SSH 会话，可以在那里执行 smoke test，无需重新解锁私钥。
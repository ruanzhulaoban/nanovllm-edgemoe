# Instella 27点重新采样：执行状态

## 本轮控制

目标：重做 `2026-09-24_instella_profile_comparison.md` 的全部三组×九cap，保持报告布局、配色、模块分组及计时分母不变，只重新抽取输入prompt。原报告和原始数据均保留。

- 新prompt采样seed=1；执行seed仍为0；不搜索seed或按曲线/需求量挑选样本。
- 从相同LongBench源数据全体4750条记录shuffle，分别取原窗口内前48条：8192–16384与2048–6144。
- tokenizer、数据archive及旧池hash检查通过；21个实际输入JSONL也逐文件验证与固定archive内容一致；token仍按Instella词表取模，不改用新的tokenizer。
- 新长context平均11957.1875，短context平均4039.9375；与旧48条样本分别重合4条、2条。独立随机抽样允许自然重合。
- 两组固定256输出；短原长组**保留旧48条输出长度向量**（1811token、均值37.7291667）。因此仅重采prompt，不采用新样本的答案长度。
- 长池gen256需求2316块，短池native/gen256需求789/829块。这是新样本自然形成的变化，不强行匹配旧需求。
- 全部cap：2、4、8、12、16、20、24、28、32；KV分别326、307、274、241、208、175、142、109、76。
- FP8、串行miss、无prefetch、关闭旧breakdown；只NVTX+CUDA event聚合，无CUDA activity trace。
- 运行源码hash `f0ebd0f615cf413af45cb09a7689f8ba73a80166735d0c2fc58228edef20dccd` 与此前短context一致；模型/插桩未修改。远端30项测试通过。缓存重启后恢复并成功保存。

## 环境控制的限制

启动后manifest核对：actual_config、模型config hash、软件包版本、CUDA版本一致；两轮均RTX4090/24GB，driver595.71.05、功耗上限450W。但GPU UUID从`GPU-ad0068be-27dd-fc45-b2e9-9fd6dd4394d8`变为`GPU-c1d5df54-4908-d445-8855-9cc69435978c`，物理显卡已更换。采样时核心频率也不同（2820 vs2760MHz；频率是动态值）。因此软件与负载设置只改prompt，但并非严格相同物理硬件的单变量实验，耗时差不能全部归因于重新采样。[环境核对](artifacts/2026-09-28_instella_resample_seed1/environment_comparison.json)。

## 运行状态

2026-09-28 **13:51:26（北京时间）** 后台启动，驱动PID **1859**，依次long、gen256、native，每组九cap。首点已进入正式serving。预计全程3–4小时，约 **16:50–17:50** 完成，随新样本调度步数及系统负载浮动。

远端根目录：`/root/autodl-tmp/nvmm-profile-results/2026-09-28_instella_resample_seed1`。

[本地自动回传/生成状态](artifacts/2026-09-28_instella_resample_seed1/delivery_status.md) 随后台工作流更新；[远端状态快照](artifacts/2026-09-28_instella_resample_seed1/status.json) 每分钟同步。实验当前未完成，新报告不提前填入旧数据。

## 自动产物

全部27点成功后，本地后台工作流自动rsync回传结果并逐文件核验SHA256，再生成：

- `experiments_docs/2026-09-28_instella_profile_comparison_seed1.md`
- `experiments_docs/artifacts/2026-09-28_instella_resample_seed1/` 下三张同布局PNG/PDF、CSV/JSON、原始结果、SQLite和Nsight。

后处理核验所有cap/KV、FP8、运行开关、runtime seed、源码hash、新输入池hash、逐请求输出长度、runner/collector/SQLite成功状态；任一失败不发布成功报告。最低cap、占比及趋势文字由新数据计算，不沿用旧结论。后处理已用明确标记的临时旧数据fixture验证：图像与原版字节一致；缺点和配置篡改等七类负例均被拒绝，fixture不是新实验结果。

再随机采样一次可以检验结论对输入的敏感性，但不能仅凭第二轮就保证统计可靠性。已知原serving跨运行输出/路由波动仍存在；本轮不同时改动缓存算法。

[采样清单](artifacts/2026-09-28_instella_resample_seed1/pool_manifest.json) · [采样脚本](artifacts/2026-09-28_instella_resample_seed1/build_pools.py) · [扫描脚本](artifacts/2026-09-28_instella_resample_seed1/run_sweep.py) · [报告生成脚本](artifacts/2026-09-28_instella_resample_seed1/build_report.py)

## 16:56 进度更新（2026-09-28，UTC+8）

远端已完成23/27点：long与gen256各9点全部完成，native已完成cap2/4/8/12/16，cap20于16:55:46启动，之后为24/28/32。已完成点状态均为complete，未见失败；本地自动回传工作流仍正常等待。剩余GPU实验约10–15分钟，包含回传、SHA256校验和绘图，预计新报告约17:10–17:20生成。此时尚未生成最终报告。

## 自动完成记录

2026-09-28T17:06:16+08:00：27/27完成，原始材料已回传且SHA256一致，新图表与报告已生成：[新报告](2026-09-28_instella_profile_comparison_seed1.md)。

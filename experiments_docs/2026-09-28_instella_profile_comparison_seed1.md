# Instella：不同 context／输出长度下的 cap 与耗时组成

合并三组重新采样prompt的实验、共27个点：48请求、约12k×256，约4k×256，约4k×池原始输出（平均37.7token）。均为FP8、同一Instella cap/KV容量表、串行miss、无预取；NVTX + 应用CUDA events，无CUDA activity trace。

本轮prompt采样seed=1，模型／执行seed仍为0。仅重新采样输入prompt，原长组沿用上一轮48个请求的输出长度向量（合计1811token，均值37.729167）；两组短context共享输入prompt。本轮长／短context实际平均长度为11957.19／4039.94token。图表布局、配色和计时分组与2026-09-24报告相同。重新采样的一次测量可以检查结论对输入样本的敏感性，**不能单凭第二次实验证明结论可靠或估计统计置信度**。

**环境控制限制：** 两轮均为RTX 4090，软件版本、驱动及功耗上限一致，但物理GPU UUID不同。因此不能将新旧耗时差全部归因于prompt重新采样。核心频率为动态采样值，也未锁定。旧设备记录：`NVIDIA GeForce RTX 4090, GPU-ad0068be-27dd-fc45-b2e9-9fd6dd4394d8, 595.71.05, 24564 MiB, 450.00 W, 2820 MHz, 10251 MHz`；新设备记录：`NVIDIA GeForce RTX 4090, GPU-c1d5df54-4908-d445-8855-9cc69435978c, 595.71.05, 24564 MiB, 450.00 W, 2760 MHz, 10251 MHz`。

## 1. Decode各部分占比随cap的变化

**每行一个setting，左图看累计秒数，右图看占比；同一颜色始终代表同一部分。** 各行左图纵轴独立，跨行比较请读数值，不比较柱子的像素高度。cap作为离散实验点等距排列。

![Decode模块组成](artifacts/2026-09-28_instella_resample_seed1/decode_composition.png)

[下载矢量PDF](artifacts/2026-09-28_instella_resample_seed1/decode_composition.pdf)

### 怎么读

- **12k×256**：cap2→32，miss加载／就绪等待累计时间从445.8秒变为71.6秒，占比从65.3%变为9.1%；attention占比从10.9%变为27.6%。本轮总时间最低点为cap20（566.4秒），cap32为892.5秒。
- **4k×256**：cap2→32，miss加载／就绪等待累计时间从237.2秒变为93.7秒，占比从75.0%变为25.6%；attention占比从7.7%变为18.3%。本轮总时间最低点为cap8（346.9秒），cap32为400.5秒。
- **4k原长**：cap2→32，miss加载／就绪等待累计时间从55.3秒变为19.2秒，占比从67.6%变为26.3%；attention占比从9.7%变为19.7%。本轮总时间最低点为cap24（91.9秒），cap32为98.9秒。输出总量只有1811token，不能将它与256输出组的绝对耗时差全归因于context。

这里“占比上升”不等于该部分绝对耗时增加，所以同时提供左侧绝对时间。上述最低点仅指本轮实际测量；不同setting的最优cap必须分别读数，不能直接移用。

### 计时与拆分口径

分母是三个顺序顶层范围 `model + lm_head + argmax_readback` 的CUDA event流区间之和，**不是完整decode墙钟，也不是GPU kernel busy time**。只累计叶模块，绝不再叠加其父级 `routed_experts` 或 `miss_path`。

- 路由与打包：router + routing_histogram + routing_pack。
- 共享／Dense专家：shared_experts + dense_mlp。
- Norm／Embedding／输出：norm_residual + embedding + final_norm + lm_head + argmax_readback。
- 流区间剩余项：顶层总区间减去所有已分配叶模块。它包含未单独覆盖的间隙与插桩边界影响，**不直接命名为Python时间**。
- miss加载／就绪等待是在compute stream上的区间，可能包含主机提交空隙及等swap stream；不能解释为纯PCIe或纯反量化时间。

绘图脚本核对了27点collector完整性、所有计时叶模块恰好覆盖一次、剩余项非负及堆叠总量一致。

## 2. 完整serving中prefill、decode与汇总的比例

![Serving组成](artifacts/2026-09-28_instella_resample_seed1/serving_composition.png)

[下载矢量PDF](artifacts/2026-09-28_instella_resample_seed1/serving_composition.pdf)

分母为应用CPU时钟测得的完整`serving`范围。prefill、decode使用引擎逐步wall累计；event读取／汇总在原有逐步同步后执行，单列其经过时间；其余间隙作为残差保留。该汇总成本只是profiler开销的一部分，不是全部插桩成本。暖机、模型加载、最终序列化不在此图内。

## 3. 配合并发、步数、命中和吞吐观察

![机制指标](artifacts/2026-09-28_instella_resample_seed1/mechanism_curves.png)

[下载矢量PDF](artifacts/2026-09-28_instella_resample_seed1/mechanism_curves.pdf)

此图横轴按真实cap数值间距排列。曲线连接仅方便看趋势；每点一次测量，没有误差条。原serving存在跨运行输出和路由波动，不能据此对小幅差异作统计结论。12k与4k使用不同输入池，也不能把两组区别当成只改变context长度的严格因果实验。

## 数据与复用

- [合并CSV](artifacts/2026-09-28_instella_resample_seed1/comparison.csv)
- [图表数据与分组说明JSON](artifacts/2026-09-28_instella_resample_seed1/chart_data.json)
- [绘图脚本](artifacts/2026-09-28_instella_resample_seed1/plot_profiles.py)
- [报告生成及完整性检查脚本](artifacts/2026-09-28_instella_resample_seed1/build_report.py)
- [54个绘图输入文件SHA256](artifacts/2026-09-28_instella_resample_seed1/source_manifest.json)
- [81个运行／分析文件、采样清单及输入池SHA256与元信息](artifacts/2026-09-28_instella_resample_seed1/report_validation.json)

CSV中的 `gpu_0_s` 至 `gpu_7_s` 对应JSON的`gpu_categories`；`wall_0_s` 至 `wall_3_s` 对应`wall_categories`。所有图提供PNG与PDF，可用脚本从本地归档重新生成。

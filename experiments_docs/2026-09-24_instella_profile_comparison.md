# Instella：不同 context／输出长度下的 cap 与耗时组成

合并三组已归档实验、共27个点：48请求、约12k×256，约4k×256，约4k×池原始输出（平均37.7token）。均为FP8、同一Instella cap/KV容量表、串行miss、无预取；NVTX + 应用CUDA events，无CUDA activity trace。

## 1. Decode各部分占比随cap的变化

**每行一个setting，左图看累计秒数，右图看占比；同一颜色始终代表同一部分。** 各行左图纵轴独立，跨行比较请读数值，不比较柱子的像素高度。cap作为离散实验点等距排列。

![Decode模块组成](artifacts/2026-09-24_instella_profile_comparison/decode_composition.png)

[下载矢量PDF](artifacts/2026-09-24_instella_profile_comparison/decode_composition.pdf)

### 怎么读

- **12k×256**：cap2→32，miss加载／就绪等待累计时间从418.0秒降至76.5秒，占比从68.3%降至9.5%；attention占比从11.6%升至27.3%。等待减少并未保证总时间下降，需结合右侧cap的步数增长看。
- **4k×256**：同区间miss等待占比75.6%→26.5%，attention占比7.2%→18.2%。本轮总时间最低点为cap2（337.1秒），不能把12k的最优cap20直接搬过来。
- **4k原长**：miss等待占比66.1%→23.3%；本轮总时间最低点为cap24（83.5秒），cap32为86.7秒。输出总量只有1811token，不能将它与256输出组的绝对耗时差全归因于context。

这里“占比上升”不等于该部分绝对耗时增加，所以同时提供左侧绝对时间。

### 计时与拆分口径

分母是三个顺序顶层范围 `model + lm_head + argmax_readback` 的CUDA event流区间之和，**不是完整decode墙钟，也不是GPU kernel busy time**。只累计叶模块，绝不再叠加其父级 `routed_experts` 或 `miss_path`。

- 路由与打包：router + routing_histogram + routing_pack。
- 共享／Dense专家：shared_experts + dense_mlp。
- Norm／Embedding／输出：norm_residual + embedding + final_norm + lm_head + argmax_readback。
- 流区间剩余项：顶层总区间减去所有已分配叶模块。它包含未单独覆盖的间隙与插桩边界影响，**不直接命名为Python时间**。
- miss加载／就绪等待是在compute stream上的区间，可能包含主机提交空隙及等swap stream；不能解释为纯PCIe或纯反量化时间。

绘图脚本核对了27点collector完整性、所有计时叶模块恰好覆盖一次、剩余项非负及堆叠总量一致。

## 2. 完整serving中prefill、decode与汇总的比例

![Serving组成](artifacts/2026-09-24_instella_profile_comparison/serving_composition.png)

[下载矢量PDF](artifacts/2026-09-24_instella_profile_comparison/serving_composition.pdf)

分母为应用CPU时钟测得的完整`serving`范围。prefill、decode使用引擎逐步wall累计；event读取／汇总在原有逐步同步后执行，单列其经过时间；其余间隙作为残差保留。该汇总成本只是profiler开销的一部分，不是全部插桩成本。暖机、模型加载、最终序列化不在此图内。

## 3. 配合并发、步数、命中和吞吐观察

![机制指标](artifacts/2026-09-24_instella_profile_comparison/mechanism_curves.png)

[下载矢量PDF](artifacts/2026-09-24_instella_profile_comparison/mechanism_curves.pdf)

此图横轴按真实cap数值间距排列。曲线连接仅方便看趋势；每点一次测量，没有误差条。原serving存在跨运行输出和路由波动，不能据此对小幅差异作统计结论。12k与4k使用不同输入池，也不能把两组区别当成只改变context长度的严格因果实验。

## 数据与复用

- [合并CSV](artifacts/2026-09-24_instella_profile_comparison/comparison.csv)
- [图表数据与分组说明JSON](artifacts/2026-09-24_instella_profile_comparison/chart_data.json)
- [绘图脚本](artifacts/2026-09-24_instella_profile_comparison/plot_profiles.py)
- [54个输入文件SHA256](artifacts/2026-09-24_instella_profile_comparison/source_manifest.json)

CSV中的 `gpu_0_s` 至 `gpu_7_s` 对应JSON的`gpu_categories`；`wall_0_s` 至 `wall_3_s` 对应`wall_categories`。所有图提供PNG与PDF，可用脚本从本地归档重新生成。

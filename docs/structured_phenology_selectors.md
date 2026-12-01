# TimeMatch 结构化分点与 Selector 对照

四个源域分别使用原版 TimeMatch 闭集 Source checkpoint。每个源域先按种子 1 的原始数据划分，从训练集和验证集分别抽取最多 384 和 96 块地，训练一套 NDVI 结构化分点器 10 轮。PC1 由原始 checkpoint 的冻结 PSE 特征拟合，与 NDVI 共同给出候选，网络用 NDVI 为候选打分。标签只用于训练阶段的分层抽样和同类监督。测试集保留用于最终评估。

固定原始 checkpoint 给出的参考特征，为每块源域训练和测试地块用完整可用日期生成一次切点。启用 PELT 时，只在网络划出的各上升段、回落段内部单独对 PSE 特征运行 RBF-PELT。使用绝对惩罚 0.8、最小段长 3 个观测。网络切点保留原日历坐标。微调的随机 30 点视图按日期归段，空段自动跳过。

| 配置 | AT1 | FR1 | FR2 | DK1 |
| --- | --- | --- | --- | --- |
| 网络切点 + 局部 PELT，INSHAPE Selector | ✓ | ✓ | ✓ | ✓ |
| 网络切点 + 局部 PELT，带保守候选的组合 Selector | ✓ | ✓ | ✓ | ✓ |
| 网络切点，带保守候选的组合 Selector | ✓ | | | |

九组均按相同原版权重初始化 PSE、LTAE 和分类头，微调这三个模块及各组 Selector 20 轮。分点网络输出预先缓存，微调期间固定。非组合组沿用保留观测的分类和稀疏损失。组合组沿用现有组提议和排序训练，测试时由排序器选出一组。两组的 Keep 分类都只向 LTAE 提供实际保留的观测和日期。

在服务器仓库根目录运行。默认从 `outputs/timematch_historical_rerun_seed1/source/closedset_source_<tile>_seed1` 读取原版 checkpoint。归档后的存放目录可通过 `SOURCE_ROOT` 指定。

```bash
nohup env PYTHON_BIN="$CONDA_PREFIX/bin/python" GPUS="0 1 2 3" \
  bash closedset_scripts/run_structured_phenology_selectors_4gpu.sh \
  > /dev/null 2>&1 &
tail -F logs/timematch_structured_phenology_selectors_seed1/launcher.log
```

可用 `RESUME=1` 复用已完成的分点器、切点缓存和微调模型。每个 GPU 负责一个源域，`CALENDAR_JOBS` 控制每域并行准备候选的 CPU 进程数，默认 4。

- `summary.csv` 报告每组 Full / Keep Macro-F1、候选段数、选中段数、保留观测比例及不连续选中比例。
- `by_class.csv` 报告逐类 Full / Keep F1、网络切点数一致率、同角色切点在 ±7 天内匹配的 F1、匹配切点平均日期误差及 PELT 补点数。类内统计抽取最多 512 对不同地块。三个角色分别匹配，网络切点统计与 Selector 无关。
- 每组 `visualization/<域>/` 每类最多画同样的 3 块测试地，左右分别显示完整观测及固定随机 30 点视图。蓝色虚线是网络切点，玫红点线是 PELT 补点，深色横条标出选中片段。iFFT 平滑只用于展示。

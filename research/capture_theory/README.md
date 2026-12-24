# 连五收子棋理研究

[进入棋理研究](https://yuzhouren2000.github.io/CaptureGomoku/theory/) · [棋理全文](https://yuzhouren2000.github.io/CaptureGomoku/theory/#read) · [七路证明](https://yuzhouren2000.github.io/CaptureGomoku/theory/#read/10) · [两子题](https://yuzhouren2000.github.io/CaptureGomoku/theory/#drill/1) · [三子题](https://yuzhouren2000.github.io/CaptureGomoku/theory/#drill/321)

点棋盘下的“在分析室打开”可从当前步骤继续试下。局面由棋序重建，选线、提子、奖励着和分支都会保留。在线版底部可下载单文件离线版。

直接用浏览器打开 [study.html](study.html)。单文件含 23 个棋例、47 条路线、320 道两子题、64 道三子题和 [研究全文](REPORT.md)，离线可用。棋谱坐标从左上 A1 起，包含 I。可导出当前棋序供原项目 Studio 载入。

推荐从 [有五不收](study.html#lesson/wait)、[唯一胜点](study.html#lesson/fork)、[七连收](study.html#lesson/seven) 开始。报告第十章给出七路证明的条件及首应表。未修改原游戏规则、权重和训练流程。

## 快速核验

从仓库根目录执行。棋例用仓库自带 Studio 的 JavaScript 引擎检查。七路证明只依赖 Linux 或 WSL、G++ 及支持 BMI2 的 x86-64 CPU，编译时保留全部断言。

```sh
node research/capture_theory/check_reader.cjs
bash research/capture_theory/verify7.sh
```

后者重建并检查 19 棵策略树。程序中的 B 是每轮先行者，W 是应对者。黑先占 D4 的那组恰好反色。成功要求每个应对后的全部空点通过，叶子按 60 段逐条验算对子和保留点。找不到方案会返回失败，不等于证明对方胜。日志见 [pair7.txt](data/pair7.txt)。

## 关键数据

| 关注点 | 文件 |
|---|---|
| 版本与样本 | [权重校验](data/weights.json)、[Git 快照](data/sources.json)、[全期汇总](data/v4.json)、[恢复核验](data/archive.json) |
| 棋理在实战的频率 | [统计](data/stats.json)、[逐局表](data/game_stats.csv.gz)、[上限验证](data/certificates.json) |
| 改余子与强制选招 | [同盘余子](data/stock.csv)、[双方余子](data/clockgrid.csv)、[配对差值](data/compare_stats.json)、[逐项结果](data/compare.csv) |
| 四种设置的新对局 | [768 局棋谱](data/clock_complete.json.gz)、[逐局表](data/clock_complete.csv)、[按开局配对](data/clock_complete_stats.json) |
| 残局与漏着 | [两子](data/two_stats.json)、[三子](data/third_stats.json)、[三子复查](data/third_verify.json)、[最后一子](data/finish_stats.json)、[七连收](data/seven.json) |
| 开局 | [首着与搜索分](data/openings.csv)、[几何分布](data/geometry.json) |

CSV 中 gid 是恢复棋局的零起编号，i 或 k 是给定棋局此前已完成的动作数。JSON.GZ 为 gzip 压缩的 JSON。四组新对局取 arena.py 的 clock_jobs 前四种设置各 32 批，完整交叉两版权重、32 个开局和三种额度。其余未完成批次的缓存留在本机 runs/capture_theory 下，未作胜率统计。

## 从原始数据重建

本次使用 WSL、Python 3.10、PyTorch 2.10 CPU、NumPy 2.2.6、pandas、SciPy、scikit-learn、pybind11 和 markdown-it-py。需要仓库环境以及 base.py 中 LOG 和 PAGE 所指的 Git 历史。assets.py 从 [v4 发布包](https://github.com/yuzhouren2000/CaptureGomoku/releases/tag/run-main_v4) 下载固定指纹的权重和最近棋谱。以下操作会写入研究目录下的同名数据，建议在单独工作副本运行。

```sh
d=research/capture_theory
export PYTHONPATH=.:$d OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
bash "$d/build.sh"
for file in assets network collect recover patterns; do python "$d/$file.py"; done
python "$d/compute.py" open confirm
python "$d/intervene.py" stock compare
python "$d/outcomes.py" compare
```

重建网页需保留本目录的 data 成果并已恢复 runs/capture_theory/recent.json.gz。执行 `python research/capture_theory/build_reader.py`。配对实验和证明的脚本各自独立，整套重新运算需较长时间。仅阅读、核验网页棋谱或复算七路无需下载训练材料。

# 连五收子棋理研究

[棋理研究](https://yuzhouren2000.github.io/CaptureGomoku/theory/) · [布局](https://yuzhouren2000.github.io/CaptureGomoku/theory/#read/opening) · [中盘](https://yuzhouren2000.github.io/CaptureGomoku/theory/#read/middle) · [一局复盘](https://yuzhouren2000.github.io/CaptureGomoku/theory/#read/match) · [七路证明](https://yuzhouren2000.github.io/CaptureGomoku/theory/#read/10)

[研究全文](REPORT.md) 从规则推导布局与中盘的局部结论，再用独立枚举、棋谱追踪与模型对照检验。胜负证明、强制收五、对局观察和网络偏好有不同的适用范围。没有修改原游戏规则、权重和训练流程。

用浏览器打开 [study.html](study.html) 即可离线阅读图文。点插图可看原谱与分支，从棋盘下方进入 Studio 继续推演，亦可导出棋谱。坐标从左上 A1 起，字母包含 I。旧版分享过的局面链接仍可打开。

## 全局价值

[全局形势判断](https://yuzhouren2000.github.io/CaptureGomoku/theory/#read/value) 从剩余手子推到所需净收数，分开讨论现在能收的、收后还能做的、对手能拆掉的。棋图可切换黑白增组点，核对整回合后局面如何改变。

| 核验对象 | 材料 |
|---|---|
| 统计设计与留出 | [实验口径](global_plan.md)、[逐局收支](data/balance.csv.gz)、[局面特征](data/value_features.csv.gz)、[分阶段评估](data/global_value.json) |
| 双方各走一手 | [枚举核对](data/verified_growth.json)、[独立引擎复算](checkgrowth.cpp)、[第 528 局](https://yuzhouren2000.github.io/CaptureGomoku/theory/#lesson/gain/0/0) |
| 同账面时比较增组点 | [分棋盘和颜色](data/growth_test.json)、[十一路复核样本](data/growth11.csv.gz) |
| 布局两组三的使用次序 | [构造和全应手验证](opening_race.py)、[原始落点与计数](data/opening_race.json)、[两图对照](https://yuzhouren2000.github.io/CaptureGomoku/theory/#lesson/race/0/0) |
| 第 7943 局 | [整回合枚举及最小值见证](data/survive.json)、[只收一次](https://yuzhouren2000.github.io/CaptureGomoku/theory/#lesson/rebuild/2/0)、[收满三组](https://yuzhouren2000.github.io/CaptureGomoku/theory/#lesson/rebuild/3/0) |
| 只改一子胜负相反 | [局面和应对表](data/balance_pair.json)、[完整策略验证](verify_balance.cpp)、[验证输出](data/balance_proof.txt)、[两图对照](https://yuzhouren2000.github.io/CaptureGomoku/theory/#lesson/swing/0/0) |

单独复核七路两图只需从仓库根目录编译下列程序。保留断言。程序固定一方的策略，遍历另一方的全部走法。

```sh
g++ -O3 -std=c++17 -march=native research/capture_theory/verify_balance.cpp -o /tmp/verify_cg_balance
/tmp/verify_cg_balance
```

下方的重建流程编译扩展并恢复棋谱后，可单独运行全局实验。仅重算分阶段预测时，可用已提交的两张压缩表直接运行 global_value.py，无需恢复棋谱。

```sh
d=research/capture_theory
export PYTHONPATH=.:$d OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
for file in balance value_features global_value verify_growth growth_test opening_race survive balance_pair; do
  python "$d/$file.py"
done
```

balance 表中以 b、w 区分黑白。built、broken、waste、cashed 分别为新增组、被提损失、收五额外损失和收数。next_ 列为从当前到结束的变化，after_ 为各自又交手四次后的局面，均不得用作当前特征。o4、o8、o12、m16 取双方各交手 4、8、12、16 次，r 与 p 分别取初始手子数减、加相应次数。各阶段可能取到同一盘甚至同一局面。生存到某个阶段的样本只代表这个条件下的对局。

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
| 三子与收五的局部推导 | [独立枚举](verify_shapes.py)、[引擎验证记录](data/verified_shapes.json) |
| 第一组四 | [逐局追踪](data/continuity.csv.gz)、[分层汇总](data/continuity.json) |
| 同盘棋形 | [八向平均策略](data/shape_policy.json.gz)、[配对结果](data/shape_summary.json) |
| 布局和中盘 | [实战分期](data/stage_history.json)、[192 个对照局面](data/development.csv)、[配对汇总](data/development_stats.json)、[逐局搜索](data/development.json.gz)、[21 处加深复查](data/development_depth.json.gz) |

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
python "$d/verify_shapes.py"
python "$d/continuity.py"
python "$d/shape_policy.py" run
python "$d/stage_history.py"
python "$d/development.py" run
python "$d/review_development.py" run
```

重建网页需保留本目录的 data 成果并已恢复 runs/capture_theory/recent.json.gz。执行 `python research/capture_theory/build_reader.py`。配对实验和证明的脚本各自独立，整套重新运算需较长时间。上述带 run 的命令去掉 run 后会读取留存的搜索结果。仅阅读、核验网页棋谱或复算七路无需下载训练材料。

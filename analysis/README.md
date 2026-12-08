# 性能数据与复算

| 数据 | 内容 |
| --- | --- |
| [四档性能表](../evidence/four-profile-results.csv) | 最好实测、批 token 配置、KV 页和计分口径 |
| [FlashComm1 逐轮对照](../evidence/nightly-flashcomm1.csv) | 0.32 Nightly 两档 TTFT、TPOT、草拟推进和吞吐 |
| [DraftGraph 版本对照](../evidence/draftgraph-rc1-nightly.csv) | 0.32 RC1 和 Nightly 均启用 draftgraph 后的对照 |
| [共用服务首轮](../evidence/g4-initial-phase.json) · [固定种子复验](../evidence/g4-seeded-phase.json) · [启用臂跨轮](../evidence/g4-active-reproducibility.json) | 在同口径请求下拆分首片、滚动、排空、平均在途与草拟工作量 |

## 从仓库根目录运行

吞吐 A/B 直接读取 [共用服务数据](../results.csv)。C75 墙时样例使用匿名请求编号、阶段时钟和 DSpark 计数，可用 Python 3 标准库复算。

```bash
python3 tools/compare_runs.py results.csv
python3 analysis/compare-proposal-work.py evidence/c75-proposal-example.json
python3 analysis/compare_aisbench.py --help
```

墙时分解工具按 48 条、每条 1,024 输出的 DSpark7 配对口径核验并复算。分项是客户端时间的代数分解。日志工具用于解析 0.26rc2 的 AISBench 日志与 DSpark 计数，按同 seed 比较。

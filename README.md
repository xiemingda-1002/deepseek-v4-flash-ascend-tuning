# DeepSeek V4 Flash W4A8 在 Ascend 910B 上的推理调优笔记

单机八卡，vLLM-Ascend 0.32 Nightly，DP1×TP8，DSpark7。AISBench 使用 48 条请求、并发 12、每条输出 1,024 token。吞吐为整机输出 token/s。下表各行使用独立的服务配置，并取该配置的最好实测轮次。

| 场景 | 输出吞吐（tok/s） | 主要优化方向 |
| --- | ---: | --- |
| 32K 关前缀缓存 | 333.4346 | C4 稀疏注意力分行、Prefill 尾块合并 |
| 64K 关前缀缓存 | 194.9021 | C4 分行、调整长 Prefill 预算、改善 KV 布局 |
| 32K 开前缀缓存 | 632.0713 | QLI Top-512、DFlash 预编译、短 Decode 图内写入优化 |
| 64K 开前缀缓存 | 461.0669 | 原生 QLI、pre-HC 短视图、预置已验证的 Triton 编译产物 |

## 两种上下文长度共用一套服务

共用服务可以按实际批次形状选择不同的算子路径，但 FlashComm1、批 token 预算和 KV 页池由服务启动配置决定。试验在同一进程先后计分 32K 和 64K。开缓存时典型未命中后缀约为 4.2K 和 8.3K token，两档每条请求分别命中 28,672 和 57,344 token，零新增抢占。

| 试验 | 32K（tok/s） | 64K（tok/s） |
| --- | ---: | ---: |
| 首轮，关闭 G4 | 636.6532 | 436.2715 |
| 首轮，启用 G4 | 609.0409 | 488.3693 |
| 固定编译种子复验，关闭 G4 | 598.3689 | 443.6027 |
| 固定编译种子复验，启用 G4 | 609.0362 | 447.5650 |

G4 指在四卡子组内把符合条件的长 Prefill 按行分摊。此方案复用原 Q/O 权重，用两次激活交换恢复原行序和头布局。首轮关闭臂的 64K 计分期间新增一个 DFlash 设备编译产物，反序复验的两臂均预置同一份编译种子，四个计分窗口均未见新增设备对象。64K 的配对收益由 **11.94%** 降至 **0.89%**。32K 的开关差值反转，两轮启用臂都约 609.04 tok/s，现有证据不足以将 32K 的差值归因到 G4。

## 实验经验

- 先定位真实批次。长 Prefill 加入混合步后，已调度的 Decode 仍要等本步结束。区分八卡共同参与通信的时间与早到 rank 等待末卡的时间。
- 验证正确性再扩覆盖范围。先在相同真实 KV 页上核对有序索引、Attention、可用的 FP32 LSE 和输出，再验证全层及后继 FULL 图。
- 核验命中和抢占。AISBench 命中率按真实输入 token 求比值。这里的 32K／64K 日志命中率约为 87.28%／87.39%，名义长度计算均为 87.5%。
- 把首次编译、草拟工作量和整轮吞吐一起记录。固定请求和命中口径后，跨服务的草拟推进仍会变化。单层墙时和正式整轮墙时应分别报告。
- 用真实覆盖次数估算算子上限。32K 的一种 Q4267 批形在八卡单层诊断中保守净省约 2.19 ms。按 25 波、21 层外推，未扣准备开销时约 1.15 秒，低于该轮需要追回的约 2.76 秒。

## 复算

```bash
python3 tools/compare_runs.py results.csv
```

脚本以每对测量的首轮为基准，复算输出吞吐变化、整轮墙时差和目标差。需要 Python 3 标准库。

## 关缓存与版本选择

关缓存时，两种长度的并行拓扑可保持相同，启动配置仍需分别照顾长 Prefill。用 64K 配置共跑两档实测为 **317.60／193.46 tok/s**，比独立最好值分别低约 **4.75%／0.74%**。32K 的优化优先减少 Prefill 尾块对已调度 Decode 的阻塞，64K 优先处理更长查询的稀疏注意力与 KV 布局。热缓存的算子选择不能直接外推到关缓存。

比较软件版本时，至少固定权重、并行方式、DSpark、公开压测输入、缓存契约与计分前预热状态。一次请求在设备端没有输出时，结合八卡设备 trace 和主机入队时间判断在等编译、前序计算还是集合通信。单看不同机器上的总吞吐，无法归因到 CPU 架构。

## 相关代码

- [Ascend 910B 启动和验证工具](https://github.com/xiemingda-1002/deepseek-v4-flash-ascend-deploy)
- [vllm-plugin-FL 个人仓](https://github.com/xiemingda-1002/vllm-plugin-FL)
- [vllm-ascend 个人仓](https://github.com/xiemingda-1002/vllm-ascend)
- [MiniMax-M3 BF16 Ascend 分支](https://github.com/xiemingda-1002/vllm-plugin-FL/tree/feature/ascend-minimax-bf16-refresh)
- [Qwen3.6 MTP Ascend 分支](https://github.com/xiemingda-1002/vllm-plugin-FL/tree/feature/ascend-qwen36-mtp)

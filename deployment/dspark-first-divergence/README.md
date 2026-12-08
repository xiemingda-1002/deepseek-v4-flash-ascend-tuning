# 热32 DSpark 首分歧诊断

[部署与验证](../README.md) · [性能数据与复算](../../analysis/README.md)

这套独立工具用固定 R3 的真实 FULL Q88/Q96 回放与原生贪心 verifier 观察两轮首个可比决策。它只记录已消费的 draft 以及 stock 实际返回的 target winner。适用于非计分诊断。

- 真实 FULL 回放返回后只加宿主批次标记。仅 DP1、TP8、PP1、DCP1、无 PCP、未启用 batch-sharded sampling 的 rank0 取证。每请求实际调度 8 行、7 个 draft，所有行均为 Decode，无请求或 token padding。前缀必须匹配整批稳定请求 ID。
- verifier 保留原 `gather_draft_sampled`、采样参数、Ascend rejection/resample、结果计数和返回顺序。仅在温度全零、无 grammar、水印、adaptive、synthetic、block 和概率 draft logits 时取证。只读 stock 张量，不加 kernel、collective 或 logits 回读。
- 用实际 position 与 stock 已提交 token 缓冲核对 anchor 和此前完整历史。最多每波读 12 × 35072 个 INT32 历史 token，约 1.61 MiB，再读几 KiB 调度和结果。输出保存历史 SHA-256、完整有序请求和每行有效结果，不保存历史原文或未写输出尾。拷贝和哈希会改变宿主时序。

## 用现有热32 fixture

1. 在一次性源码目录中执行 `python3 install.py UPSTREAM_ROOT ASCEND_ROOT --check`。通过后去掉 `--check` 安装，保留输出的补丁文件 SHA。安装器核验固定上游 runner/verifier 和实际 Ascend runner、Triton 重绑定、rejection/resample 共 6 份源码。按源 SHA 拒绝叠加已改动这些入口的其他覆盖层。
2. 两臂共用现有公开 prefix fixture 的 prompts、发包顺序、temperature=0、客户端采样选项、预热及服务配置。让诊断 fixture 为两臂发相同明确的 `request_id`，诊断请求共用一个前缀，预热与背景流量使用别的前缀。已有 driver 若不能固定 request ID，复用其 payload 并用已有 fixture 客户端的显式 `request_id` 能力发包。先确认服务收到的 worker request ID 保持该前缀。
3. 逐臂设置 `VLLM_DISABLE_REQUEST_ID_RANDOMIZATION=1`、`XMD_DSPARK_OBSERVE_ID_PREFIX` 和 `XMD_DSPARK_OBSERVE_DIR`。目录须新建、可写、通过服务可见，按臂独立。默认取头 4 个合格波；可指定 `XMD_DSPARK_OBSERVE_Q=88` 或 `96`，以及 `XMD_DSPARK_OBSERVE_SKIP` 跳过指定数量的合格波。两臂使用相同选取规则。目录变量未设时关闭。
4. 当两臂均有完整的 `rank0.json`，执行 `python3 compare.py LEFT/rank0.json RIGHT/rank0.json`。收据按 Q、真实请求顺序、绝对位置和每请求完整历史摘要配对。首 4 波不保证存在共同批次。若没有，输出 `no_exact_causal_cohort`、两边未配对数量，退出 1；未完成或非法的收据退出 2。换更窄的隔离 fixture 或使用下述选择器复跑诊断，再判断。单次诊断结果无法作正式吞吐证据。

先从一臂完成收据选一个 `waves[i].selector`，再给另一臂设 `XMD_DSPARK_OBSERVE_COHORT` 为该值，并指定 `XMD_DSPARK_OBSERVE_WAVES=1`、`XMD_DSPARK_OBSERVE_SKIP=0`。这个选择器固定 Q 和**有序请求 ID/真实 anchor 位置**。默认最多检查 16 个合格波，`XMD_DSPARK_OBSERVE_SCAN` 可在 1–32 调整。非匹配波只读取已有 positions，不耗完整取证配额。扫描用尽时写不完整收据，实际候选波少于扫描限额且没有匹配时可能无文件。即使另一臂捕到同选择器，离线比较仍须逐请求通过完整历史摘要，避免把同位置的不同 token 历史当作同输入。

## 解释结果

每请求输出只覆盖已评估位置。首拒绝时 stock 输出已经保存该位置 target winner；7 个全接受才有第 8 个 bonus。拒绝后的未到达位置不参与比较。报告同时给出整批 draft 是否逐字相同，以区分**同完整批输入**和**同单请求因果前缀**。同一请求第一处分歧可归类为 consumed draft、target、两者，或者 stock bonus。若整批 draft 不同，即使单请求前缀一致，也不能排除同批别的行对 target 数值的影响。target 分歧也无法单独定位到模型 logits 或 verifier；consumed draft 分歧无法单独定位到 DSpark 生成或投递，本版本无 producer hook。不同独立服务的 KV 物理布局也未在此验证。匹配不到批次或没看到分歧，都不排除其他未捕获波上的漂移。

本地 CPU 验证使用 `python3 test_cpu.py --roots UPSTREAM_ROOT ASCEND_ROOT`。覆盖真实源码编译、取消插桩后原代码逐字一致、SHA 错误拒绝、Q88/Q96、背景波和 selector、anchor 与 count 检查、只比较有效前缀以及跨臂有序因果配对。这组 CPU 用例不需要 NPU。

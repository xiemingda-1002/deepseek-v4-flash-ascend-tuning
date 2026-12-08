# DSV4 源码和补丁索引

[仓库首页](../../README.md) · [部署与验证](../README.md) · [四档参数和实测](../../experiment-record.md)

| 范围 | 公开源码 | 验证状态 |
| --- | --- | --- |
| [冷 32K](nightly-delivery/cold32/) | vLLM 调度器尾块合并，vLLM-Ascend C4 分行、元数据、Arena 对齐和 stash alias | 交付配置，最好 333.4346 tok/s |
| [冷 64K](nightly-delivery/cold64/) | C4 分行、共享元数据与全层覆盖校验 | 交付配置，最好 194.9021 tok/s |
| [热 32K](nightly-delivery/hot32/) | DFlash 预编译、C75、SWA 槽位直写安装器和 QLI512 内核差分 | 交付配置，最好 632.0713 tok/s |
| [热 64K](nightly-delivery/hot64/) | Arena 与 pre-HC 源码、Triton 种子构建及审计 | 交付配置，最好 461.0669 tok/s |
| [共用服务实验](experiments/g4-qli-compose/) | 无重复 Q/O 权重的 G4、32K QLI512，包含全层影子和正式验证脚本 | 固定种子复验 609.04／447.57 tok/s，两档未同时达标 |
| [0.26rc2 历史补丁](historical-026/) | R17 专用 KV 写回、R20 DSA-CP AllGather 重叠、R32 多 DP 等长快路径 | R17 已构建实测。R20 通过应用和语法校验。R32 另通过 CPU 布局测试 |

四档采用 0.32 Nightly（87bcf5b）。[镜像覆盖索引](nightly-delivery/overlay-index.json) 列出实际镜像保留的补丁路径、镜像基线及源码覆盖文件的 SHA-256。继承层里的补丁文件可能在特定场景没有启用，以该场景实际配置为准。R29 在现有材料中有适用性说明，未找到独立补丁文件。

公开源码包需要部署方提供固定基线镜像、模型权重、OPP 设备对象和 Triton 编译种子。共用服务的验证脚本还需要冻结的 AISBench 输入、基准驱动和影子回执。安装器按固定源码指纹检查。共用服务脚本的共享锁已改为通用名称并重算清单。发布时检查了补丁格式、Shell 和 Python 语法、实验脚本清单。

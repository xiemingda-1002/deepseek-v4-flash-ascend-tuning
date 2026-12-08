# Ascend 910B 部署与验证

从 910B 单机八卡交付流程整理的公开启动和验证工具。需要本地已有模型权重和兼容的交付镜像。该镜像的入口须接受 `cold32`、`cold64`、`hot32`、`hot64` 场景名，并读取 `MODEL_DIR`、`PORT` 和 HCCL 网络环境。镜像及其算子覆盖层需由部署方提供。

## 场景入口

| 场景名 | 输入长度 | 前缀缓存 |
| --- | --- | --- |
| `cold32` | 32K | 关 |
| `cold64` | 64K | 关 |
| `hot32` | 32K | 开 |
| `hot64` | 64K | 开 |

[四档实测配置](../experiment-record.md) · [源码、补丁和镜像覆盖索引](patches/)

## 启动与冒烟

从仓库根目录进入 `deployment/`，设置交付镜像、模型目录和 HCCL 网卡。

```bash
cd deployment
IMAGE=your-delivery-image:tag MODEL_DIR=/path/to/weights DSV4_IFACE=eth0 \
  ./start-910b.sh hot32
python3 tools/probe-dual-length.py smoke.json --endpoint http://127.0.0.1:18731 --model dsv4
```

启动器使用 Docker、宿主机 Ascend 驱动和八张空闲卡。每次启动使用独立的编译及服务状态目录。混合长度冒烟同时发出 32K、64K 各一条请求，检查返回用量和请求重叠时间。正式吞吐用独立 AISBench 用例计分。

## 专项验证

- `tools/selector.py` 保存 32K 缓存命中混合步的 QLI512 路由条件，限一个 4,179 行 Prefill 与十或十一条各八行的 Decode。
- `tools/audit-triton-seed.py ROUND_DIR SEED.tar.gz` 以压测窗口的 Prometheus 快照时间为界，核对新增设备对象是否与种子逐字节一致。读取原热 64K 回执目录结构。
- 有关实测数据、A/B 干扰项和适用条件，见 [调优笔记](../)。
- [DSpark 首分歧诊断](dspark-first-divergence/) 用于非计分 FULL Q88/Q96 回放，记录 verifier 实际消费的 draft 和原生返回 token。比较时校验完整有序请求和 token 历史。该诊断工具需匹配固定的 runner 源码指纹。

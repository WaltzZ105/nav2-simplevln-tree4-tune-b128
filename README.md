# NAV2 × SimpleVLN · Tree4 调参实验

**港大正在训练或已经有权重的同学，请直接看 [128 条闭环评测与自动选 best](BEST.md)**。在独立目录运行，可以补测历史断点并跟踪后续新权重。无需重启现有训练。请先保留每 400 步及末步的 `nav2.pt`。评测使用[独立的门控验证数据](https://huggingface.co/datasets/WaltzZ105/nav2-tree4-r2r-eval128-20261225)，不要将它混入训练集。

**本轮调参只用 2026 年 12 月 20 日生成的 Tree4 r2 原树数据（加入额外纠偏样本之前）。** 复用这份数据对应的全量视觉缓存、索引和 Qwen3.5-4B 基座，从基座第 0 步开始训练。无需重采图片、重建树或重新提取特征。基线的最终权重和断点仅作对照。

## 训练数据核对

指定数据集为 [`WaltzZ105/nav2-tree4-r2-simplevln-20261220`](https://huggingface.co/datasets/WaltzZ105/nav2-tree4-r2-simplevln-20261220/tree/4f505ea9dcaff6b22b6efb592eeaec257de04f00)，固定使用下方的 `dataset_revision`。这份数据对应 **2026 年 12 月 22 日的 SimpleVLN 视觉历史基线**（`a70f1a2`，全局 batch 320，9,039 步）。可直接查阅该次训练保存的 [DATA_IDENTITY.json](https://huggingface.co/AlienHu/nav2-simplevln-tree4-20261222-a70f1a2/blob/521b4ad144765a1593ad48fc7fc408967b774d83/DATA_IDENTITY.json)。日期分别指数据生成日和基线实验日。

**请排除** 追加 81,712 条纠偏样本的版本、后续扩充纠偏版、旧版约 907 万条的 Chunk3 数据及其裁剪版。多份数据都可能使用相同的采样预算，选目录时请核对以下字段。

```json
{
  "dataset_repo": "WaltzZ105/nav2-tree4-r2-simplevln-20261220",
  "dataset_revision": "4f505ea9dcaff6b22b6efb592eeaec257de04f00",
  "policy": "tree4_90deg_stride4_r2_q512_simplevln_rgb8_v1",
  "source8_sha256": "805fe81395ccbbdf22993c2e809e6832b23d521aabe8fa17f1e34bc7b84bf5c7",
  "index_sha256": "7af585a2b79b209cfeeb44281971c84edc8602cf1064d83ffa5ea3c1b7830a0e",
  "query_ids_sha256": "dfc6b227ceab40ea006080da3dd59b93115788eb172c30303569a7060f3e5275"
}
```

| 本地核对位置 | 预期内容 |
|---|---|
| `$NAV2_DATA/nav2-tree4-20261220-r2/READY.json` | `complete=true`，`version=tree4_90deg_stride4_r2`。共 2,892,312 行，其中 R2R 898,144 行、RxR 1,994,168 行 |
| `$NAV2_DATA/nav2-tree4-20261220-r2/grid/query_ids_512.npy` | SHA-256 对应 `query_ids_sha256` |
| `$NAV2_DATA/nav2-tree4-q512-b320-1220/runs/mild/batches_source8.npy` | SHA-256 对应 `source8_sha256`。保留原文件名和顺序，本轮由脚本在内存中切为 128 条一批 |
| `$NAV2_WORK/full/index/ready.json` | 文件 SHA-256 对应 `index_sha256`。全量索引有 3,960,505 张图，`smoke=false` |
| `$NAV2_WORK/full/features/ready.json` | `schema`、`model`、`index` 与 [基线配置](config/peer_dp4.json) 同名字段一致。全量缓存有 3,868 个分片 |

配置好下方路径后，在仓库根目录运行 **`bash tune.sh check`** 可单独核对数据，不会启动训练。命令应正常退出并输出含 `verified` 的 JSON。核验包括原树协议、网格、采样顺序、基座和索引指纹，以及缓存分片的记录、大小和时间戳。它不会逐字节重读所有图像和缓存。若不匹配，请先核对 `NAV2_DATA`、`NAV2_WORK` 和 `NAV2_MODEL`，保留现有数据和校验值。

## 训练配置与启动

**全局 batch 固定 128，训练 22,597 步。** 单机数据并行。训练脚本根据显式选定的 GPU 数和单卡 batch 计算梯度累积次数，不限定显卡型号。需要原训练环境支持的 NVIDIA GPU、原生 BF16 和足够的单卡显存。新卡请先跑内置三步检查。

在上述基线使用的 Python 3.12 环境中执行。把四个路径替换成已有目录，再把 `CUDA_VISIBLE_DEVICES` 改成这次实际分到的卡。已经设置好的数据、模型和工作目录环境变量可以保留。

```bash
git clone https://github.com/WaltzZ105/nav2-simplevln-tree4-tune-b128.git
cd nav2-simplevln-tree4-tune-b128

export NAV2_PEER_ROOT=/path/to/previous-code
export NAV2_DATA=/path/to/tree4-data
export NAV2_WORK=/path/to/previous-work
export NAV2_MODEL=/path/to/Qwen3.5-4B

unset NAV2_RUN NAV2_STOP_AT NAV2_TEST_MICRO NAV2_SMOKE NAV2_SMOKE_STEPS
unset NAV2_NPROC NAV2_RECOMPUTE_LAYERS NAV2_SAVE_STEPS NAV2_SWITCH_FROM NAV2_TAG
export CUDA_VISIBLE_DEVICES=0,1,2,3
export NAV2_MICRO=2
export NAV2_EVAL=0

bash tune.sh plan
bash tune.sh check
```

确认输出与上面的数据版本一致后，再执行完整调参实验。

```bash
bash tune.sh start
```

| 路径 | 应当能在其中找到 |
|---|---|
| `NAV2_PEER_ROOT` | 基线代码目录中的 `third_party/ms-swift` 和 `third_party/SimpleVLN`。若依赖单独安装，可沿用原来的 `PYTHONPATH` 和 `SIMPLEVLN_ROOT` |
| `NAV2_DATA` | `nav2-tree4-20261220-r2/`、`nav2-simplevln-tree4-prep-1220/` 及 `nav2-tree4-q512-b320-1220/` 的共同父目录 |
| `NAV2_WORK` | 原 `full/index/ready.json` 及 `full/features/ready.json` 所在工作区的根目录，路径末尾不要加 `full` |
| `NAV2_MODEL` | 基线 Qwen3.5-4B 基座的配置、分词器和权重 |

`plan` 只显示配置。核对 `logical_global_batch` 和 `physical_global_batch` 都为 128。`start` 会依次执行 CPU 测试、数据校验、独立试跑两步、恢复一步、验证导出，再从基座开始正式训练。前置检查失败即退出，不会重建缓存或擅自调整单卡 batch。首次全训建议为输出预留 90 GiB 以上磁盘空间，日志和评测另计。

## 可用卡数与显存

只需指定卡号列表和 `NAV2_MICRO`。梯度累积次数等于 `128 / (可见卡数 × NAV2_MICRO)`，必须整除。下表给出配置示例，显存可行性和速度需要在实际机器上验证。

| CUDA_VISIBLE_DEVICES 示例 | 卡数 | 每卡一次处理 | 自动累积 | 全局 batch |
|---|---:|---:|---:|---:|
| `3` | 1 | 2 | 64 | 128 |
| `1,6` | 2 | 2 | 32 | 128 |
| `0,1,2,3` | 4 | 1 | 32 | 128 |
| `0,1,2,3` | 4 | 2 | 16 | 128 |
| `0,1,2,3` | 4 | 4 | 8 | 128 |
| `0,1,2,3,4,5,6,7` | 8 | 2 | 8 | 128 |

- 分到 3 张卡时请显式选其中 2 张，分到 6 张卡时可选 4 张。脚本拒绝无法整除的组合，不会把全局 batch 补到 132。不同卡数下总步数均为 22,597。
- 显存吃紧可手动设 `NAV2_MICRO=1`，累积次数相应增加。显存充足可以试 4。更小的单卡 batch 通常降低激活显存，吞吐可能下降。单卡仍需容纳完整模型和优化器。
- 每次更换配置先看 `bash tune.sh plan`。真实运行后检查 `TREE4 STEP` 日志，`micro × dp × accumulation` 必须等于 128。短试跑不能保证所有长输入都能放下。
- 切换机器时保留原环境、基座和数据校验记录。共享盘之外复制缓存需保留分片时间戳。若原数据、分片元数据或基座与记录不符，请检查挂载和路径。

## 输出和断点

启动时会打印输出目录。默认四卡、每卡 2 条的正式目录是 `$NAV2_WORK/full/tree4-b128-r32-a64-lr100-head60-v2-dp4-m2`。试跑另加 `-probe`。相同配置要再开一轮，可在启动前指定 `export NAV2_TAG=trial2`，目录会再带上标记。旧目录保留，脚本拒绝覆盖已有实验。

| 命令 | 用途 |
|---|---|
| `bash tune.sh test` | 仅 CPU 测试 |
| `bash tune.sh check` | 检查基座、原树、索引、排表和缓存元数据 |
| `bash tune.sh probe` | 真实全量缓存，独立执行前两步 |
| `bash tune.sh probe-resume` | 恢复到第 3 步，验证导出及事件日志，成功后显示 `probe-passed` |
| `bash tune.sh train` | 已手动完成检查后，从基座启动一轮 |
| `bash tune.sh resume` | 相同卡数、单卡 batch 和标记下，从本实验最近的正式断点继续 |
| `bash tune.sh switch /absolute/path/to/stopped-run` | 从已停止的本实验正式目录迁移到新的执行配置 |

每 200 步及末步保存。目录中的 `resume.pt` 是含优化器、学习率调度器、随机状态和样本位置的滚动断点。`checkpoint-22597/nav2.pt` 用于最终评测。仅恢复本人生成或确认可信的断点。若试跑失败且未生成断点，使用新标记重试。

### 训练中途变更卡数

先确认原任务已经停止，并且原正式目录有 `config.json` 和完整的 `resume.pt`。以下示例将四卡任务迁移到两卡。请保留上文的工作区、数据和基座变量，按实际情况替换旧目录与新卡号。

```bash
old="$NAV2_WORK/full/tree4-b128-r32-a64-lr100-head60-v2-dp4-m2"
export CUDA_VISIBLE_DEVICES=1,6
export NAV2_MICRO=2
export NAV2_TAG=move1
bash tune.sh plan
bash tune.sh check && bash tune.sh probe && bash tune.sh probe-resume &&
  bash tune.sh switch "$old"
```

`switch` 在独立目录继续原样本位置和优化器状态，保留原目录。仅允许改变卡数、单卡 batch 和对应的累积次数。新增的进程使用本次初始化的随机状态。归约顺序变化可能带来数值差异。后续同配置中断时，保留新标记并用 `bash tune.sh resume`。切换前不要执行 `start`，该命令会开始新的完整实验。

## 相比原树基线改了什么

| 项目 | 原树基线 | 本次调参 |
|---|---:|---:|
| 全局有效 batch | 320 | **128** |
| 优化器更新次数 | 9,039 | **22,597** |
| 预热步数 | 30 | **75** |
| LoRA rank / alpha | 8 / 16 | **32 / 64** |
| LoRA 峰值学习率 | 6e-5 | **1e-4** |
| 导航头和输入投影峰值学习率 | 6e-5 | 6e-5 |
| LoRA 参数量 | 2,981,888 | 11,927,552 |

预热均覆盖 9,600 条有效样本。保留余弦衰减、AdamW、权重衰减 0.01、梯度裁剪 1 和前 12 层重算。LoRA 的 alpha/rank 仍为 2，注入原来的 40 处注意力投影，不增加 MLP。视觉编码器和语言基座保持冻结。

- 仍为 90°、640×480，当前帧保留 300 个视觉 token。采样历史中最近四张各 48 个，更早四张各 12 个，不输入历史动作。保留 512 个极坐标查询、软热图和四步动作监督。
- 原始 source8 文件路径仍带 `b320`。训练时按原顺序读取 2,892,312 个有效行号，重新划分为 22,596 个完整批和一个含 24 条有效样本的尾批。仅尾批有 104 个零监督位置。五组全轮总数不变，每步的组内数量随批次边界改变。
- `config/peer_dp4.json` 记录原实验身份。实际配置看 `plan` 和正式目录的 `config.json`。按已见样本数比较时，原第 400 步对应本次第 1,000 步。多项超参一起调整，效果需结合相同评测协议判断。

## 选 best 与单次评测

港大 B128 调参实验请优先按 [BEST.md](BEST.md) 运行独立评测，覆盖 400 到 22,400 步及末步 22,597，共 57 份。先按成功数，再按 SPL，再取较早步数。缺测会标为未完成。下方的老入口仅做逐次评测，不管理最佳权重，避免和独立评测重复运行。

默认 `NAV2_EVAL=0`。沿用基线的 Habitat 环境并导出 `NAV2_SIM_PYTHON`、`NAV2_EVAL_EPISODES`、`NAV2_EVAL_SCENES` 等变量，训练前设 `NAV2_EVAL=1` 可每 400 步及末步跑 128 条闭环。评测最多使用前 4 张可见卡。显存紧张时可在训练退出后单独运行。

```bash
run="$NAV2_WORK/full/tree4-b128-r32-a64-lr100-head60-v2-dp4-m2"
bash tune.sh evaluate "$run/checkpoint-22597/nav2.pt"
```

内置面板为 128 条、300 步上限。与外部 640 条评测对比时，两版都要在同一套协议下跑。旧的加载器写死了 rank 8，请使用本仓库的评测代码和依赖来读取新权重。

## 来源和验证范围

[原代码](https://github.com/WaltzZ105/nav2-simplevln-tree4) · [原数据快照](https://huggingface.co/datasets/WaltzZ105/nav2-tree4-r2-simplevln-20261220/tree/4f505ea9dcaff6b22b6efb592eeaec257de04f00) · [原实跑源码](https://huggingface.co/AlienHu/nav2-simplevln-tree4-20261222-a70f1a2/tree/521b4ad144765a1593ad48fc7fc408967b774d83/source) · [验证记录](VALIDATION.md)

沿用 Python 3.12、PyTorch 2.9.1、Megatron Core 0.18.0 和 ms-swift 提交 `5ef0daa3d34d2c6a3f2ac705f0a58a67e0f13da2`。仓库仅含代码、测试、配置和说明，不含训练集、视觉缓存或模型权重。上游项目与数据沿用各自使用条款。

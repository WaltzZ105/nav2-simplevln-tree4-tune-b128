# 港大 Tree4 B128 调参实验 · 闭环评测和最佳权重

**交给负责评测的 AI**　请在独立目录克隆本仓库，用已有训练环境和基座。找到当前正式 B128 输出目录，先执行 `plan`，核对数据、模拟器与分配到的空闲 GPU，跑 `smoke`。有专用空卡就用 `watch` 跟踪，没空卡就等训练释放后用 `finish` 补测。保留所有候选直到确认选优结果。禁止为此重启训练、重训、改 batch、改采样、删断点或挤占正在训练的卡。

## 怎么选

- 使用原树调参版的完整训练，共 22,597 次更新，global batch 128，LoRA rank 32、alpha 64。权重文件名是 `checkpoint-<step>/nav2.pt`。不要选带 `-probe` 的目录或 `resume.pt`。
- 训练每 200 步保存一次。固定评测 400、800、…、22,400 和末步 22,597，共 **57 个候选**。这里的 best 指这 57 个检查点中验证表现最好的一份。发现缺失会列出步数。只拿到最后一份权重时无法找回历史最佳。
- 固定 [128 条 R2R val_unseen](config/panel128.json)。90°，640×480，前进 0.25 m，转向 15°，一次决策最多 4 个动作，遇 STOP 立即截断。每条最多 300 个原子动作，执行 STOP 且终点距离严格小于 3 m 才算成功。按原协议用最多 8 张历史图，近期 4 张各 48 tokens，早期各 12，不输入历史动作。
- 优先按 **成功条数最高** 排序，平局取 SPL 更高，再平局取更早的步数。完整 128 条逐决策轨迹通过复核后才纳入。4 条冒烟、未完成、训练 loss、640 条外部评测均不参与。样本固定，重复挑选会带来选择偏差。另报 640 条时请披露与本面板的重叠，最好单列未参与选模的路线。
- 原训练启动时即使 `NAV2_EVAL=0` 也能补测。不要再另开一个训练作业。建议沿用 `NAV2_EVAL=0` 配合本工具，避免两套评测重复占卡。老版在线结果没有绑定完整权重哈希，本工具只续用自己的可核验记录。

## 1. 选定权重目录

在港大既有 Python 3.12 训练环境另开一个终端，保留模型依赖及 GPU 驱动。下方路径按实际机器替换，使用绝对路径。无需重建训练集和 804 GB 视觉缓存。

```bash
git clone https://github.com/WaltzZ105/nav2-simplevln-tree4-tune-b128.git nav2-eval128
cd nav2-eval128
sha256sum -c SHA256SUMS
export NAV2_PEER_ROOT=/path/to/original-code
export NAV2_MODEL=/path/to/Qwen3.5-4B
export NAV2_WORK=/path/to/previous-work
export EVAL_HOME=/path/to/persistent/private-eval128
umask 077
mkdir -p "$EVAL_HOME"
find "$NAV2_WORK/full" -maxdepth 2 -path '*/tree4-b128-*/config.json' -print
```

从正式训练日志的 `Tree4 tuning full, output` 核实路径。把下方示例的 `dp4-m2` 换成实际输出名，含自定义标签。目录内需有训练的 `config.json` 和各候选目录。请使用 Bash，以保留参数数组。

```bash
RUN="$NAV2_WORK/full/tree4-b128-r32-a64-lr100-head60-v2-dp4-m2"
OUT="$EVAL_HOME/selection-b128"
ARGS=(--run "$RUN" --out "$OUT")
bash best.sh plan "${ARGS[@]}"
```

如果曾用 `tune.sh switch` 更换卡数或单卡批量，需给出同一实验从最早到最新的全部分段。把上面的数组换成 `ARGS=(--run "$RUN1" --run "$RUN2" --out "$OUT")`。程序按 `SWITCH.json` 切分更新区间，切换点归前一段。配置相同的不同实验仍须人工核对血缘，旧切换文件没有父权重哈希。更换分段前先停独立的评测进程。保留训练和检查点，重开评测时给出所有分段。若回退覆盖已评测的步数，另选全新 OUT。不同实验、不同面板不要共用目录。

## 2. 准备 128 条数据

请由使用者本人登录 [门控数据集](https://huggingface.co/datasets/WaltzZ105/nav2-tree4-r2r-eval128-20261225)，确认 [Matterport3D 条款](https://kaldir.vc.in.tum.de/matterport/MP_TOS.pdf) 等访问条件。仅限非商业学术用途。不要在聊天或日志里发令牌。登录原训练数据集不会自动获得这个独立数据集的权限。

```bash
export NAV2_PANEL_DIR="$EVAL_HOME/panel"
unset HF_HUB_OFFLINE
hf auth whoami   # 若还未登录，用 hf auth login 登录已获准的账号
python -B panel_data.py "$NAV2_PANEL_DIR"
```

脚本固定 HF 提交，约 277 MiB，包含 128 条验证标注和 4 套 Habitat 场景及导航网格。下载、解包时建议预留 1 GiB 临时空间，解包后自动核验。若服务器无法访问 HF，在可用的授权环境下载同一提交的 `dev128.tar`，使用 `python -B panel_data.py "$NAV2_PANEL_DIR" --archive /absolute/path/dev128.tar`。请保留包内 NOTICE 和授权记录。

若已有获授权的 [R2R-CE 验证集](https://github.com/jacobkrantz/VLN-CE) 和 [MP3D 资产](https://niessner.github.io/Matterport/)，也可改用以下命令。场景根目录下要有 `mp3d/<id>/<id>.glb` 及配套 `.navmesh`。脚本只抽取 128 条并链接现有场景，不改源文件。

```bash
python -B panel_data.py "$NAV2_PANEL_DIR" \
  --episodes /path/to/val_unseen.json.gz --scenes /path/to/scene_datasets
```

## 3. 准备 Habitat

若有同版 Habitat，只需在评测终端设置 `NAV2_SIM_PYTHON`，需要时另设 `NAV2_SIM_PYTHONPATH` 和 `NAV2_SIM_LD_LIBRARY_PATH`。模拟器和大模型分属两个 Python 进程。无环境时在 Linux x86_64 上执行以下命令。需要 conda、git 和可用的 NVIDIA EGL，容器需暴露 graphics 驱动。

```bash
# 只首次安装。创建独立路径下名为 robotwin 的环境，不替换训练环境
bash install_sim.sh "$EVAL_HOME/sim"
# 每个评测终端都要执行，主 Python 保持原训练环境
source "$EVAL_HOME/sim/use-sim.sh"
```

安装版本为 Python 3.9、[Habitat-Sim 0.2.4](https://anaconda.org/aihabitat/habitat-sim) headless、[Habitat-Lab v0.2.4](https://github.com/facebookresearch/habitat-lab/tree/v0.2.4)、NumPy 1.26.1、Gym 0.22.0。模型侧需要原版 ms-swift，`NAV2_PEER_ROOT/third_party/ms-swift` 应存在，或沿用原训练的 PYTHONPATH。若 EGL 初始化失败，先核实显卡分配、驱动和容器图形库。禁止用黑图、缓存图片或开环指标代替闭环。

## 4. 实际运行

```bash
# 下面 0 仅为示例。请指定调度器实际分配的 1 到 4 张专用卡
export CUDA_VISIBLE_DEVICES=0
bash best.sh smoke "${ARGS[@]}"
```

冒烟只跑 4 条，优先用已保存的正式候选，也支持先拿第 200 步做测试。检查 `$OUT/smoke` 中的模型、模拟器日志、逐路线结果和图像异常记录。无任何导出时先等第 200 步。确认通过后，下列命令按需选一条。长期任务请用机器的任务队列或持久终端。

```bash
# 有专用评测卡。补测历史权重，每 45 秒检查新导出，测完全部候选后退出
bash best.sh watch "${ARGS[@]}"

# 只补测当前已保存的候选，结束后释放评测卡
bash best.sh scan "${ARGS[@]}"

# 训练结束后补齐并严格验收，有任何缺失就返回非零退出码
bash best.sh finish "${ARGS[@]}"
```

没有空闲卡就保留原断点，待训练释放后直接用 `finish`。可在另一台获授权的机器上挂载同一份只读权重目录，OUT 使用独立持久盘。不要清理正在排队的 `checkpoint-*/nav2.pt`。脚本逐个验证导出及其哈希，保留每次刷新最佳的权重和末步副本，最坏情况下约 39 GiB，轨迹另计。输入路径和评测版本要稳定。失败后查 `traces/step-*/eval-*/model-*.log` 和 `sim-*.log`，修复后重复原命令。已验收的轨迹会重新计分，成功完成的候选无需重新推理。

## 5. 交付

```bash
cat "$OUT/status.json"
cat "$OUT/scores.csv"
sha256sum "$OUT/best/nav2.pt" "$OUT/last/nav2.pt"
```

- 只在 `complete=true`、`evaluated=expected=57`、`missing=[]` 后报告最终最佳。未完成时报告当前最佳和缺失步数，不得将缺失值填成 0。
- `scores.csv` 中 SR 和 SPL 为 0 到 1 的小数。回报最佳和末步各自的步数、成功数 / 128、SR、SPL、SHA-256、可访问路径及全表。权重为导航推理导出，需要原 Qwen3.5-4B 基座。继续训练使用原训练目录的完整断点。
- `best` 和 `last` 是指向 `weights/` 下已验收副本的原子链接。跨机器复制时用 `cp -L "$OUT/best/nav2.pt" /destination/best.pt` 和对应的 `last/nav2.pt`，并保留各自的 `selection.json` 和整个评测档案。不要上传原场景、登录凭据或私有机器日志到 GitHub。
- 如要单独回测旧港大 B320 rank 8 基线，可用 `--baseline` 指定一个已汇总到同一目录且签名匹配的完整原版运行，另选 OUT。其计划为每 400 步及第 9,039 步，共 23 个候选。不能用这一模式混入纠偏版或 CFG。

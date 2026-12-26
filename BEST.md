# 港大 Tree4 B128 · 只评测接入后的新权重，原卡选 best / last

**给执行 AI 的指令**　接入时记录完整断点步数 `N`。只评测 `step > N` 的新权重，**不补测 N 及以前的任何权重**，不将旧结果混入本轮 best。只用当前训练作业分到的 GPU。不要搜索、申请或占用其他卡，不开 `watch`，不在训练计算时另跑推理。本次交接以本页为准。

**每 400 步和末步**　先保存完整断点 → 所有训练进程暂停更新 → 在原卡上并行测当前权重的 128 条路线（最多 4 卡）→ 更新 `best` → 子进程退出后立即续训（末步进入验收）。训练模型、优化器常驻，正常情况下每轮只重启评测子进程。收尾也只处理接入后的候选。`best` 是这个区间的最佳，`last` 是第 22,597 步。

| 当前状态 | 操作 |
| --- | --- |
| 正在训练，尚未接入本页流程 | 边训边做第 1～3 节和第 4.1 节的 CPU 准备。确认可保留原卡后，在下个完整断点按 4.2 一次性切换。 |
| 已按本页接入并设置 `--after` | 继续原作业，检查 4.3 的日志与结果。不要再起第二个训练或评测进程。 |
| 接入前已训完 | 已没有新候选，不回测、不重训。保留末步原始权重，报告本次没有可选的 best。 |
| 无法在原分配内安全切换 | 保持训练，报告当前状态。不要启动旧版补测命令或自行找卡。 |

**如何接入**　原版 `NAV2_EVAL=1` 能暂停更新跑评测，但没有接入可核验的选优流程。给另一个终端设置变量也不会改变正在运行的进程。第 4.1 节给出独立工作副本的接入补丁。下方补丁已做 CPU 模拟检查。实际显存余量和切换耗时需在港大原卡上验证。只在有原作业操作权限且配置吻合时切换。不得从头重训、改变训练卡数、单卡 batch、累积次数、采样、学习率或删除断点。

## 怎么选

- 使用原树调参版的完整训练，共 22,597 次更新，global batch 128，LoRA rank 32、alpha 64。权重文件名是 `checkpoint-<step>/nav2.pt`。不要选带 `-probe` 的目录或 `resume.pt`。
- 每 200 步保存。只选严格大于 `N` 的 400 的整数倍，以及之后的末步 22,597。例如接入点是第 2,000 步，首评是 2,400，直到 22,400 再加 22,597，共 52 份。如果接入点是 22,400，就只测 22,597，best 和 last 可以相同。
- 固定 [128 条 R2R val_unseen](config/panel128.json)。90°，640×480，前进 0.25 m，转向 15°，一次决策最多 4 个动作，遇 STOP 立即截断。每条最多 300 个原子动作，执行 STOP 且终点距离严格小于 3 m 才算成功。按原协议用最多 8 张历史图，近期 4 张各 48 tokens，早期各 12，不输入历史动作。
- 优先按 **成功条数最高** 排序，平局取 SPL 更高，再平局取更早的步数。完整 128 条逐决策轨迹通过复核后才纳入。4 条冒烟、未完成、训练 loss、640 条外部评测均不参与。样本固定，重复挑选会带来选择偏差。另报 640 条时请披露与本面板的重叠，最好单列未参与选模的路线。
- 使用新的选优目录。旧评测、旧权重和旧断点保留原样。早于或等于 `N` 的步数不进计划、不计缺失、不做冒烟。若之前安排了旧版 `finish` 或 `watch`，不要执行。确保作业收尾命令也换成本页的版本。

## 1. 选定权重目录

在港大既有 Python 3.12 训练环境用 Bash 准备。以下路径与变量需在原作业的切换终端中同样生效。下方路径按实际机器替换，使用绝对路径。无需重建训练集和 804 GB 视觉缓存。

```bash
git clone https://github.com/WaltzZ105/nav2-simplevln-tree4-tune-b128.git nav2-eval128-future
cd nav2-eval128-future
sha256sum -c SHA256SUMS
export NAV2_PEER_ROOT=/path/to/original-code
export NAV2_DATA=/path/to/tree4-data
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
OUT="$EVAL_HOME/selection-b128-future"
RUNS=(--run "$RUN")
```

如果原实验分过段，令 `RUN` 指向当前段，按时间顺序传入 `RUNS=(--run "$RUN1" --run "$RUN")`，有更多段就依次列全。核对各段 `SWITCH.json` 与训练日志，切换点归前段。分段信息只用于验证训练来源。首次使用全新的持久化 `OUT`，以后始终使用同一副本、同一目录、同一接入步数。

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

## 4. 在原作业内切换

### 4.1 训练继续运行时，先在独立副本完成准备

确认 `NAV2_PEER_ROOT` 下有原版依赖。用 `git diff` 或文件比对核实副本与当前正式训练的数据读取、模型、优化器、布局和断点格式一致。保留原启动脚本与配置。原卡清单从训练作业继承，禁止按机器上的 GPU 编号重新指定。首次接入时只在新克隆的 `nav2-eval128-future` 中应用下方补丁，原训练目录保持不变。

<details>
<summary>展开并执行一次，接入当前步评测与自动选优</summary>

补丁让 rank 0 调用 `best.sh scan`，只给子进程传本次步数与原卡列表。其他进程等待并同步状态。评测进程正常返回非零时记录失败，后续评测推迟到 `finish`，训练继续。`--after` 在计划、评测、统计和最终验收中使用同一个排除边界。漏传该参数会报错。先核对原始文件校验和，再应用补丁，记录差异，后续在线评测和 `finish` 必须在同一个副本运行。

```bash
(
set -e
sha256sum -c SHA256SUMS
cat > "$EVAL_HOME/same-gpu.patch" <<'PATCH'
--- a/best128.py
+++ b/best128.py
@@ -38,4 +38,6 @@

-def candidates(total):
-    return [*range(400, total, 400), total]
+def candidates(total, after=0):
+    if not 0 <= after < total:
+        raise ValueError("No future evaluation window for this cutover")
+    return [*range((after // 400 + 1) * 400, total, 400), total]

@@ -141,6 +143,6 @@

-def report(root, total, rows):
+def report(root, total, rows, after=0):
     rows = sorted(rows, key=lambda r: r["update"])
     steps = [r["update"] for r in rows]
-    planned = candidates(total)
+    planned = candidates(total, after)
     if len(steps) != len(set(steps)) or set(steps) - set(planned):
@@ -148,3 +150,3 @@
     missing = sorted(set(planned) - set(steps))
-    result = dict(complete=not missing, evaluated=len(rows), expected=len(planned),
+    result = dict(after=after, complete=not missing, evaluated=len(rows), expected=len(planned),
                   missing=missing, best=winner(rows) if rows else None, last=None,
@@ -223,3 +225,4 @@
     total = runs[-1][1]["steps"]
-    planned = candidates(total)
+    after = getattr(a, "after", 0)
+    planned = candidates(total, after)
     root = a.out.resolve()
@@ -229,3 +232,3 @@
         present = [s for s in planned if locate(runs, s)[0].is_file()]
-        print(json.dumps(dict(steps=planned, expected=len(planned), available=present,
+        print(json.dumps(dict(after=after, steps=planned, expected=len(planned), available=present,
                               missing=[s for s in planned if s not in present])))
@@ -242,3 +245,4 @@
              "config/vln_r2r.yaml", "training/tree4_head.py", "training/memory.py", "visual_tokens.py"]
-    protocol = dict(panel=evaluate.PANEL_SHA, episode_sha256=ASSETS["episode_sha256"],
+    after = getattr(a, "after", 0)
+    protocol = dict(after=after, panel=evaluate.PANEL_SHA, episode_sha256=ASSETS["episode_sha256"],
                     code={f:sha(HERE / f) for f in files}, steps=planned,
@@ -257,3 +261,3 @@
     if a.command == "smoke":
-        for step in [*planned, 200]:
+        for step in planned:
             path, sig = locate(runs, step)
@@ -262,9 +266,15 @@
                 return
-        raise ValueError("No scheduled export or checkpoint-200 available for smoke")
+        raise ValueError("No post-cutover export available for smoke")
     rows = prior(root, runs)
     finished = {r["update"] for r in rows}
-    result = report(root, total, rows)
+    result = report(root, total, rows, after)
     while not result["complete"]:
         ended_at_start = (roots[-1] / "COMPLETE.json").is_file()
-        for step in planned:
+        todo = planned
+        if a.command == "scan" and "NAV2_BEST_STEP" in os.environ:
+            current = int(os.environ["NAV2_BEST_STEP"])
+            if current not in planned or not locate(runs, current)[0].is_file():
+                raise ValueError(f"Bad or missing online checkpoint {current}")
+            todo = [current]
+        for step in todo:
             if step in finished:
@@ -275,3 +285,3 @@
             rows.append(run_one(root, step, path, sig))
-            result = report(root, total, rows)
+            result = report(root, total, rows, after)
             finished.add(step)
@@ -293,2 +303,3 @@
     p.add_argument("command", choices=("plan", "smoke", "scan", "watch", "finish"))
+    p.add_argument("--after", type=int, required=True, help="Exclude the cutover step and all earlier exports")
     p.add_argument("--run", type=Path, action="append", required=True,
--- a/training/megatron/nav2_megatron_trainer.py
+++ b/training/megatron/nav2_megatron_trainer.py
@@ -254,7 +254,32 @@
             dist.barrier()
+            if getattr(self, "_defer_panel", False):
+                return
+            done = torch.zeros(1, device="cuda", dtype=torch.int32)
+            proc = None
             if dist.get_rank() == 0:
-                command = [sys.executable, str(HERE / "evaluate.py"), str(output / "nav2.pt")]
-                if SMOKE:
-                    command += ["--limit", "4"]
-                subprocess.run(command, check=True)
+                try:
+                    args = json.loads(os.environ["NAV2_BEST_ARGS"])
+                    if Path(args[-3]).resolve() != OUTPUT.resolve() or args[-2] != "--out":
+                        raise ValueError("Last --run must match the resumed training output")
+                    ids = os.environ["CUDA_VISIBLE_DEVICES"].split(",")[:4]
+                    env = dict(os.environ, CUDA_VISIBLE_DEVICES=",".join(ids),
+                               NAV2_BEST_STEP=str(step))
+                    proc = subprocess.Popen(["bash", str(HERE / "best.sh"), "scan", *args], env=env)
+                except Exception as exc:
+                    print("Cannot start evaluation", repr(exc), flush=True)
+                    done.fill_(-1)
+            while True:
+                if proc is not None:
+                    try:
+                        done.fill_(1 if proc.wait(timeout=3) == 0 else -1)
+                    except subprocess.TimeoutExpired:
+                        pass
+                dist.broadcast(done, src=0)
+                status = done.item()
+                if status:
+                    break
+            if status < 0:
+                self._defer_panel = True
+                if dist.get_rank() == 0:
+                    print("Defer evaluation to finish from step", step, flush=True)
             dist.barrier()
PATCH
git apply --check "$EVAL_HOME/same-gpu.patch"
git apply "$EVAL_HOME/same-gpu.patch"
git diff --check
git diff --stat
python -B -m unittest discover -s tests -p test_best128.py
)
```

</details>

任意一项失败都先保持原训练。核对差异仅涉及 `best128.py` 的评测范围与选优和 `training/megatron/nav2_megatron_trainer.py` 的评测调用。不要往正在运行的代码目录覆盖文件。保持 `NAV2_MICRO`、`NAV2_TAG`（原来没设就保持未设）、训练环境和原分配不变。接下来在原作业环境准备变量，**暂不启动 GPU 进程**。

```bash
export NAV2_EVAL_EPISODES="$NAV2_PANEL_DIR/val_unseen.json.gz"
export NAV2_EVAL_SCENES="$NAV2_PANEL_DIR"
export NAV2_EVAL=1
unset NAV2_BEST_STEP
bash tune.sh plan
bash tune.sh check
```

确认 `tune.sh check` 的输出目录就是当前 `RUN`，单卡 batch × 原卡数 × 累积次数与原日志一致且等于 128。对比 `config.json`，检查基座、数据、缓存、标签、调度器及作业剩余时间。预留评测档案空间，权重副本最坏约 39 GiB，轨迹另计。

### 4.2 只在首次接入时切换一次

1. 等下个 `TREE4 SAVED n`。核实 `LATEST_CHECKPOINT.json`、`checkpoint-n/nav2.pt` 和可信的 `resume.pt` 同步到同一步。确认 `resume.pt` 含优化器、调度器、各卡随机状态和样本游标。仅在 `0 < n < 22597` 时续训。若接入前已到末步，停止本次接入，不做历史回测。
2. 用原作业管理方式在该保存边界结束旧训练进程组，保留作业及 GPU 分配。确认所有旧 rank 都已退出、训练锁已释放，再复核断点。不得取消资源分配、强杀、让两个训练进程共用输出目录，或用 `SIGSTOP` 把训练显存占住。无法安全交接就保持原训练。
3. 不用旧权重跑冒烟。首次接入时从已核实的完整断点固定 `N`，并将它保存在评测目录旁。后续即使重启也读同一份记录，不能把边界改成最新步数。以下命令必须在第 4.1 节打过补丁的副本运行。

```bash
set_future_panel() {
    local after
    after=$(python -B - "$RUN" "$OUT" <<'PY'
import json, sys
from pathlib import Path
run, out = (Path(x).resolve() for x in sys.argv[1:])
binding = out.with_name(out.name + ".cutover.json")
if binding.exists():
    saved = json.loads(binding.read_bytes())
    if saved["run"] != str(run):
        raise SystemExit("Wrong run for recorded cutover")
    n = saved["after"]
else:
    if out.exists() and any(out.iterdir()):
        raise SystemExit("Use a new, empty output directory")
    n = json.loads((run / "LATEST_CHECKPOINT.json").read_bytes())["step"]
    if not (run / "resume.pt").is_file() or not (run / f"checkpoint-{n}/nav2.pt").is_file():
        raise SystemExit("Incomplete handoff checkpoint")
    if type(n) is not int or not 0 < n < 22597:
        raise SystemExit("No valid future evaluation window")
    with binding.open("x") as f:
        json.dump(dict(run=str(run), after=n), f)
print(n)
PY
    ) || return 1
    ARGS=(--after "$after" "${RUNS[@]}" --out "$OUT")
    NAV2_BEST_ARGS=$(python -B -c 'import json,sys; print(json.dumps(sys.argv[1:]))' "${ARGS[@]}") || return 1
    export NAV2_BEST_ARGS
    bash best.sh plan "${ARGS[@]}"
}
set_future_panel
```

核实 `plan` 的 `after` 就是首次切换时的断点，所有 `steps` 都严格大于它。若命令失败、起点不符或计划中出现旧步数，禁止启动选优。不要去掉 `--after` 重试。此时 `missing` 中列出未来尚未产生的候选属于正常情况。

```bash
# 仅在训练进程退出后用原卡收尾。子 shell 不改变训练的可见卡。
panel_on_train_gpus() (
    : "${CUDA_VISIBLE_DEVICES:?必须继承原作业可见卡}"
    IFS=, read -r -a ids <<< "$CUDA_VISIBLE_DEVICES"
    IFS=,
    export CUDA_VISIBLE_DEVICES="${ids[*]:0:4}"
    bash best.sh "$1" "${ARGS[@]}"
)
```

### 4.3 续训并自动收尾

仅在 4.2 通过后执行下面一条命令。在原作业脚本内保留整个命令链，避免训练一结束就归还 GPU。使用 `resume`，不要执行 `start`、`train` 或 `switch`。

```bash
bash tune.sh resume && panel_on_train_gpus finish
```

- 核验 `TREE4 START` 从刚保存的步数恢复，游标和学习率连续，日志显示 `online eval=1`、原卡列表和全局 128。每 200 步照常保存，每 400 步和末步在线评测。例如从第 2,000 步接入，下次评测是 2,400 步，2,000 步及更早的权重永久排除在本次评测之外。
- 第一次在线切换记录保存时间、评测起止、显存峰值和下一训练步时间。核对 `$OUT/receipts/<step>.json`、`scores.csv`、`status.json`，确认只新增当前步并且下一步训练自动继续。已验收的权重无需再次推理。
- 模型和优化器常驻仍占显存，实际同卡余量以首次在线切换为准。评测子进程仍需加载模型。若出现 `Defer evaluation to finish`，检查 `$OUT/traces/step-*/eval-*/` 下的模型与模拟器日志，保留缺测清单。若训练进程也异常退出，先核对原卡与最近完整断点，再按原配置恢复，禁止另起一份训练。

### 4.4 只验收接入之后的权重

4.3 的命令已经串接 `finish`，正常结束无需再跑。它只检查 `step > N` 的计划，若接入后有评测失败，只重试这些新候选。接入前的权重即使仍在磁盘上，也不会触发推理或计入缺失。

如需在训练结束后重新验收，先用同一份补丁副本和原 `RUNS`、`OUT` 恢复环境。必须确认 `$OUT.cutover.json` 已存在，再执行 `set_future_panel` 和 `panel_on_train_gpus finish`。如记录缺失或与原始交接日志不符，先报告情况，不得退回旧版全程评测。

## 5. 交付

```bash
cat "$OUT/status.json"
cat "$OUT/scores.csv"
sha256sum "$OUT/best/nav2.pt" "$OUT/last/nav2.pt"
```

- 只在 `complete=true`、`evaluated=expected`（本次计划的候选数）、`missing=[]` 后报告最终最佳。未完成时报告当前最佳和缺失步数，不得将缺失值填成 0。
- `scores.csv` 中 SR 和 SPL 为 0 到 1 的小数。回报接入步数 `after`、首个评测步数、实际评测数及计划数，并列出区间最佳和末步各自的步数、成功数 / 128、SR、SPL、SHA-256、可访问路径及全表。权重为导航推理导出，需要原 Qwen3.5-4B 基座。继续训练使用原训练目录的完整断点。
- `best` 和 `last` 是指向 `weights/` 下已验收副本的原子链接。跨机器复制时用 `cp -L "$OUT/best/nav2.pt" /destination/best.pt` 和对应的 `last/nav2.pt`，并保留各自的 `selection.json` 和整个评测档案。不要上传原场景、登录凭据或私有机器日志到 GitHub。

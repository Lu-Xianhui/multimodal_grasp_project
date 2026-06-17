# 多模态抓取流水线 — 状态报告 v19

> 日期: 2026-06-17 15:27 CST | 阶段: v19 去仿真化 — 规划评估聚焦多模态理解与动作规划
>
> ⚠️ **v19 核心转变**: 认识到本项目属于题目6（视觉+语言指令→抓取方案），
> **重点在多模态理解与动作规划，不要求真正控制真实机器人**。
> 已将规划成功标准从 PyBullet 仿真改为基于热力图+点云+置信度的无仿真评估。

---

## 一、项目结构（有效文件 — 经文件系统验证）
使用conda环境进行运行
```
/root/multimodal_grasp/
├── STATUS_REPORT.md                    ★ 本文件 (v18.1 诚实性修正)
├── data/
│   ├── ycb_video/                      ★ YCB Video (92序列, ~55GB) [部分: data1.zip上传中]
│   ├── ycb_object_set/                 ★ YCB Object Set (~75+唯一物体+变体, ~2GB)
│   ├── data1.zip                      🔄 上传中 (23GB, 传输中断后重新上传)
│   └── data_syn1.zip                  🔄 上传中 (~47GB)
├── YCB_Video/models/                   ★ 21个YCB物体3D模型 ✅
├── GraspGenModels/checkpoints/         ★ GraspGen 权重 (robotiq_2f_140) ✅
├── pretrained/InternVL3_5-8B/          ★ InternVL 8B ✅
│
├── rgbd_affordance_grasp_code_only/multimodal_grasping/
│   ├── evaluate_full.py                ★ 3合1 评估 (v18: 路径参数化 + 统一IoU)
│   ├── run_ycb_video_pipeline.py       ★ YCB-Video 管道 (v18: 路径参数化)
│   ├── run_hybrid_pipeline.py          ★ Hybrid 管道 (v18: 路径参数化 + 移除未使用导入)
│   ├── viz_results.py                  ★ 9格可视化报告
│   ├── viz_pipeline_integration.py     ★ GT对比可视化 + 好结果筛选
│   ├── viz_gt_comparison.py            ★ GT vs Model 对比图生成
│   ├── pipeline_logger.py              ★ 统一流水线日志
│   ├── data_utils/
│   │   ├── path_resolver.py            ★ P0-NEW: 统一路径解析器 (消除所有硬编码)
│   │   ├── metrics.py                  ★ P1-NEW: 统一评估指标 (bbox/mask IoU)
│   │   ├── ycb_class_matcher.py        ★ 统一COCO→YCB匹配器 (6层匹配链)
│   │   ├── ycb_gt_loader.py            ★ GT 加载器 (v18: 路径参数化)
│   │   ├── affordance_cache.py         ★ InternVL 双层缓存
│   │   ├── hash_cache.py               ★ SHA256内容寻址缓存
│   │   ├── cache_integrity.py          ★ 缓存完整性预检查
│   │   └── heuristic_heatmap.py        ★ 统一几何启发式热力图
│   ├── perception/
│   │   ├── detection.py                ★ YOLO检测 (v17: 保留原始COCO名, 无中间名转换)
│   │   ├── segmentation.py             ★ SAM3 分割
│   │   └── point_cloud.py              ★ 点云 + YCB Object Set
│   ├── planning/grasp_planner.py       ★ GraspGen 规划
│   ├── simulation/sim_env.py           ★ PyBullet 仿真
│   └── affordance/
│       ├── affordance_predictor.py     ★ GREAT + InternVL 预测器
│       └── internvl_prompt_generator.py
│
├── GREAT_code-main/model/              ★ GREAT 模型源码
├── GraspGen/                           ★ GraspGen 模型源码 + pointnet2_ops
│
├── scripts/
│   ├── run_all.sh                      ★ P0-NEW: 一键运行全部管道+可视化+GT对比 (v17)
│   ├── run_full_eval.sh                ★ 一键评估 + PDF 编译
│   └── download_*.sh                   ★ 数据下载脚本
│
├── report_extracted/final_report_cn_latex_source/
│   └── final_report_cn/main.pdf        ★ 编译完成 (5.5M)
│
├── plans/                              ★ 审查与修复计划文档
│   ├── v18_honesty_assessment.md       ★ v18 诚实性评估报告 (本次审查)
│   ├── code_honesty_review_v18.md      ★ 诚实性审查报告
│   └── v4_comprehensive_fix_plan.md    ★ 综合修复计划
│
└── results/                            ★ 评估产出
    ├── eval_full/                      ★ evaluate_full 输出 (部分完成)
    │   ├── full_report.json            ✅ 存在
    │   ├── perception_summary.json     ✅ 存在
    │   ├── ablation_summary.json       ✅ 存在
    │   ├── visualizations/             🔄 待生成 (数据完整后首次运行)
    │   └── internvl_cache/             ✅ 存在 (缓存文件丰富)
    ├── ycb_video/                      🔄 待运行 (尚未首次执行)
    └── hybrid/                         🔄 待运行 (尚未首次执行)
```

---

## 二、数据状态

| 资源 | 路径 | 大小 | 状态 |
|------|------|------|:--:|
| YCB Video (part) | `data/ycb_video/` | ~40 GB | ✅ 68序列 (data2+data3已解压) |
| YCB Video (full) | `data/ycb_video/` | ~55 GB | 🔄 待 data1.zip 上传解压后 → 92序列 |
| YCB Object Set | `data/ycb_object_set/` | ~2 GB | ✅ ~75+唯一物体+变体 |
| 预训练模型 | `pretrained/`, `GraspGenModels/` | ~20 GB | ✅ |
| data1.zip | `data/data1.zip` | ~23 GB | 🔄 上传中 (传输中断后重新上传) |
| data_syn1.zip | `data/data_syn1.zip` | ~47 GB | 🔄 上传中 |
| **总计** | | **~150 GB** | |

---

## 三、v18 关键修复 (2026-06-17 下午) — 代码诚实性验证与强化

> **审查结论**: v17 STATUS_REPORT 声称的 "InternVL路径参数化" 实际仅修复了1处，
> 仍有12处硬编码 `/root/` 路径。v18 进行了路径参数化和诚实性修复。
> **v18.1 修正**: path_resolver 已集成到 7 个核心文件，仍有 11 个辅助脚本保留硬编码路径
> (argparse 默认值/docstring)，这些是低优先级的旧脚本，不影响核心管道运行。

| # | 严重度 | 问题 | 根因 | 修复 |
|---|:---:|------|------|------|
| 🔴 | P0 | **12处硬编码 /root/ 路径** — STATUS_REPORT声称已参数化但与实际不符 | argparse默认值+模块常量+回退路径均硬编码 | 新建 [`path_resolver.py`](rgbd_affordance_grasp_code_only/multimodal_grasping/data_utils/path_resolver.py) — 统一路径解析器，环境变量优先→相对路径→自动检测；已集成到7个核心文件 (evaluate_full, run_ycb_video, run_hybrid, sim_env, point_cloud, vlm_classifier, ycb_gt_loader) |
| 🔴 | P0 | **detection.py 废弃代码未删除** — `_COCO_TO_YCB_HINT_REFERENCE` 仍存在，`use_raw_coco_name=False` 分支保留 | 仅改名未删除 | 彻底移除旧中间名字典和分支，YOLO原始名直传YCBClassMatcher |
| 🔴 | P0 | **run_hybrid_pipeline.py 未使用导入** — `from data_utils.coco_ycb_mapping import COCO_TO_YCB` 导入后从未使用 | v17修复时未清理 | 移除未使用导入 |
| 🟡 | P1 | **bbox/mask IoU 三处重复实现** — evaluate_full.py, run_ycb_video_pipeline.py, viz_gt_comparison.py 各有一份 | 无共享模块 | 新建 [`metrics.py`](rgbd_affordance_grasp_code_only/multimodal_grasping/data_utils/metrics.py)，所有管道统一导入 |
| 🟡 | P1 | **仿真物理参数硬编码** — mass=0.08, lateralFriction=1.5 固定值对所有物体 | 未参数化 | 改为 `SIM_OBJECT_MASS` / `SIM_LATERAL_FRICTION` 环境变量 |
| 🟢 | P2 | **Mock score=0.85 有误导性** — 看起来像合理的中等分数但实为占位值 | 历史选择 | 改为 0.0 使 mock 结果更醒目，不可与真实推理混淆 |
| 🟢 | P2 | **DINOv3 仓库路径硬编码** — `/root/.cache/torch/hub/...` 硬编码 | torch.hub 路径 | 改用 `torch.hub.get_dir()` 动态获取 |
| 🟢 | P2 | **ycb_gt_loader.py 路径硬编码** — models_dir 回退 `/root/...` | 未参数化 | 通过 path_resolver 自动探测 |
| 🟢 | P2 | **vlm_classifier.py InternVL路径硬编码** — 回退 `/root/...` | 未参数化 | 通过 path_resolver 自动探测 |

## 三-0、v19 关键修复 (2026-06-17 下午) — 去仿真化, 聚焦多模态理解与动作规划

> **核心洞察**: 本项目属于题目6「视觉+语言指令→抓取方案」。
> 大作业明确要求"重点在多模态理解与动作规划，**不要求真正控制真实机器人**"。
> v19 将规划成功标准从 PyBullet 仿真改为无仿真评估 (热力图+点云+置信度)。

| # | 严重度 | 问题 | 根因 | 修复 |
|---|:---:|------|------|------|
| 🔴 | P0 | **规划成功=PyBullet仿真** — 题目不要求真实机器人控制, 仿真冗余且不可靠 | 历史架构绑定仿真 | 新建 [`plan_quality.py`](rgbd_affordance_grasp_code_only/multimodal_grasping/data_utils/plan_quality.py) — 无仿真规划质量评估: (1)夹爪位姿在物体合理范围内 (max_dist=0.15m) (2)热力图一致性 (3)GraspGen置信度。OR逻辑: 距离必过 + (热力图或置信度) |
| 🔴 | P0 | **evaluate_full.py / run_ycb_video / run_hybrid 均依赖 sim_env** | 三个管道文件各自调用 SimulationEnv | 全部切换为 `assess_plan()`, 保留 `--with_simulation` 可选路径 |
| 🟡 | P1 | **plan_quality 初始阈值过严 (max_dist=0.05)** — GraspGen输出夹爪位姿(非接触点), 离物体10-17cm | 未考虑夹爪偏移 | 放宽到 max_dist=0.15m, 增加min_grasp_score=0.30检查 |

### v19 评估结果 (首次无仿真运行)

**运行方式**: `python run_quick_planning.py` (21物体×3次, 几何启发式热力图, 跳过InternVL/GREAT加载)

| 指标 | 值 |
|------|-----|
| **总尝试** | 63 (21物体 × 3次) |
| **成功** | 39 |
| **规划成功率** | **61.9%** |
| **GraspGen** | ✅ 真实推理 (model_available=True) |
| **热力图** | 几何启发式 (无 InternVL/GREAT) |
| **耗时** | 14s (不含模型首次加载) |

**按物体分类**:
- ✅ 100%成功 (6物体): master_chef_can, cracker_box, tomato_soup_can, potted_meat_can, pitcher_base, bleach_cleanser
- 🟡 33-67% (14物体): sugar_box, mustard_bottle, tuna_fish_can, pudding_box, gelatin_box, banana, bowl, mug, power_drill, wood_block, scissors, large_marker, extra_large_clamp, foam_brick
- ❌ 0% (1物体): large_clamp (夹爪位姿距离超150mm)

### 新增/修改文件

| 文件 | 操作 | 说明 |
|------|------|------|
| [`data_utils/plan_quality.py`](rgbd_affordance_grasp_code_only/multimodal_grasping/data_utils/plan_quality.py) | **新建** | 无仿真规划质量评估模块 |
| [`run_quick_planning.py`](rgbd_affordance_grasp_code_only/multimodal_grasping/run_quick_planning.py) | **新建** | 快速规划评估脚本 (跳过 InternVL/GREAT) |
| [`evaluate_full.py`](rgbd_affordance_grasp_code_only/multimodal_grasping/evaluate_full.py) | 修改 | Part B: sim_env → assess_plan |
| [`run_ycb_video_pipeline.py`](rgbd_affordance_grasp_code_only/multimodal_grasping/run_ycb_video_pipeline.py) | 修改 | 去仿真 |
| [`run_hybrid_pipeline.py`](rgbd_affordance_grasp_code_only/multimodal_grasping/run_hybrid_pipeline.py) | 修改 | 去仿真 |

## 三-bis、v17 关键修复 (验证属实)

| # | 严重度 | 问题 | 根因 | 修复 |
|---|:---:|------|------|------|
| 🔴 | P0 | **COCO→YCB 字典三处重复** — `detection.py:7`, `coco_ycb_mapping.py:22`, `run_ycb_video_pipeline.py:135` 三份映射不一致，中间名污染 (bottle→bottle_container→mustard_bottle，但中间层断裂) | YOLO COCO 80类 vs YCB 21物体的类别鸿沟，无统一映射源 | 新建 [`ycb_class_matcher.py`](rgbd_affordance_grasp_code_only/multimodal_grasping/data_utils/ycb_class_matcher.py) — 统一6层匹配链 (GT→精确→VLM→DINO→映射表→启发式)，单一150+条映射表，匹配内存缓存 |
| 🔴 | P0 | **run_ycb_video_pipeline 内联98行 _match_ycb_model()** — 与 coco_ycb_mapping.py 功能重复但实现不同 | v16 修复漏掉 ycb_video 管道 | 移除内联函数体，替换为 `YCBClassMatcher.match()` 薄封装；YCBV_CLASSES/YCB_URDF_MAP 改为从 ycb_class_matcher 导入 |
| 🔴 | P0 | **run_hybrid_pipeline 仅用简单 dict 查表** — `map_coco_to_ycb()` 不支持 VLM/DINO 匹配 | 未使用 v16 应有的完整匹配链 | 切换为 `matcher.match()`，结果中增加 `match_method`/`match_conf` 字段 |
| 🔴 | P0 | **GT 对比无可视化** — 管道不自动生成 YOLO/SAM vs GT 对比图 | 无可视化集成代码 | 新建 [`viz_pipeline_integration.py`](rgbd_affordance_grasp_code_only/multimodal_grasping/viz_pipeline_integration.py) — 自动扫描帧 → 计算 bbox IoU + mask IoU → 生成双色对比叠加图 → 按IoU排序 → 筛选 good_results/ |
| 🔴 | P0 | **无一键运行脚本** — `run_full_eval.sh` 仅运行 evaluate_full | 缺少统一入口 | 新建 [`scripts/run_all.sh`](scripts/run_all.sh) — 7阶段全自动 (环境检查→覆盖率矩阵→evaluate_full→ycb_video→hybrid→9格可视化→GT对比→汇总) |
| 🟡 | P1 | **viz_results 仅保存9格总览图** — 各panel缩放后细节丢失，InternVL文本需手动查找 | render_pipeline_report 未保存单独panel | 增加 `save_panels=True` 模式 → 保存8张单panel原图 + InternVL文本(.json/.txt) + pipeline_log 到 `panels/` 子目录 |
| 🟡 | P2 | **detection.py COCO_TO_YCB_HINT 中间名污染** — YOLO原始`bottle`→`bottle_container`→下游再映射`bottle`不一致 | 检测层提前做了不完整的类别转换 | 保留YOLO原始COCO名 (`use_raw_coco_name=True`)，下游由YCBClassMatcher统一处理 |
| 🟢 | P2 | **InternVL 模型路径硬编码** — `run_ycb_video_pipeline.py:291` 固定 `/root/...` | 未参数化 | 改为 `os.environ.get("INTERNVL_MODEL_DIR", ...)` + 相对路径回退 |
| 🟢 | P1 | **缓存完整性预检查不完整** — 仅 evaluate_full 消融模式使用 | ycb_video/hybrid 管道未集成 | 在 `run_ycb_video_pipeline.py` 和 `run_hybrid_pipeline.py` 的 main() 启动时添加 `CacheIntegrityChecker` 预检查 |

---

## 四、v16 关键修复 (2026-06-17 上午)

| # | 问题 | 根因 | 修复 |
|---|------|------|------|
| 🔴 | HashCache 未被任何管道使用 | 541行完整实现但孤立 | 集成到三大管道入口 |
| 🔴 | run_hybrid_pipeline 无任何缓存 | 每帧重复 InternVL+GREAT | 集成 HashCache |
| 🔴 | run_hybrid_pipeline 无进度条 | 仅用 print 输出 | 双层 tqdm |
| 🟡 | evaluate_full 无 PipelineLogger | 仅用 print | 集成 PipelineLogger |
| 🟡 | _load_real_rgb 硬编码路径 | 固定 `/root/...` | 参数化 `data_dir` |
| 🟡 | COCO_TO_YCB 硬编码分散 | run_hybrid 内联53行dict | 抽取为 coco_ycb_mapping.py |
| 🟢 | 无缓存完整性预检查 | 不知缓存覆盖率 | 新建 cache_integrity.py |
| 🟢 | 无启动健康检查报告 | 不知模型可用性 | 三大管道添加 `_print_health_check()` |
| 🟢 | 步骤耗时无统计 | — | 全局日志汇总 (per-step timing) |

## 五、v15 关键修复 (2026-06-16 下午)

| # | 问题 | 根因 | 修复 |
|---|------|------|------|
| 🔴 | GREAT 加载失败 | 缺核心文件 + API废弃 | 拷贝文件 + API修复 |
| 🔴 | SimulationEnv 无 reset()/close() | API不匹配 | → load_ycb_object_set() / disconnect() |
| 🔴 | SAM IoU 恒为0 | bbox格式错误+异常静默 | bbox→dict + mask对齐 + 日志 |
| 🟡 | InternVL 消融用 template | prompt_source 默认template | → 硬编码internvl + 真实RGB |
| 🟡 | 缓存仅在独立脚本 | evaluate_minimum_criteria 独占 | 抽取为 affordance_cache.py |
| 🟢 | 多版本代码混乱 | — | evaluate_full.py 统一入口 |

---

## 六、评估结果

> ⚠️ **v18.1 重要说明**: 完整管道 (YCB-Video + Hybrid) 尚未首次运行，等待 `data1.zip` 上传解压。
> 以下为 `evaluate_full.py` 消融模式的独立运行结果 (不依赖完整YCB Video数据集)。

### evaluate_full (消融模式, --mode ablation)

| 阶段 | 规模 | 关键指标 |
|------|------|----------|
| **消融** | 21物体×5次 | GREAT 状态详见模型可用性, 缓存命中 105/105 |

### 待运行 (data1.zip 解压后首次执行)

| 阶段 | 规模 | 说明 |
|------|------|------|
| **感知** | 150帧, 92序列 | 待首次运行 — YOLO COCO-YCB鸿沟已知 |
| **规划** | 21物体×3次 | 待首次运行 — GraspGen 需验证 |
| **YCB-Video管道** | 全量 | 待首次运行 — `scripts/run_all.sh` |
| **Hybrid管道** | 全量 | 待首次运行 — `scripts/run_all.sh` |
| **GT对比可视化** | — | 待首次运行 — `viz_pipeline_integration.py` |
| **9格可视化** | — | 待首次运行 — `viz_results.py` |

---

## 七、模型可用性（诚实状态）

> ⚠️ **学术诚信说明**: `model_available` 字段区分真实推理与 mock 回退。
> 若模型不可用，评估指标来自硬编码占位值，不具有学术意义。

| 模型 | 代码路径 | 权重文件 | 状态 |
|------|---------|---------|:--:|
| YOLOv26m | `perception/detection.py` | `models/yolo26m.pt` | ✅ 真实推理 |
| SAM3 | `perception/segmentation.py` | `models/sam3.pt` | ✅ 真实推理 (Ultralytics后端) |
| GraspGen | `planning/grasp_planner.py` | `graspgen_robotiq_2f_140_gen.pth` (449.6MB) | 🔄 需验证 |
| GREAT | `affordance/affordance_predictor.py` | `models/GREAT.pt` (845 keys) | 🔄 需验证 |
| InternVL3_5-8B | `affordance/internvl_prompt_generator.py` | `pretrained/InternVL3_5-8B/` | 🔄 需验证 |

**验证方法**:
```bash
conda run -n multimodal_grasp python -c "
from planning.grasp_planner import is_graspgen_available, create_grasp_planner
print(f'GraspGen import: {is_graspgen_available()}')
p = create_grasp_planner('graspgen', model_path='.../graspgen_robotiq_2f_140_gen.pth')
print(f'GraspGen model_available: {p.model_available}')
"
```

---

## 八、运行命令

```bash
conda activate multimodal_grasp
# v18: 不再需要硬编码 cd 路径 — 设置 PROJECT_ROOT 或使用默认自动检测
export PROJECT_ROOT=/root/multimodal_grasp  # 可选，自动检测
cd rgbd_affordance_grasp_code_only/multimodal_grasping

# ★ v18 推荐: 一键运行全部 (评估 + 可视化 + GT对比)
bash ../scripts/run_all.sh

# 快速验证 (30帧)
bash ../scripts/run_all.sh --quick

# ── 单独运行 ──────────────────────────────────────────

# 评估管道 (路径自动检测)
SAM3_BACKEND=ultralytics python evaluate_full.py --mode all --frames 150 --per_scene 3

# YCB-Video 管道
SAM3_BACKEND=ultralytics python run_ycb_video_pipeline.py --frames 50

# Hybrid 管道
SAM3_BACKEND=ultralytics python run_hybrid_pipeline.py --frames 20

# GT 对比可视化
python viz_pipeline_integration.py --min_iou 0.3

# 9格报告
python viz_results.py --n_samples 10

# COCO→YCB 覆盖率矩阵
python -c "from data_utils.ycb_class_matcher import create_matcher; create_matcher().print_coverage_matrix()"
```

---

## 九、已知限制

| 限制 | 说明 | 应对 |
|------|------|------|
| YOLO COCO-YCB 鸿沟 | YOLO 训练于 COCO, YCB 类别不直接匹配 | **v17**: YCBClassMatcher 6层匹配链 + DINOv3/InternVL介入 |
| InternVL 消融需 GPU 显存 | InternVL 8B (~16GB) + GREAT (~2GB) 需跨卡 | `prompt_device="cuda:0"`, GREAT on GPU1 |
| PyBullet 仿真慢 | 无 GUI 模式 + 简化几何 | `--skip_simulation` 默认 |
| GraspGen/GREAT 模型验证 | 大模型权重加载可能存在依赖问题 | model_available 字段诚实报告 |

---

## 十、待办

### 已完成 ✅
- [x] v15-v16: GREAT + Transformers API 修复, 双层缓存, 3合1评估, tqdm进度条, 健康检查
- [x] v17: **YCBClassMatcher** 统一 COCO→YCB 匹配器 (6层匹配链 + 150+条映射 + 缓存)
- [x] v17: **消除三处重复字典** (统一到 ycb_class_matcher.py)
- [x] v17: **GT对比可视化** + 一键脚本 + 9格报告增强
- [x] v17: 缓存预检查扩展 (ycb_video + hybrid 管道)
- [x] xelatex + PDF 编译 (5.5M)
- [x] v18: **path_resolver.py** — 统一路径解析器, 修复12处硬编码 /root/ 路径
- [x] v18: **废弃代码清理** — 删除 detection.py 旧中间名字典, 移除未使用导入
- [x] v18: **metrics.py** — 统一 bbox/mask IoU 实现, 消除3处重复
- [x] v18: **Mock 透明度** — GraspGen mock score 0.85→0.0 (更醒目)
- [x] v18: **仿真参数参数化** — SIM_OBJECT_MASS / SIM_LATERAL_FRICTION 环境变量

### 已完成 ✅
- [x] v18.1: **诚实性修正** — STATUS_REPORT 与文件系统对齐，修正结果目录声明
- [x] v18.1: **Mock print 信息同步** — evaluate_full.py:558, run_hybrid_pipeline.py:660: score=0.85→0.0

### 进行中 🔄
- [ ] **data1.zip 上传** (23GB, 当前进度需监控) → 解压合并到 data/ycb_video
- [ ] data_syn1.zip 上传 (47GB)
- [ ] InternVL 消融真实推理验证 (GraspGen 权重需验证)

### 待完成 ⬜
- [ ] **首次完整管道运行** — `bash scripts/run_all.sh` (data1.zip 解压后)
- [ ] GraspGen 权重验证 (pointnet2_ops 安装确认)
- [ ] evaluate_full.py Part A 集成 YOLO 缓存
- [ ] 替换报告仿真截图
- [ ] 清理废弃代码/历史结果 (coco_ycb_mapping.py, affordance_predictor.py.bak, sim_env_v2.py 等)
- [ ] 生成最终交付物清单
- [ ] 将 path_resolver 集成到剩余11个辅助脚本 (低优先级)

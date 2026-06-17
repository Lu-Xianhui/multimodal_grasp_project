# 多模态抓取规划系统 — v19

> **Multimodal Grasp Planning with Affordance Grounding**  
> 中山大学《多模态大模型原理与应用》2026春季 — 题目6  
> 重点: 多模态理解与动作规划 (不要求控制真实机器人)

---

## 概述

端到端多模态抓取规划流水线：输入 RGB-D 图像 + 自然语言指令，输出结构化抓取动作方案。

```
RGB-D + "pick up the mug"
  → YOLOv26m (物体检测)
  → SAM3 (实例分割)
  → PointCloud (2048点)
  → InternVL3_5-8B (多模态文本知识)
  → GREAT (可供性热力图)
  → GraspGen (抓取位姿规划)
  → plan_quality (无仿真质量评估)
```

**v19 核心更新**: 规划评估不再依赖 PyBullet 仿真，改用热力图一致性 + 模型置信度无仿真评估。详见 [`EVALUATION_REPORT.md`](EVALUATION_REPORT.md)。

---

## 项目结构

```
├── README.md                    # 本文件
├── EVALUATION_REPORT.md         # ★ 完整评估报告 (v19)
├── STATUS_REPORT.md             # ★ 项目状态报告
├── requirements.txt             # Python 依赖
├── demo.py                      # 端到端演示入口
│
├── run_quick_planning.py        # ★ 快速规划评估 (无仿真基线)
├── evaluate_full.py             # ★ 三合一完整评估 (感知+规划+消融)
├── run_ycb_video_pipeline.py    # YCB-Video 管道
├── run_hybrid_pipeline.py       # Hybrid 管道
│
├── perception/                  # ── 感知模块 ──
│   ├── detection.py             #   YOLOv26 物体检测
│   ├── segmentation.py          #   SAM3 实例分割 (Ultralytics/SAM3双后端)
│   ├── point_cloud.py           #   RGB-D → 点云提取
│   ├── dino_classifier.py       #   DINOv3 视觉分类
│   └── vlm_classifier.py        #   VLM 分类 (InternVL)
│
├── affordance/                  # ── 可供性推理模块 ──
│   ├── affordance_predictor.py  #   GREAT 模型封装 (template/InternVL双模式)
│   └── internvl_prompt_generator.py  # InternVL3.5 文本知识生成
│
├── planning/                    # ── 规划模块 ──
│   └── grasp_planner.py         #   GraspGen 抓取规划器
│
├── simulation/                  # ── 仿真模块 (可选) ──
│   └── sim_env.py               #   PyBullet 环境 (--with_simulation 显式启用)
│
├── data_utils/                  # ── 数据与评估工具 ──
│   ├── plan_quality.py          #   ★ 无仿真规划质量评估 (v19新增)
│   ├── path_resolver.py         #   统一路径解析器
│   ├── metrics.py               #   统一评估指标 (bbox/mask IoU)
│   ├── ycb_class_matcher.py     #   COCO→YCB 类别匹配器 (6层匹配链)
│   ├── ycb_gt_loader.py         #   YCB-Video GT 标注加载
│   ├── heuristic_heatmap.py     #   几何启发式热力图
│   ├── hash_cache.py            #   SHA256 内容寻址缓存
│   ├── affordance_cache.py      #   InternVL 双层缓存
│   └── cache_integrity.py       #   缓存完整性检查
│
├── viz_results.py               #   9格可视化报告
├── viz_pipeline_integration.py  #   GT对比可视化
├── viz_gt_comparison.py         #   GT vs Model 对比图
├── viz_action_annotation.py     #   动作标注可视化
├── pipeline_logger.py           #   统一流水线日志
│
├── GREAT_code/                  # GREAT 模型源码 (CVPR 2025)
│   ├── model/
│   │   ├── GREAT_CMAFM_V1_reshape.py  # 核心模型
│   │   ├── MHACoT.py                  # 多头部可供性思维链
│   │   └── pointnet2_utils.py         # PointNet++ 工具
│   ├── data_utils/               # PIADv2 数据集
│   └── config/                   # 训练/评估配置
│
├── pretrained/GraspGen-main/     # GraspGen 源代码
│   ├── grasp_gen/models/         #   模型定义
│   ├── pointnet2_ops/            #   PointNet2 算子
│   └── config/grippers/          #   夹爪配置
│
├── pretrained/sam3-main/         # SAM3 源码
│
├── assets/viz/                   # 可视化示例
│
├── scripts/
│   ├── run_all.sh                # ★ 一键运行全部
│   ├── run_full_eval.sh          # 一键评估+PDF编译
│   └── download_*.sh             # 数据下载脚本
│
└── data/scenes/                  # 场景配置
    ├── scene_configs.json
    └── instructions.json
```

---

## 快速开始

### 1. 环境准备

```bash
# 克隆仓库
git clone https://github.com/Lu-Xianhui/multimodal_grasp_project.git
cd multimodal_grasp_project

# 创建 conda 环境
conda create -n multimodal_grasp python=3.10 -y
conda activate multimodal_grasp
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130
pip install -r requirements.txt

# 编译 PointNet2 算子 (GraspGen 依赖)
cd pretrained/GraspGen-main/pointnet2_ops && pip install -e . && cd ../../..
```

### 2. 下载模型权重和数据

```bash
# 模型权重 (需自行准备, 约20GB)
#   - pretrained/InternVL3_5-8B/     # InternVL 8B (HuggingFace)
#   - models/yolo26m.pt              # YOLOv26 (Ultralytics)
#   - models/sam3.pt                 # SAM3
#   - models/GREAT.pt                # GREAT 权重
#   - GraspGenModels/checkpoints/    # GraspGen 权重 (robotiq_2f_140)

# 数据集
#   - data/ycb_video/                # YCB-Video (92序列, ~55GB)
#   - data/ycb_object_set/           # YCB Object Set (~2GB)
# 或运行下载脚本:
bash scripts/download_ycb.sh
```

### 3. 运行

```bash
# 设置环境变量 (可选, 自动检测)
export PROJECT_ROOT=/path/to/multimodal_grasp_project

# 快速规划评估 (无需 InternVL/GREAT, 14秒)
python run_quick_planning.py

# 完整评估 (感知+规划+消融)
SAM3_BACKEND=ultralytics python evaluate_full.py --mode all --frames 150 --per_scene 3

# 一键运行全部管道
bash scripts/run_all.sh
```

---

## 评估结果 (v19 基线)

| 指标 | 值 |
|------|-----|
| 规划成功率 | **61.9%** (39/63) |
| 物体数 × 尝试 | 21 × 3 |
| GraspGen | ✅ 真实推理 |
| 热力图 | 几何启发式 (无 InternVL/GREAT) |

详见 [`EVALUATION_REPORT.md`](EVALUATION_REPORT.md)。

---

## 技术栈

| 模块 | 模型 | 参数量 |
|------|------|--------|
| 物体检测 | YOLOv26m | ~25M |
| 实例分割 | SAM3 | ~60M |
| 多模态文本 | InternVL3_5-8B | ~8B |
| 可供性热力图 | GREAT (CVPR 2025) | ~50M |
| 抓取规划 | GraspGen (Diffusion) | ~50M |

---

## 硬件要求

- GPU: ≥24GB VRAM (推荐 2× RTX 3090/4090)
- 磁盘: ≥100GB (数据集 + 模型权重)
- Python: 3.10, CUDA 13.0+

---

## 运行命令速查

```bash
conda activate multimodal_grasp

# 快速基线 (无 InternVL/GREAT)
python run_quick_planning.py

# 完整评估
SAM3_BACKEND=ultralytics python evaluate_full.py --mode all

# YCB-Video 管道
SAM3_BACKEND=ultralytics python run_ycb_video_pipeline.py --frames 50

# Hybrid 管道
SAM3_BACKEND=ultralytics python run_hybrid_pipeline.py --frames 20

# 可视化
python viz_results.py --n_samples 10
python viz_pipeline_integration.py --min_iou 0.3

# COCO→YCB 覆盖率矩阵
python -c "from data_utils.ycb_class_matcher import create_matcher; create_matcher().print_coverage_matrix()"
```

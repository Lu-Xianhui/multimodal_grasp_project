# 多模态机械臂抓取规划系统

> **Multimodal Robotic Grasp Planning based on Affordance Grounding**
>
> 中山大学《多模态大模型原理与应用》课程大作业

## 概述

基于可供性预测（Affordance Grounding）的机械臂抓取规划系统，端到端 pipeline：RGB-D + 语言指令 → 抓取动作。

```
RGB-D + "pick up the mug"
  → YOLO26 → SAM3 → PointCloud(2048) → InternVL3.5 → GREAT → GraspGen → PyBullet
```

## 技术栈

| 模块 | 模型 | 文件 |
|------|------|------|
| 物体检测 | YOLO26s | `perception/detection.py` |
| 实例分割 | SAM 3 (官方后端) | `perception/segmentation.py` |
| 点云提取 | RGB-D → 2048点 | `perception/point_cloud.py` |
| 视觉特征 | DINOv3 (可选) | `perception/feature_extractor.py` |
| 多模态理解 | InternVL3.5-4B | `affordance/internvl_prompt_generator.py` |
| 可供性预测 | GREAT (CVPR 2025) | `affordance/affordance_predictor.py` |
| 抓取规划 | GraspGen | `planning/grasp_planner.py` |
| 仿真环境 | PyBullet (Panda/KUKA) | `simulation/sim_env.py` |

## 项目结构

```
multimodal_grasp_project/
├── README.md              # 本文件 — 项目总览与部署指南
│
├── demo.py                # 单条指令端到端演示入口
├── evaluate.py            # 批量消融实验 (A/B组对比)
├── requirements.txt       # Python 依赖清单
│
├── perception/            # ── 感知模块 ──
│   ├── detection.py       #   YOLO26 物体检测器
│   ├── segmentation.py    #   SAM3 实例分割 (官方+Ultralytics双后端)
│   ├── point_cloud.py     #   RGB-D → 点云提取与下采样
│   └── feature_extractor.py  # DINOv3 视觉特征提取 (可选)
│
├── affordance/            # ── 可供性预测模块 ──
│   ├── affordance_predictor.py      # GREAT 模型封装 (template/InternVL双模式)
│   └── internvl_prompt_generator.py # InternVL3.5 MHACoT 文本知识生成
│
├── planning/              # ── 抓取规划模块 ──
│   └── grasp_planner.py   # GraspGen + ContactGraspNet + ZMQ Server
│
├── simulation/            # ── 仿真模块 ──
│   └── sim_env.py         # PyBullet 环境 (Panda/KUKA机械臂 + YCB物体)
│
├── data/scenes/           # 50个场景配置 + 60条任务指令
│   ├── scene_configs.json #   物体位置/姿态定义
│   └── instructions.json  #   自然语言指令
│
├── ycb_objects/           # 11个YCB物体URDF模型 (真实尺寸)
│   ├── 003_cracker_box/   #   饼干盒 (box 0.16×0.07×0.05)
│   ├── 004_sugar_box/     #   糖盒 (box 0.07×0.07×0.07)
│   ├── 006_mustard_bottle/#   芥末瓶 (cylinder r0.03 h0.18)
│   ├── 009_gelatin_box/   #   明胶盒
│   ├── 010_potted_meat_can/# 肉罐头 (cylinder)
│   ├── 011_banana/        #   香蕉
│   ├── 019_pitcher_base/  #   水壶底座
│   ├── 021_bleach_cleanser/# 漂白剂瓶
│   ├── 024_bowl/          #   碗
│   ├── 025_mug/           #   杯子 (cylinder r0.035 h0.09)
│   └── 035_power_drill/   #   电钻 (box 0.18×0.06×0.06)
│
├── models/                # 模型权重 (由 assets.tar.gz 提供)
│   ├── sam3.pt            #   SAM 3.0 (3.3GB)
│   ├── GREAT.pt           #   GREAT (1.3GB)
│   ├── sam2_b.pt          #   SAM2 回退 (155MB)
│   ├── yolo26s.pt         #   YOLO26 small (20MB)
│   └── yolo26m.pt         #   YOLO26 medium (43MB)
│
├── GREAT_code/            # GREAT 模型源码 (CVPR 2025)
│   ├── model/GREAT_CMAFM_V1_reshape.py  # 核心模型定义
│   ├── model/MHACoT.py                  # 多头部可供性思维链
│   ├── data_utils/                      # PIADv2 数据集加载器
│   └── config/                          # 训练/评估配置
│
├── pretrained/            # 上游预训练模型源码
│   ├── sam3-main/         #   SAM3 官方代码 (含修复: sam3.train.data stub)
│   │   └── sam3/assets/   #     bpe_simple_vocab_16e6.txt.gz
│   └── GraspGen-main/     #   GraspGen 官方代码
│
└── scripts/               # 辅助脚本
    ├── generate_scenes.py                  # 场景生成器
    ├── generate_great_prompt_with_internvl.py  # InternVL 批量文本生成
    └── setup_datasets.sh                   # 数据集下载脚本
```

## 快速开始 (3步)

```bash
# 1. 获取代码和权重
git clone https://github.com/Lu-Xianhui/multimodal_grasp_project
cd multimodal_grasp_project
tar -xzf assets.tar.gz          # 权重→models/  数据集→Data/ + image_text/

# 2. 安装环境
conda create -n multimodal_grasp python=3.10 -y && conda activate multimodal_grasp
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130
pip install -r requirements.txt
pip install pycocotools ftfy iopath
conda env config vars set HF_ENDPOINT=https://hf-mirror.com  # 国内加速

# 3. 运行
python demo.py --rgb img.png --depth depth.png --instruction "pick up the mug" \
  --great_prompt_source internvl --device cuda --run_simulation

# 消融实验
python evaluate.py --device cuda --num_scenes 50 --output_dir ./eval_A      # 含GREAT
python evaluate.py --device cuda --num_scenes 50 --skip_affordance --output_dir ./eval_B  # 不含GREAT
```

## 消融实验设计

| 实验组 | 配置 | 目的 |
|--------|------|------|
| **A** | YOLO26 + SAM3 + **GREAT** + GraspGen | 验证可供性辅助效果 |
| **B** | YOLO26 + SAM3 + GraspGen | 端到端基线 |

## 硬件要求
- GPU: ≥24GB VRAM (推荐 2× RTX 3090)
- CUDA: 13.0+
- 磁盘: ≥50GB

## 已知修复
1. **SAM3 官方后端**: 创建 `sam3.train.data` stub + 安装 pycocotools/ftfy
2. **bpe_simple_vocab**: 从 OpenAI 下载到 `sam3/assets/`
3. **HuggingFace**: 使用 `hf-mirror.com` 镜像

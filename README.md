# NeuroDALEC: Differentiable and Interpretable Carbon Cycle Modeling
---
**NeuroDALEC** is an interpretable framework that embeds the **DALEC carbon-cycle model** into a neural network, enabling differentiable and mass-conserving modeling of ecosystem carbon dynamics. By combining learnable ecological parameters with physical state transition constraints, NeuroDALEC achieves superior accuracy and efficiency while preserving full interpretability of carbon pools and fluxes. The model has been deployed in a real-time carbon assimilation system to support daily carbon forecasting and decision-making, contributing to **UN SDGs 13 (Climate Action) and 15 (Life on Land)**.
![alt text](./fig/547380096953276878.png)
## 🌱 Key Features
**Differentiable DALEC-ACM Physical Layer**
We design the carbon pool and flux equations as a differentiable dynamic layer, embedding it into the time-series backbone network while ensuring carbon mass conservation. This significantly enhances model accuracy and efficiency.

**Ecology-Aware Parameter Learning**
Key ecological parameters are learned end-to-end under biologically meaningful bounds.

**Process-Aware Grouped Optimization**
Ecological parameters are grouped by timescale (fast/slow processes) with tailored learning rates to ensure stability and interpretability.

**Physical Consistency Regularization**
A stepwise physical consistency loss enforces alignment between neural predictions and DALEC state transitions.


**Multiple Backbone Support**
Compatible with TimeXer, iTransformer, and PatchTST, and can be easily migrated to other time-series models.

**Full Carbon Cycle Outputs**
Predicts not only NEP, but also:

- GPP / NPP / respiration

- Five carbon pools (leaf, wood, root, litter, soil)

- Internal fluxes and turnover dynamics

![alt text](./fig/tree.png)
---
## 📁 Project Structure
TimeXer/
├── .gitignore
├── README.md
├── requirements.txt
├── run.py
├── DALEC/ # DALEC相关代码
├── data_provider/ # 数据加载与处理模块
├── dataset/ # 数据集文件夹
├── exp/ # 实验相关代码
├── layers/ # 模型层定义
├── models/ # 模型实现
├── scripts/ # 实验脚本
│ └── dalecpinn/
│ ├── baseline.sh # Baseline实验脚本
│ ├── NeuroDALEC.sh # NeuroDALEC实验脚本
├── utils/ # 工具函数

---

## ⚙️ Environment Setup
**Requirements**

- Python ≥ 3.8

- PyTorch ≥ 1.12

- CUDA (recommended for training)

**Installation**
```
pip install -r requirements.txt
```

## 🚀 Usage
1. Run Baseline Models

This runs pure data-driven models (e.g., TimeXer, iTransformer) without physical constraints.
```
bash scripts/dalecpinn/baseline.sh
```
2. Run NeuroDALEC

This runs the full NeuroDALEC framework, including:
```

bash scripts/dalecpinn/NeuroDALEC.sh
```
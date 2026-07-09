# DCHL Code Wiki

> **项目名称**：Disentangled Contrastive Hypergraph Learning for Next POI Recommendation (DCHL)
> **来源**：SIGIR 2024 full paper (oral presentation)
> **作者**：Yantong Lai 等
> **语言/框架**：Python / PyTorch
> **许可证**：MIT License

本 Wiki 对 DCHL 仓库进行结构化梳理，涵盖整体架构、模块职责、关键类与函数、依赖关系以及运行方式。

---

## 目录

1. [项目概述](#1-项目概述)
2. [整体架构](#2-整体架构)
3. [目录结构](#3-目录结构)
4. [模块职责详解](#4-模块职责详解)
   - 4.1 [model.py — 模型定义](#41-modelpy--模型定义)
   - 4.2 [dataset.py — 数据加载与图构建](#42-datasetpy--数据加载与图构建)
   - 4.3 [utils.py — 工具函数](#43-utilspy--工具函数)
   - 4.4 [metrics.py — 评估指标](#44-metricspy--评估指标)
   - 4.5 [run.py — 训练入口](#45-runpy--训练入口)
   - 4.6 [inference.py — 推理入口](#46-inferencepy--推理入口)
5. [关键数据结构](#5-关键数据结构)
6. [依赖关系](#6-依赖关系)
7. [运行方式](#7-运行方式)
8. [附录：核心概念说明](#8-附录核心概念说明)

---

## 1. 项目概述

DCHL 是一个用于 **下一个 POI（Point-of-Interest）推荐** 的深度学习框架。给定用户的历史签到轨迹，模型预测用户下一个可能访问的地点。

论文针对已有方法的两点不足提出改进：
- 用户偏好在多维度上多样且动态变化，传统方法学到的表征是 **纠缠（entangled）** 的。
- 不同维度之间的 **协作关联（cooperative associations）** 未被充分建模。

DCHL 通过 **多视图解耦超图学习 + 跨视图对比学习** 解决上述问题，在 NYC、TKY 等真实数据集上达到 SOTA。

---

## 2. 整体架构

DCHL 模型由三个解耦的视图分支 + 自门控 + 自适应融合 + 对比学习构成，整体数据流如下：

```
                         POI Embedding (self-gating 拆分为 3 路)
                  ┌──────────────────────┬────────────────────────┐
            geo_gate_pois_embs      seq_gate_pois_embs       col_gate_pois_embs
                  │                      │                        │
                  ▼                      ▼                        ▼
        ┌──────────────────┐  ┌────────────────────┐   ┌──────────────────────┐
        │ GeoConvNetwork   │  │DirectedHyperConv   │   │MultiViewHyperConv    │
        │ (地理视图 GCN)    │  │Network (转移视图)  │   │Network (协作视图)     │
        │ poi_geo_graph    │  │ HG_poi_src/tar     │   │ HG_up / HG_pu        │
        └────────┬─────────┘  └─────────┬──────────┘   └──────────┬───────────┘
                 │                      │                         │
            geo_pois_embs        trans_pois_embs            hg_pois_embs
                 │                      │                         │
                 └─────────► 跨视图对比学习 (POI & User) ◄─────────┘
                                          │
                            loss_cl_poi / loss_cl_user
                 │                      │                         │
                 ▼                      ▼                         ▼
        geo_batch_users_embs   trans_batch_users_embs     hg_batch_users_embs
                 │                      │                         │
                 └──────► 自适应门控融合 (user) ◄──────────────────┘
                                          │
                            fusion_batch_users_embs
                                          │
        fusion_pois_embs = norm_hg + norm_geo + norm_trans (POI 直接相加)
                                          │
                          prediction = users_embs @ pois_embs.T
                                          │
                          loss = CE(prediction, label) + λ_cl * (cl_poi + cl_user)
```

**三大视图说明：**

| 视图 | 网络组件 | 输入图结构 | 建模目标 |
|------|----------|-----------|----------|
| 协作视图 (Collaborative) | `MultiViewHyperConvNetwork` | POI-User 二部超图 `HG_up`/`HG_pu` | 用户-POI 协同关系 |
| 地理视图 (Geographical) | `GeoConvNetwork` | POI-POI 地理邻接图 `poi_geo_graph` | POI 间地理邻近性 |
| 转移视图 (Transitional) | `DirectedHyperConvNetwork` | POI-POI 有向超图 `HG_poi_src`/`HG_poi_tar` | 轨迹中 POI 间的转移关系 |

每个视图均使用 **残差连接 + 多层平均聚合** 缓解过平滑问题。三视图输出经对比学习对齐，再通过门控网络自适应融合成最终用户表征；POI 表征则直接相加。

---

## 3. 目录结构

```
DCHL/
├── datasets/                          # 数据集
│   ├── NYC/
│   │   ├── NYC_pois_coos_poi_zero.pkl # POI 坐标字典 {poiID: (lat, lon)}
│   │   ├── train_poi_zero.txt         # 训练集 [sessions_dict, labels_dict]
│   │   └── test_poi_zero.txt          # 测试集
│   └── TKY/
│       ├── TKY_pois_coos_poi_zero.pkl
│       ├── train_poi_zero.txt
│       └── test_poi_zero.txt
├── img/
│   └── DCHL.png                       # 模型结构图
├── model.py                           # DCHL 模型及各卷积层定义
├── dataset.py                         # Dataset 类、collate_fn
├── utils.py                           # 图构建、距离计算、序列处理等工具
├── metrics.py                         # Recall@K / NDCG@K 等评估指标
├── run.py                             # 训练 + 验证主入口
├── inference.py                       # 加载已保存模型进行推理
├── README.md
└── LICENSE
```

---

## 4. 模块职责详解

### 4.1 model.py — 模型定义

定义了 DCHL 的全部网络组件。所有类继承自 `torch.nn.Module`。

#### `MultiViewHyperConvLayer`（单层多视图超图卷积）
- **职责**：执行一次"节点→超边→节点"的两阶段超图卷积消息传递。
- **`forward(pois_embs, pad_all_train_sessions, HG_up, HG_pu)`**
  - `msg_poi_agg = sparse.mm(HG_up, pois_embs)`：POI 聚合到用户（超边）。
  - `propag_pois_embs = sparse.mm(HG_pu, msg_poi_agg)`：再从用户传播回 POI。
- 注：构造函数中 `fc_fusion`、`dropout` 已定义但当前 forward 未使用。

#### `DirectedHyperConvLayer`（单层有向超图卷积）
- **职责**：在 POI-POI 有向超图上做消息传递，建模转移方向。
- **`forward(pois_embs, HG_poi_src, HG_poi_tar)`**：
  - `msg_tar = sparse.mm(HG_poi_tar, pois_embs)`：源→目标聚合。
  - `msg_src = sparse.mm(HG_poi_src, msg_tar)`：目标→源回传。

#### `MultiViewHyperConvNetwork`（协作视图网络）
- **职责**：堆叠 `num_mv_layers` 层 `MultiViewHyperConvLayer`，每层加残差连接与 dropout，最后对多层输出取均值（缓解过平滑）。
- **`forward(pois_embs, pad_all_train_sessions, HG_up, HG_pu)`** → `[L, d]`

#### `DirectedHyperConvNetwork`（转移视图网络）
- **职责**：堆叠 `num_di_layers` 层 `DirectedHyperConvLayer`，结构同上。
- **`forward(pois_embs, HG_poi_src, HG_poi_tar)`** → `[L, d]`

#### `GeoConvNetwork`（地理视图网络）
- **职责**：在归一化地理邻接图上做 GCN 风格传播，同样残差 + 多层均值。
- **`forward(pois_embs, geo_graph)`** → `[L, d]`

#### `DCHL`（主模型）
- **构造参数**：`num_users, num_pois, args, device`
- **关键成员**：
  - `user_embedding`, `poi_embedding`：用户/POI 嵌入表（Xavier 初始化；POI 表多一行作为 padding）。
  - 三个视图网络：`mv_hconv_network`、`geo_conv_network`、`di_hconv_network`。
  - **自门控参数**：`w_gate_geo/seq/col` + `b_gate_*`，将同一 POI 嵌入拆成三路视图专属输入。
  - **自适应融合门控**：`hyper_gate/gcn_gate/trans_gate`（针对用户表征），`user_hyper_gate/user_gcn_gate`（定义但未在 forward 中使用）。
  - 时序增强组件：`pos_embeddings`, `w_1`, `w_2`, `glu1`, `glu2`（已定义，当前 forward 未启用）。
- **关键方法**：
  - `row_shuffle(embedding)`（静态）：行级打乱，用于对比学习负样本（已定义，当前未调用）。
  - `cal_loss_infonce(emb1, emb2)`：InfoNCE 损失，`pos / sum(neg)`，温度 `ssl_temp`。
  - `cal_loss_cl_pois(hg, geo, trans)`：三视图 POI 表征两两对比损失之和（先 L2 归一化）。
  - `cal_loss_cl_users(hg, geo, trans)`：三视图用户表征两两对比损失之和。
- **`forward(dataset, batch)`**：完整前向流程
  1. 对 POI 嵌入做自门控，得到三路输入。
  2. 三个视图网络分别前向，得到 `hg_pois_embs`、`geo_pois_embs`、`trans_pois_embs`。
  3. 用 `HG_up` 把 POI 表征聚合为用户级表征（结构感知）。
  4. 计算 POI 与用户两套跨视图对比损失。
  5. 各视图 L2 归一化。
  6. 用户表征通过三个 sigmoid 门控自适应加权融合；POI 表征直接相加。
  7. `prediction = fusion_users @ fusion_pois.T`。
  8. 返回 `(prediction, loss_cl_user, loss_cl_poi)`。

---

### 4.2 dataset.py — 数据加载与图构建

#### `POIDataset(Dataset)`
- **职责**：核心数据集类。加载训练/测试数据，并预计算模型所需的全部图结构。
- **构造过程**：
  1. 加载 `[sessions_dict, labels_dict]` 与 POI 坐标字典。
  2. `get_user_complete_traj` / `get_user_reverse_traj`：拼接用户完整轨迹及反向轨迹。
  3. `gen_poi_geo_adj` + `normalized_adj` + `transform_csr_matrix_to_tensor`：构建归一化地理图 `poi_geo_graph`。
  4. `gen_sparse_H_user` → `csr_matrix_drop_edge` → `get_hyper_deg` → 归一化得 `HG_pu`（POI-User）与 `HG_up`（User-POI）。
  5. `get_all_users_seqs` + `pad_sequence`：得到 `pad_all_train_sessions`（`[U, MAX_SEQ_LEN]`）。
  6. `gen_sparse_directed_H_poi` 等步骤构建有向 POI 超图 `HG_poi_src` / `HG_poi_tar`。
- **`__getitem__(user_idx)`**：返回包含 `user_idx / user_seq / user_rev_seq / user_seq_len / user_seq_mask / label` 的字典（已移至 device）。

#### `POIPartialDataset(Dataset)`
- **职责**：基于已有 `full_dataset` 与用户索引子集构造部分数据集，用于推理时只评测活跃用户。

#### `POISessionDataset(Dataset)`
- **职责**：以"会话"为单位的变体数据集（按 session 而非 user 迭代）。同时构建 `HG_col`（POI-Session 协作超图）。当前主流程未使用，保留供实验扩展。

#### `collate_fn_4sq(batch, padding_value=3835)`
- **职责**：DataLoader 的 collate 函数。对 batch 内变长 `user_seq` / `user_rev_seq` / `user_seq_mask` 做 `pad_sequence`，对 `user_idx` / `user_seq_len` / `label` 做 `torch.stack`，返回统一字典。
- **注意**：默认 `padding_value=3835` 对应 NYC 的 POI 数；TKY 需在调用处显式传入（`run.py` 中已用 `lambda` 覆盖）。

---

### 4.3 utils.py — 工具函数

无类，全部为函数。按功能分组：

**序列处理**
- `get_unique_seq` / `get_unique_seqs_for_sessions`：去重 POI。
- `get_seqs_for_sessions` / `process_users_seqs` / `reverse_users_seqs` / `gen_users_seqs_masks`：序列截断、padding、反转、掩码生成。
- `get_user_complete_traj` / `get_user_reverse_traj`：拼接/反转用户完整轨迹。
- `get_all_sessions` / `get_all_users_seqs`：将字典转为 tensor 列表。
- `get_num_sessions`：统计 session 总数。

**距离计算**
- `haversine_distance(lon1, lat1, lon2, lat2)`：球面 Haversine 距离（km）。
- `euclidean_distance`：欧氏距离。
- `gen_geo_seqs_adjs_dict`：基于距离阈值与高斯衰减生成序列内地理邻接字典（实验性，主流程未直接使用）。

**图/矩阵构建**
- `gen_poi_geo_adj(num_pois, pois_coos_dict, distance_threshold)`：POI-POI 地理邻接（csr_matrix），距离 ≤ 阈值则连边。
- `gen_sparse_H` / `gen_sparse_H_pois_session` / `gen_sparse_H_user`：生成各类超图关联矩阵。
- `gen_sparse_directed_H_poi(users_trajs_dict, num_pois)`：有向 POI-POI 超图，轨迹中先访问→后访问的 POI 对置 1。
- `gen_sparse_interaction_matrix` / `create_user_poi_adj`：User-POI 交互矩阵。
- `get_hyper_deg(incidence_matrix)`：超图节点度矩阵的逆（行和取倒数）。
- `gen_HG_from_sparse_H(H, conv)`：由关联矩阵生成完整归一化超图（支持 sym/asym）。
- `normalized_adj(adj, is_symmetric)`：GCN 风格邻接矩阵归一化（对称/非对称）。
- `normalized_adj_tensor` / `gen_local_graph`：tensor 版归一化与加自环。

**稀疏矩阵 ↔ tensor**
- `transform_csr_matrix_to_tensor(csr_matrix)`：csr → `torch.sparse.FloatTensor`。
- `sparse_adj_tensor_drop_edge` / `csr_matrix_drop_edge`：按 `keep_rate` 随机丢边（数据增强/正则化）。

**IO**
- `save_list_with_pkl` / `load_list_with_pkl` / `save_dict_to_pkl` / `load_dict_from_pkl`：pickle 读写。

**其他**
- `get_poi_session_freq`：POI 在各 session 中的频次矩阵。

---

### 4.4 metrics.py — 评估指标

面向"下一个 POI"推荐（每个样本只有一个正样本）。

- `hit_k(y_pred, y_true, k)`：top-k 命中（0/1）。
- `ndcg_k(y_pred, y_true, k)`：top-k NDCG（命中位置 r 取 `1/log2(1+r)`，未命中为 0）。
- `mAP_metric(y_true_seq, y_pred_seq, k)`：mAP（按 next-POI 定义，1/(rank+1)）。
- `MRR_metric(y_true_seq, y_pred_seq)`：MRR。
- `batch_performance(batch_y_pred, batch_y_true, k)`：对 batch 逐样本计算 Recall@k 与 NDCG@k 并求均值，返回 `(recall, ndcg)`。

> 主流程（`run.py` / `inference.py`）实际使用 `batch_performance` 计算 Recall@{1,5,10,20} 与 NDCG@{1,5,10,20}。

---

### 4.5 run.py — 训练入口

脚本式入口，模块顶层即执行参数解析、设备/日志/目录配置，`main()` 完成训练与验证。

**主要流程**：
1. **参数解析**（`argparse`）：数据集、训练超参、网络层数、对比学习权重、丢边率、保存目录等。
2. **环境设置**：固定随机种子（`random/np/torch`）、选择设备、按时间戳创建 `logs/<timestamp>/` 输出目录、配置 logging（同时输出到文件与控制台）、将 `args` 写入 `<dataset>_args.yaml`。
3. **数据集常量**：
   - NYC：`NUM_USERS=834`, `NUM_POIS=3835`
   - TKY：`NUM_USERS=2173`, `NUM_POIS=7038`
   - `PADDING_IDX = NUM_POIS`
4. **加载 `POIDataset`（train + test）** 并构造 `DataLoader`（使用 `collate_fn_4sq` 并传入正确 padding）。
5. **构建模型** `DCHL(NUM_USERS, NUM_POIS, args, device)`，Adam 优化器 + L2 `weight_decay`，`CrossEntropyLoss`，`ReduceLROnPlateau` 学习率调度。
6. **训练循环**（`num_epochs`）：
   - 每个 batch：`optimizer.zero_grad()` → `model(dataset, batch)` → 计算 `loss = loss_rec + λ_cl*(cl_poi+cl_user)` → 反向 + 更新。
   - 同时在训练集上统计 Recall@K / NDCG@K。
   - 每个 epoch 末在测试集评估。
   - 以 `test Recall@5` 为模型选择标准：超过历史最佳则 `torch.save(model.state_dict(), <dataset>.pt)`。
   - 维护 `final_results` 取各指标历史最大值。
7. **输出最终结果**。

**关键超参（默认值）**：`emb_dim=128`, `lr=1e-3`, `decay=5e-4`, `dropout=0.3`, `batch_size=200`, `num_epochs=30`, `lambda_cl=0.1`, `temperature=0.1`, `num_mv/geo/di_layers=3`, `distance_threshold=2.5`, `keep_rate=1`, `keep_rate_poi=1`。

---

### 4.6 inference.py — 推理入口

结构与 `run.py` 类似，但只做测试。

**差异点**：
- 仅加载测试集 `POIDataset`。
- 读取 `datasets/<dataset>/active_user_dict.pkl`，用 `POIPartialDataset` 只评测活跃用户。
- 从 `logs/<saved_model_path>/<dataset>.pt` 加载模型权重（`--saved_model_path` 指定目录名）。
- 不计算/反传损失，仅前向 + 评估指标。
- 评测指标同 `run.py`。

> 注：`active_user_dict.pkl` 未在仓库 datasets 目录中提供，推理脚本需自备该文件方可直接运行。

---

## 5. 关键数据结构

### 5.1 数据文件格式

**`train_poi_zero.txt` / `test_poi_zero.txt`**（pickle，`load_list_with_pkl` 读取为长度 2 的 list）：
- `data[0]` = `sessions_dict`：`{userID: [[poiID, ...], ...]}`，poiID 从 0 开始。
- `data[1]` = `labels_dict`：`{userID: next_poiID}`。

**`<DATASET>_pois_coos_poi_zero.pkl`**（pickle，`load_dict_from_pkl`）：
- `{poiID: (lat, lon)}`。

### 5.2 模型输入 batch（`collate_fn_4sq` 输出）

| 字段 | 形状 | 说明 |
|------|------|------|
| `user_idx` | `[BS]` | 用户索引 |
| `user_seq` | `[BS, L]` | padding 后的轨迹 |
| `user_rev_seq` | `[BS, L]` | 反向轨迹 |
| `user_seq_len` | `[BS]` | 实际长度 |
| `user_seq_mask` | `[BS, L]` | 1=有效，0=padding |
| `label` | `[BS]` | 目标下一个 POI |

### 5.3 图结构（`POIDataset` 预计算，均为 `torch.sparse.FloatTensor`，已 `.to(device)`）

| 名称 | 形状 | 含义 |
|------|------|------|
| `poi_geo_graph` | `[L, L]` | 归一化 POI 地理邻接图 |
| `HG_pu` | `[L, U]` | 归一化 POI→User 超图 |
| `HG_up` | `[U, L]` | 归一化 User→POI 超图（=HG_pu.T） |
| `HG_poi_src` | `[L, L]` | 归一化有向超图（源→目标） |
| `HG_poi_tar` | `[L, L]` | = HG_poi_src.T |
| `pad_all_train_sessions` | `[U, MAX_SEQ_LEN]` | 所有用户轨迹 padding 后矩阵 |

其中 `L = num_pois`，`U = num_users`。

---

## 6. 依赖关系

### 6.1 模块间依赖

```
run.py ──► dataset.py ──► utils.py
   │           │
   ├──────────►│
   ├──────────►model.py
   └──────────►metrics.py

inference.py ──► dataset.py ──► utils.py
      │              │
      ├─────────────►│
      ├─────────────►model.py
      └─────────────►metrics.py
```

- `run.py` 与 `inference.py` 是两个独立入口，均通过 `from X import *` 引入 `dataset`、`model`、`utils`、`metrics`。
- `model.py` 仅依赖 `torch`，不直接依赖 `dataset`/`utils`（运行时通过 `dataset` 对象访问图结构）。
- `dataset.py` 依赖 `utils`（图构建）和 `torch.utils.data`。
- `metrics.py` 仅依赖 `numpy` 与 tensor 接口。

### 6.2 第三方库依赖

| 库 | 用途 |
|----|------|
| `torch` / `torch.nn` / `torch.nn.functional` | 模型、自动求导、稀疏张量 |
| `torch.optim` | Adam 优化器、学习率调度 |
| `torch.utils.data` | `Dataset` / `DataLoader` |
| `torch.nn.utils.rnn.pad_sequence` | 变长序列 padding |
| `numpy` | 矩阵与统计运算 |
| `scipy.sparse` | 稀疏矩阵（csr/coo/dok）构建与归一化 |
| `pickle` | 数据序列化 |
| `argparse` | 命令行参数 |
| `yaml` | 配置导出 |
| `logging` | 日志 |
| `math` | 三角函数（Haversine） |

> 仓库未提供 `requirements.txt`，建议环境：Python 3.8+、PyTorch 1.x/2.x（带 CUDA）、scipy、numpy、pyyaml。

---

## 7. 运行方式

### 7.1 训练

```bash
python3 run.py --dataset NYC
python3 run.py --dataset TKY
```

常用可调参数（见 `run.py` argparse）：

| 参数 | 默认 | 说明 |
|------|------|------|
| `--dataset` | NYC | NYC / TKY |
| `--seed` | 2023 | 随机种子 |
| `--num_epochs` | 30 | 训练轮数 |
| `--batch_size` | 200 | 批大小 |
| `--emb_dim` | 128 | 嵌入维度 |
| `--lr` | 1e-3 | 学习率 |
| `--decay` | 5e-4 | L2 weight decay |
| `--dropout` | 0.3 | dropout |
| `--lambda_cl` | 0.1 | 对比损失权重 |
| `--temperature` | 0.1 | 对比学习温度 |
| `--num_mv_layers` | 3 | 协作视图层数 |
| `--num_geo_layers` | 3 | 地理视图层数 |
| `--num_di_layers` | 3 | 转移视图层数 |
| `--distance_threshold` | 2.5 | 地理邻接距离阈值(km) |
| `--keep_rate` | 1 | POI-User 超图保边率 |
| `--keep_rate_poi` | 1 | POI-POI 有向超图保边率 |
| `--deviceID` | 0 | GPU 编号 |
| `--save_dir` | logs | 输出根目录 |

**输出**：
- `logs/<timestamp>/log_training.txt`：训练/测试日志。
- `logs/<timestamp>/<dataset>_args.yaml`：本次运行参数。
- `logs/<timestamp>/<dataset>.pt`：在测试 Recall@5 最优时保存的模型权重。

### 7.2 推理

```bash
python3 inference.py --dataset NYC --saved_model_path <timestamp_dir_name>
```

- `--saved_model_path` 指向 `logs/` 下的某个时间戳目录（需含 `<dataset>.pt`）。
- 推理还需 `datasets/<dataset>/active_user_dict.pkl`（仓库未提供，需自行生成）。

### 7.3 复现要点

- 数据集 POI ID 从 0 开始（`_poi_zero` 后缀），`PADDING_IDX = NUM_POIS` 占用嵌入表最后一行。
- 评估指标：Recall@{1,5,10,20}、NDCG@{1,5,10,20}，按 batch 计算后取均值，最终结果取各 epoch 历史最大值。
- 模型选择标准：测试集 Recall@5 最高时保存 checkpoint。
- 若无 GPU，脚本会自动回退到 CPU（`torch.cuda.is_available()` 判断）。

---

## 8. 附录：核心概念说明

- **超图（Hypergraph）**：一条超边可连接任意数量节点。本项目中"用户"或"会话"作为超边，连接其访问过的所有 POI。
- **超图卷积**：两阶段消息传递——节点聚合到超边，再从超边传播回节点。本项目用稀疏矩阵乘法实现：`HG_up @ emb`（节点→超边），`HG_pu @ msg`（超边→节点）。
- **解耦（Disentangle）**：通过自门控将同一 POI 嵌入拆为协作/地理/转移三路专属表征，分别送入对应视图网络，使各视图学到不同语义子空间。
- **跨视图对比学习（Cross-view Contrastive Learning）**：以 InfoNCE 拉近同一 POI/用户在不同视图下的表征，推远与其他节点的表征，增强自判别性与表征一致性。
- **自适应融合（Adaptive Fusion）**：用 per-embedding 的 sigmoid 门控为三视图用户表征分配动态权重后加权求和；POI 表征则直接相加。
- **残差 + 多层均值**：每个视图网络在每层加入残差，并对各层（含输入）输出取均值，缓解超图卷积的过平滑问题。

---

## 引用

```bibtex
@inproceedings{lai2024disentangled,
  title={Disentangled Contrastive Hypergraph Learning for Next POI Recommendation},
  author={Lai, Yantong and Su, Yijun and Wei, Lingwei and He, Tianqi and Wang, Haitao and Chen, Gaode and Zha, Daren and Liu, Qiang and Wang, Xingxing},
  booktitle={Proceedings of the 47th International ACM SIGIR Conference on Research and Development in Information Retrieval},
  pages={1452--1462},
  year={2024}
}
```

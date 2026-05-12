# ATL SafeFlow
### A Graph-Based Benchmark for Severe-Crash Hotspot Prediction
*Rethinking Deep Learning Baselines for Road-Safety Analytics in Metro Atlanta*

---

## Overview

ATL SafeFlow is a reproducible machine learning benchmark that predicts which road segments in metro Atlanta are most likely to host a fatal traffic crash. It is built on the 11-county Atlanta Regional Commission (ARC) road network and compares five Graph Neural Network (GNN) variants against two gradient-boosted tree (XGBoost) variants on an extremely imbalanced binary classification task.

The project's central finding: **a well-engineered tabular model with explicit graph-neighborhood features outperforms every GNN configuration tested**, achieving PR-AUC 0.694 vs 0.653 for the strongest Graph Attention Network, with three-fold lower seed variance and no GPU required for inference.

---

## Project Structure

```
ATL_SafeFlow/
├── ATLSafeFlow01.ipynb       # Data pipeline — road graph + crash spatial join
├── ATLSafeFlow02.ipynb       # Baseline GCN model
├── ATLSafeFlow03.ipynb       # Improved GAT + Focal Loss model
├── ATLSafeFlow04.ipynb       # Full feature engineering + 6-config ablation grid
├── ATLSafeFlow05.ipynb       # XGBoost-Graph baseline + final figures
│
├── processed/                # Cached artifacts saved to Google Drive
│   ├── atl_graph_arc11.pkl           # OSMnx road graph (11 counties)
│   ├── arc_crashes.parquet           # Filtered crash records (112,855)
│   ├── crashes_edge_joined.parquet   # Crashes snapped to road edges
│   ├── edge_labels.parquet           # Per-edge crash counts + severity label
│   ├── edges_full.parquet            # Master edge table with geometry + labels
│   ├── edge_centrality.parquet       # PageRank, betweenness, clustering coefficients
│   ├── master_features.parquet       # All 24 features per segment (438,994 rows)
│   ├── pyg_data.pt                   # PyTorch Geometric Data object (10 basic features)
│   ├── best_gcn_baseline.pt          # Saved GCN model weights
│   ├── best_gat_improved.pt          # Saved GAT model weights
│   ├── baseline_metrics.json         # GCN test-set metrics
│   ├── improved_metrics.json         # GAT+Focal test-set metrics
│   ├── ablation_results.parquet      # All 18 GNN training run results
│   ├── xgboost_results.parquet       # XGBoost training run results
│   └── model_comparison.csv          # Final ranked comparison of all 7 models
│
└── figures/                  # All plots and maps saved to Google Drive
    ├── 01_road_graph.png
    ├── 02_crash_heatmap.html
    ├── 03_severity_imbalance.png
    ├── 04_severe_hotspots.png
    ├── 05_training_dashboard.png
    ├── 06_baseline_evaluation.png
    ├── 07_baseline_prediction_map.png
    ├── 08_grand_comparison.png
    ├── 09_triple_map_comparison.png
    ├── 10_feature_correlations.png
    ├── 11_ablation_study.png
    ├── POSTER_model_landscape.png
    ├── POSTER_pr_curves.png
    ├── POSTER_confusion_matrices.png
    ├── POSTER_gt_vs_xgboost_map.png
    └── POSTER_gat_vs_xgboost_map.png
```

---

## Dataset

| Source | Records | Coverage | Role |
|---|---|---|---|
| OpenStreetMap (OSMnx) | 438,994 segments · 193,159 intersections | 11 ARC counties · ~3,000 mi² | Road graph topology + attributes |
| US Accidents (Moosavi) | 7.7M raw → 112,855 filtered | 2016–2023, Atlanta metro | Severity labels + crash context |
| NetworkX-derived | 3 centrality measures × 438K segments | Full road graph | Network importance features |
| Spatial Join | 99.9% match · 1.4 m median distance | All 112,855 crashes | Per-edge labels + crash context |

**Label:** A road segment is labelled positive (`y = 1`) if it hosted at least one Severity-4 (fatal-equivalent) crash during 2016–2023.
**Positive rate:** 2,421 of 438,994 segments = **0.55%** — a class imbalance ratio of ~180:1.

---

## Feature Engineering (24 features)

Features are grouped into four families:

**Topological (5)**
- `log_length` — log-transformed segment length
- `log_crashes` — log total crash count (traffic exposure proxy)
- `deg_u`, `deg_v` — degree of start and end intersection
- `avg_deg` — mean endpoint degree

**Road Class (5, one-hot)**
- `is_highway`, `is_major`, `is_minor`, `is_local`, `is_other`

**OSMnx Attributes + Centrality (6)**
- `maxspeed_mph_blended` — speed limit (70% OSM + 30% road-class prior to repair outliers)
- `n_lanes`, `is_bridge`, `is_tunnel`, `is_oneway`
- `log_betweenness` — approximate betweenness centrality (k=1000 sampling)

**Crash-Context Aggregates (8)**
- `pct_night`, `pct_bad_weather`, `pct_rush_hour`, `pct_weekend`
- `mean_visibility`, `mean_temperature`
- `severity_weighted_count`, `median_time_of_day`

> All numeric features are standardized with `StandardScaler` before GNN training. Tree models receive raw (unstandardized) features. Two zero-signal features (`log_pagerank`, `clustering_coeff`) were removed after correlation check.

---

## Graph Construction

Standard GNN libraries operate on **nodes**, but crash labels are on **edges** (road segments). The **line-graph transformation** resolves this:

- Each road segment → a node in the line graph `L(G)`
- Two segment-nodes are connected if their roads share an intersection
- Result: **438,994 nodes**, **3,845,364 directed edges**, average degree **8.8**

This transforms edge-level crash prediction into standard node classification while preserving exact road topology.

---

## Models

### GNN Configurations (evaluated in ablation grid)

| Config | Architecture | Loss | Features | PR-AUC |
|---|---|---|---|---|
| A1 (baseline) | GCN | Cross-Entropy | 10 basic | 0.474 ± 0.001 |
| A2 | GCN | Focal (γ=2) | 10 basic | 0.471 ± 0.003 |
| A3 | GAT | Cross-Entropy | 10 basic | 0.631 ± 0.009 |
| A4 | GAT | Focal (γ=2) | 10 basic | 0.638 ± 0.014 |
| A5 (best GNN) | GAT | Focal (γ=2) | 24 enriched | **0.653 ± 0.006** |

**CrashGCN:** 3-layer GCN, hidden=128, BatchNorm + ReLU + Dropout(0.3), Linear(64→2)

**CrashGAT:** 3-layer GAT, 4 attention heads, hidden=128, ELU activations, residual connections at each layer

### Tree Configurations

| Model | Features | PR-AUC |
|---|---|---|
| XGBoost-Raw | 24 base features | 0.667 ± 0.024 |
| XGBoost-Graph | 24 base + 13 neighbor aggregates = 37 features | **0.694 ± 0.022** |

**XGBoost-Graph neighbor aggregates:** For each segment, `mean` and `max` of 6 features (`log_crashes`, `maxspeed_mph_blended`, `is_highway`, `log_betweenness`, `pct_night`, `pct_bad_weather`) across all line-graph neighbors, plus `n_neighbors`. This gives the tree model the same first-hop graph information that GNNs extract via message passing.

**XGBoost hyperparameters:** `n_estimators=1000`, `max_depth=8`, `lr=0.05`, `subsample=0.85`, `colsample_bytree=0.85`, `scale_pos_weight=neg/pos`, early stopping patience=40, `eval_metric=aucpr`

---

## Training Protocol

- **Split:** 70 / 15 / 15 stratified (seed=42 fixed across all models)
  - Train: 307,295 segments | Val: 65,849 | Test: 65,850
- **Seeds:** 3 training seeds per configuration (42, 123, 2024) → mean ± std reported
- **Total runs:** 18 GNN runs (6 configs × 3 seeds) + 6 XGBoost runs = **21 total**
- **GNN optimizer:** AdamW (lr=5e-3, weight_decay=5e-4) + CosineAnnealingLR
- **Early stopping:** patience=40 epochs on validation PR-AUC, max 200 epochs
- **Hardware:** NVIDIA A100 GPU (Google Colab Pro), ~6 min total for all 21 runs

---

## Evaluation Metric

**Primary:** PR-AUC (Precision-Recall Area Under Curve)
- Chosen because accuracy is uninformative at 0.55% positive rate
- Random guesser baseline = 0.0055 (the positive rate)
- All results substantially exceed this baseline

**Secondary:** ROC-AUC, F1 at optimal threshold, Precision, Recall

---

## Key Results

| Model | PR-AUC | Recall | σ (PR-AUC) |
|---|---|---|---|
| GCN baseline (A1) | 0.474 | 0.41 | ±0.001 |
| Best GNN — GAT+Focal+Enriched (A5) | 0.653 | 0.58 | ±0.006 |
| XGBoost-Raw | 0.667 | 0.59 | ±0.024 |
| **XGBoost-Graph** | **0.694** | **0.63** | **±0.022** |

### What drives the GNN improvement?

- **Focal loss alone on GCN (A1→A2):** −0.003 — no benefit
- **Architecture change GCN→GAT (A1→A3):** +0.157 — **+33% relative gain, the dominant driver**
- **Adding focal loss to GAT (A3→A4):** +0.007 — small boost
- **Feature enrichment (A4→A5):** +0.015 — modest gain, mainly reduces variance

### Why XGBoost wins

XGBoost-Graph outperforms the best GNN by **6.3%** in PR-AUC and by **46.4%** over the GCN baseline. Even XGBoost-Raw (no graph aggregates) already exceeds the best GNN. When the tree model is given the same first-hop graph neighborhood information that GNNs extract implicitly through message passing, learned message passing provides no additional advantage. XGBoost-Graph models are also lightweight (<5 MB), score all 438K segments in under 1 second on CPU, and require no GPU.

---

## Installation

All notebooks run on **Google Colab Pro** with an A100 GPU. Run the first cell of each notebook to install dependencies:

```bash
pip install osmnx geopandas contextily folium torch-geometric
```

Additional standard libraries required:
```bash
pip install numpy pandas scikit-learn matplotlib networkx xgboost shapely pyarrow
```

A Kaggle API key (`kaggle.json`) is required in Notebook 1 to download the US Accidents dataset.

---

## How to Run

Run the notebooks **in order**. Each notebook saves its outputs to Google Drive so the next one can load them without re-running expensive steps.

**Notebook 01 — Data Pipeline**
Downloads the ARC road graph from OpenStreetMap (~10–15 min), downloads and filters the Moosavi US Accidents dataset from Kaggle, snaps each crash to its nearest road segment via R-tree spatial join, and produces `edges_full.parquet` — the master edge table used by all subsequent notebooks.

**Notebook 02 — Baseline GCN**
Builds the line-graph transformation, constructs the 10-feature basic feature matrix, trains the baseline 3-layer GCN with class-weighted cross-entropy, and saves `pyg_data.pt`, `best_gcn_baseline.pt`, and `baseline_metrics.json`.

**Notebook 03 — GAT + Focal Loss**
Loads `pyg_data.pt` from NB02, trains the improved 3-layer GAT with Focal Loss (γ=2), saves `best_gat_improved.pt` and `improved_metrics.json`, and produces side-by-side comparison figures.

**Notebook 04 — Feature Engineering + Ablation Grid**
Extracts OSMnx attributes (speed, lanes, bridge/tunnel/oneway flags), computes graph centrality (betweenness, PageRank, clustering — cached to `edge_centrality.parquet`), merges crash-context aggregates, builds `master_features.parquet` (24 features), and runs the full 6-config × 3-seed ablation grid (18 runs, ~5 min on A100).

**Notebook 05 — XGBoost + Final Figures**
Builds the 13 line-graph neighbor aggregate features, trains XGBoost-Raw and XGBoost-Graph across 3 seeds, produces the unified model comparison table, and generates all poster-quality figures including spatial head-to-head maps.

---

## Research Questions & Answers

**RQ1 — Does road network topology help?**
Yes. Hand-crafted graph aggregates give XGBoost-Graph a +4.0% PR-AUC gain over XGBoost-Raw, and the GCN→GAT architectural shift (which is fundamentally about better neighbor aggregation) contributes +33%. Topology matters substantially.

**RQ2 — Do GNNs outperform well-engineered tabular models?**
No, not for this static prediction task. XGBoost-Graph (0.694) outperforms the best GAT (0.653) by 6.3%, with three-fold lower seed variance. Feature quality and explicit graph encoding matter more than architecture complexity.

**RQ3 — What drives GNN improvement?**
Architecture (GCN→GAT) is the dominant driver (+33%). Focal loss alone on GCN contributes nothing (−0.003). Focal loss on GAT adds a small boost (+1.1%). Feature enrichment primarily stabilizes variance rather than boosting the mean.

---

## Dependencies

| Library | Version | Purpose |
|---|---|---|
| `osmnx` | ≥1.3 | Road graph download and processing |
| `geopandas` | ≥0.12 | Spatial join and geometry operations |
| `networkx` | ≥2.8 | Graph centrality computation |
| `torch` | ≥2.0 | Deep learning framework |
| `torch-geometric` | ≥2.3 | GCN and GAT implementations |
| `xgboost` | ≥1.7 | Gradient-boosted tree models |
| `scikit-learn` | ≥1.2 | Metrics, preprocessing, train/test split |
| `contextily` | ≥1.3 | Basemap tiles for map figures |
| `folium` | ≥0.14 | Interactive crash heatmap |
| `pandas` / `numpy` | latest | Data manipulation |
| `matplotlib` | ≥3.6 | All static figures |
| `pyarrow` | ≥11.0 | Parquet file I/O |

---

## References

1. City of Atlanta Department of Transportation. Vision Zero Crash Dashboard. https://visionzeroatl.com
2. Li et al. (2018). Diffusion Convolutional Recurrent Neural Network. ICLR 2018. arXiv:1707.01926
3. Yuan, Zhou, Yang (2018). Hetero-ConvLSTM. KDD 2018. DOI:10.1145/3219819.3219922
4. Nippani et al. (2023). GNNs for Road Safety Modeling. NeurIPS 2023. arXiv:2311.00164
5. Kipf & Welling (2017). Graph Convolutional Networks. ICLR 2017. arXiv:1609.02907
6. Veličković et al. (2018). Graph Attention Networks. ICLR 2018. arXiv:1710.10903
7. Lin et al. (2017). Focal Loss for Dense Object Detection. ICCV 2017. arXiv:1708.02002
8. Moosavi et al. (2019). A Countrywide Traffic Accident Dataset. arXiv:1906.05409
9. Boeing (2017). OSMnx. Computers, Environment and Urban Systems, 65:126–139
10. Chen & Guestrin (2016). XGBoost. KDD 2016. DOI:10.1145/2939672.2939785

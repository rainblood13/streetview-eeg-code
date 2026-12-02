# -*- coding: utf-8 -*-
"""语义分割特征整合与关联分析
数据源：语义分割结果/semantic_segmentation_summary_all.csv（300 图 × 19 类 Cityscapes 面积占比）
1) 合并进主数据集（按 list_id + 文件名）→ dataset_master_semantic.csv（含 19 个语义列）
2) 图片水平表 semantic_image_level.csv（语义 + 3 人平均评分 + 3 人平均生理特征，基于 5s 版）
3) A. 语义成分 × 5 类功能区（KW + FDR）：分割掩膜的内容效度
4) B. 语义成分 × 6 维感知评分（Spearman + FDR）：评分的内容效度
5) C. 语义成分 × 图片水平生理特征（Spearman + FDR）：刺激内容 → 生理响应
6) D. 预测对比：语义(19) / 生理(50) / 两者(69) → 6 维评分（ridge 留一 list CV + 置换 200）
"""

try:
    from config import DATA_ROOT, RAW_DIR, PROJECT_ROOT, IMAGE_LIST_DIR, STIMULI_SOURCE_DIR
except ImportError:
    raise SystemExit("[config] copy config.example.py to config.py and fill in the paths")


import os
import sys
import warnings
import time
import numpy as np
import pandas as pd
from scipy import stats

warnings.filterwarnings("ignore")
ROOT = DATA_ROOT
ANALYSIS = os.path.join(ROOT, "analysis")
TAB = os.path.join(ANALYSIS, "tables")
FIG = os.path.join(ANALYSIS, "figures")
LOG = open(os.path.join(ANALYSIS, "analysis_semantic.log"), "w", encoding="utf-8")
sys.stdout = LOG
sys.stderr = LOG

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei"]
plt.rcParams["axes.unicode_minus"] = False

DIMS = ["富有", "安全", "活泼", "美丽", "无聊", "压抑"]
BANDS = ["delta", "theta", "alpha", "beta", "gamma"]
REGIONS = {"fr": "额区", "ce": "中央区", "pa": "顶区", "te": "颞区", "oc": "枕区"}
EEG_FEATS = ([f"feat_{r}_{b}" for r in REGIONS for b in BANDS]
             + ["feat_FAA_F4F3", "feat_FAA_F8F7", "feat_global_alpha"])
PHYSIO_FEATS = (["feat_ecg_hr", "feat_ecg_rmssd", "feat_ecg1_sdnn", "feat_ecg2_sdnn",
                 "feat_corr_fast", "feat_corr_slow", "feat_zyg_fast", "feat_zyg_slow",
                 "feat_eog1_blinks", "feat_eog2_blinks", "feat_eog1_pow", "feat_eog2_pow"]
                + [f"feat_a1_{b}" for b in BANDS] + [f"feat_a2_{b}" for b in BANDS])
ALLFEATS = EEG_FEATS + PHYSIO_FEATS
SEM_CN = {"road": "道路", "sidewalk": "人行道", "building": "建筑", "wall": "墙",
          "fence": "围栏", "pole": "杆柱", "traffic_light": "红绿灯", "traffic_sign": "交通标志",
          "vegetation": "植被", "terrain": "地面", "sky": "天空", "person": "行人",
          "rider": "骑行者", "car": "汽车", "truck": "卡车", "bus": "公交车",
          "train": "火车", "motorcycle": "摩托车", "bicycle": "自行车"}
NPERM = 200
LAMBDA = 10.0
rng = np.random.default_rng(20260823)


def fdr(pvals):
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    n = len(p)
    adj = np.empty(n)
    m = np.maximum.accumulate(p[order] * n / (np.arange(n) + 1.0))
    adj[order] = np.minimum.accumulate(m[::-1])[::-1]
    return np.minimum(adj, 1.0)


def ridge_fit(X, y, lam=LAMBDA):
    A = X.T @ X + lam * np.eye(X.shape[1])
    return np.linalg.solve(A, X.T @ y)


# ================= 1. 读取与合并 =================
sem = pd.read_csv(os.path.join(ROOT, "语义分割结果", "semantic_segmentation_summary_all.csv"),
                  encoding="utf-8-sig")
sem["list_id"] = sem["image_path"].str.extract(r"list(\d\d)")
sem["fname"] = sem["image_path"].str.replace("\\", "/").str.split("/").str[-1]
SEM_COLS = [c for c in sem.columns if c.startswith("semantic_") and c.endswith("_ratio")]
SEM_KEYS = [c.replace("semantic_", "").replace("_area_ratio", "") for c in SEM_COLS]
sem = sem.rename(columns={f"semantic_{k}_area_ratio": f"sem_{k}" for k in SEM_KEYS})
sem_cols = [f"sem_{k}" for k in SEM_KEYS]

df = pd.read_csv(os.path.join(ANALYSIS, "dataset_master.csv"), encoding="utf-8-sig")
df["list_no"] = df["list_id"].str.replace("list", "")
df = df.merge(sem[["list_id", "fname"] + sem_cols],
              left_on=["list_no", "image_name"], right_on=["list_id", "fname"],
              how="left", suffixes=("", "_sem"))
df = df.drop(columns=["list_no", "list_id_sem", "fname"]).copy()
print(f"合并后: {len(df)} 行；语义缺失行数 = {int(df[sem_cols[0]].isna().sum())}"
      f"（list01 第4位 S01 替代图 {('01', '1233571251481032.jpeg')}）")
df.to_csv(os.path.join(ANALYSIS, "dataset_master_semantic.csv"), index=False, encoding="utf-8-sig")
print("已写入 dataset_master_semantic.csv（含 19 个语义列）")

# ---- 图片水平表（5s 版；评分/语义用全部试次，生理特征只平均好 epoch，与 §11 同口径）----
d5 = df[df["version"] == "5s"]
d5_ok = d5[~d5["feat_bad_epoch"].astype(bool)]
img_rows = []
for (li, im), g in d5.groupby(["list_id", "image_name"]):
    row = dict(list_id=li, image_name=im, image_category=g["image_category"].iloc[0],
               n_rater=len(g))
    for d in DIMS:
        row[f"y_{d}"] = g[d].mean()
    for c in sem_cols:
        row[c] = g[c].iloc[0] if g[c].notna().any() else np.nan
    img_rows.append(row)
imgdf = pd.DataFrame(img_rows)
phys_img = []
for (li, im), g in d5_ok.groupby(["list_id", "image_name"]):
    if len(g) == 0:
        continue
    row = dict(list_id=li, image_name=im)
    for f in ALLFEATS:
        row[f] = g[f].mean()
    phys_img.append(row)
imgdf = imgdf.merge(pd.DataFrame(phys_img), on=["list_id", "image_name"], how="left")
print(f"图片水平表: {len(imgdf)} 行（{int((imgdf['n_rater'] == 3).sum())} 行 3 人评分）；"
      f"语义完整 {int(imgdf[sem_cols[0]].notna().sum())} 行")
imgdf.to_csv(os.path.join(ANALYSIS, "semantic_image_level.csv"), index=False,
             encoding="utf-8-sig")

ims = imgdf[imgdf[sem_cols[0]].notna()].copy()   # 300 图语义分析子集

# ================= 2A. 语义成分 × 5 类功能区 =================
print("\n" + "=" * 78)
print("A. 19 类语义面积占比 × 5 类功能区（KW，n=300）")
print("=" * 78)
rowsA = []
for c in sem_cols:
    vals = {cat: ims.loc[ims["image_category"] == cat, c].values
            for cat in ims["image_category"].unique()}
    if min(len(v) for v in vals.values()) < 3:
        continue
    H, p = stats.kruskal(*vals.values())
    rowsA.append(dict(semantic=SEM_CN[c.replace("sem_", "")], feature=c, KW_p=p,
                      **{f"mean_{cat}": np.mean(v) for cat, v in vals.items()}))
A = pd.DataFrame(rowsA)
A["FDR_p"] = fdr(A["KW_p"].values)
A = A.sort_values("FDR_p")
A.to_csv(os.path.join(TAB, "semantic_category_means.csv"), index=False, encoding="utf-8-sig")
sigA = A[A["FDR_p"] < 0.05]
print(f"FDR<0.05: {len(sigA)}/{len(A)}")
print(A.round(4).to_string(index=False))

# ================= 2B. 语义成分 × 6 维感知评分 =================
print("\n" + "=" * 78)
print("B. 19 类语义面积占比 × 6 维图片平均评分（Spearman，n=300）")
print("=" * 78)
rowsB = []
for c in sem_cols:
    for d in DIMS:
        r, p = stats.spearmanr(ims[c], ims[f"y_{d}"])
        rowsB.append(dict(semantic=SEM_CN[c.replace("sem_", "")], dim=d, rho=r, p=p))
B = pd.DataFrame(rowsB)
B["FDR_p"] = fdr(B["p"].values)
B = B.sort_values("FDR_p")
B.to_csv(os.path.join(TAB, "semantic_rating_corr.csv"), index=False, encoding="utf-8-sig")
sigB = B[B["FDR_p"] < 0.05]
print(f"FDR<0.05: {len(sigB)}/{len(B)}")
print(sigB.round(4).to_string(index=False) if len(sigB) else "无 FDR 显著")

# ================= 2C. 语义成分 × 图片水平生理特征 =================
print("\n" + "=" * 78)
print("C. 19 类语义面积占比 × 图片水平生理特征（Spearman，n=300，按模态 FDR）")
print("=" * 78)
rowsC = []
for c in sem_cols:
    for f in ALLFEATS:
        r, p = stats.spearmanr(ims[c], ims[f])
        rowsC.append(dict(semantic=c, feature=f, rho=r, p=p))
C = pd.DataFrame(rowsC)
C["FDR_p"] = fdr(C["p"].values)
C = C.sort_values("FDR_p")
C.to_csv(os.path.join(TAB, "semantic_physio_corr.csv"), index=False, encoding="utf-8-sig")
sigC = C[C["FDR_p"] < 0.05]
print(f"FDR<0.05: {len(sigC)}/{len(C)}（全部 {len(sem_cols)*len(ALLFEATS)} 对）")
if len(sigC):
    print(sigC.round(4).to_string(index=False))
else:
    print("无 FDR 显著；最强 12 对:")
    print(C.head(12).round(4).to_string(index=False))

# ================= 2D. 预测对比：语义 vs 生理 vs 两者 =================
print("\n" + "=" * 78)
print("D. 图片水平 ridge 预测 6 维评分（留一 list CV + 置换 200）：语义 / 生理 / 两者")
print("=" * 78)
FEAT_FAMS = {"语义(19)": sem_cols, "生理(50)": ALLFEATS, "语义+生理(69)": sem_cols + ALLFEATS}
rowsD = []
for fam, feats in FEAT_FAMS.items():
    for d in DIMS:
        preds_all, y_all = [], []
        for li in sorted(ims["list_id"].unique()):
            tr = ims["list_id"] != li
            te = ims["list_id"] == li
            Xtr = ims.loc[tr, feats].values.astype(float)
            ytr = ims.loc[tr, f"y_{d}"].values.astype(float)
            Xte = ims.loc[te, feats].values.astype(float)
            yc = ytr - ytr.mean()
            Xtr_z = (Xtr - Xtr.mean(axis=0)) / (Xtr.std(axis=0) + 1e-8)
            Xte_z = (Xte - Xtr.mean(axis=0)) / (Xtr.std(axis=0) + 1e-8)
            w = ridge_fit(Xtr_z, yc)
            preds_all.append(Xte_z @ w)
            y_all.append(ims.loc[te, f"y_{d}"].values)
        preds_all = np.concatenate(preds_all)
        y_all = np.concatenate(y_all)
        r_cv = np.corrcoef(preds_all, y_all)[0, 1]
        cnt = 0
        for _ in range(NPERM):
            if np.corrcoef(preds_all, rng.permutation(y_all))[0, 1] >= r_cv:
                cnt += 1
        p = (cnt + 1) / (NPERM + 1)
        rowsD.append(dict(family=fam, dim=d, r_cv=r_cv, p_perm=p))
        print(f"  {fam} × {d}: r={r_cv:.3f} p={p:.3f}", flush=True)
D = pd.DataFrame(rowsD)
D.to_csv(os.path.join(TAB, "semantic_prediction.csv"), index=False, encoding="utf-8-sig")
piv = D.pivot_table(index="dim", columns="family", values="r_cv")
print("\n各家族跨维度 r 汇总:")
print(piv.round(3).to_string())
print(f"\n语义家族 r 范围 [{D[D.family=='语义(19)'].r_cv.min():.3f}, {D[D.family=='语义(19)'].r_cv.max():.3f}]；"
      f"生理家族 [{D[D.family=='生理(50)'].r_cv.min():.3f}, {D[D.family=='生理(50)'].r_cv.max():.3f}]；"
      f"两者 [{D[D.family=='语义+生理(69)'].r_cv.min():.3f}, {D[D.family=='语义+生理(69)'].r_cv.max():.3f}]")

# ================= 3. 图 =================
# 图1 语义×功能区热图
mat = A.set_index("semantic")[[c for c in A.columns if c.startswith("mean_")]]
fig, ax = plt.subplots(figsize=(7, 9))
im1 = ax.imshow(mat.values, aspect="auto", cmap="YlOrRd")
ax.set_xticks(range(mat.shape[1])); ax.set_xticklabels([c[5:] for c in mat.columns], rotation=30)
ax.set_yticks(range(mat.shape[0])); ax.set_yticklabels(mat.index, fontsize=9)
ax.set_title("19 类语义面积占比 × 5 类功能区（均值）")
fig.colorbar(im1, ax=ax, label="面积占比")
fig.tight_layout()
fig.savefig(os.path.join(FIG, "semantic_heatmap_category.png"), dpi=150)
plt.close(fig)

# 图2 语义×评分相关热图
matB = B.pivot_table(index="semantic", columns="dim", values="rho")
fig, ax = plt.subplots(figsize=(8, 9))
im2 = ax.imshow(matB.values, aspect="auto", cmap="RdBu_r", vmin=-0.6, vmax=0.6)
ax.set_xticks(range(6)); ax.set_xticklabels(DIMS)
ax.set_yticks(range(19)); ax.set_yticklabels(matB.index, fontsize=9)
ax.set_title("语义面积占比 × 感知评分 Spearman r（n=300）")
fig.colorbar(im2, ax=ax, label="r")
fig.tight_layout()
fig.savefig(os.path.join(FIG, "semantic_heatmap_rating.png"), dpi=150)
plt.close(fig)

# 图3 预测对比柱状图
fig, ax = plt.subplots(figsize=(9, 4))
fam_names = ["语义(19)", "生理(50)", "语义+生理(69)"]
x = np.arange(6); w = 0.25
for i, f_ in enumerate(fam_names):
    rv = [D[(D.family == f_) & (D.dim == d)]["r_cv"].values[0] for d in DIMS]
    ax.bar(x + (i - 1) * w, rv, w, label=f_)
ax.axhline(0, color="k", lw=0.8)
ax.set_xticks(x); ax.set_xticklabels(DIMS)
ax.set_ylabel("留一 list CV 预测 r")
ax.set_title("图片水平评分预测：语义 vs 生理 vs 两者")
ax.legend()
fig.tight_layout()
fig.savefig(os.path.join(FIG, "semantic_prediction_bar.png"), dpi=150)
plt.close(fig)

LOG.close()

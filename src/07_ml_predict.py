# -*- coding: utf-8 -*-
"""特征 → 标签 机器学习预测（numpy 手写，无 sklearn）
1) 回归（岭回归 λ=10）：预测 0-10 评分（目标被试内中心化、特征被试内 z 化）
   - 被试内 LOO / 跨被试 LOO（关键泛化检验）+ 置换
2) 分类（LDA 二分类 低<5 vs 高>=5）：跨被试 LOO + 置换（置换内重拟合）
3) 图片水平（3 人平均特征 → 图片平均评分）：留一 list CV
特征家族：EEG(25脑区频段+FAA+global)、生理(ECG/EMG/EOG/耳周)、全部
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

warnings.filterwarnings("ignore")
ROOT = DATA_ROOT
ANALYSIS = os.path.join(ROOT, "analysis")
TAB = os.path.join(ANALYSIS, "tables")
LOG = open(os.path.join(ANALYSIS, "analysis_ml_predict.log"), "w", encoding="utf-8")
sys.stdout = LOG
sys.stderr = LOG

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
FAMILIES = {"EEG": EEG_FEATS, "生理": PHYSIO_FEATS, "全部": ALLFEATS}
NPERM = 200
LAMBDA = 10.0
FEAT_IDX = {f: i for i, f in enumerate(ALLFEATS)}


def ridge_fit(X, y, lam=LAMBDA):
    A = X.T @ X + lam * np.eye(X.shape[1])
    return np.linalg.solve(A, X.T @ y)


def lda_fit(Xtr, ytr, lam=LAMBDA):
    m0, m1 = Xtr[ytr == 0].mean(axis=0), Xtr[ytr == 1].mean(axis=0)
    Xc = Xtr - np.where(ytr[:, None] == 1, m1, m0)
    Sw = Xc.T @ Xc / len(ytr) + lam * np.eye(Xtr.shape[1])
    w = np.linalg.solve(Sw, m1 - m0)
    b = -0.5 * (m0 + m1) @ w
    return w, b


df = pd.read_csv(os.path.join(ANALYSIS, "dataset_master.csv"), encoding="utf-8-sig")
df = df[~df["feat_bad_epoch"].astype(bool)]
df[ALLFEATS] = df[ALLFEATS].fillna(df[ALLFEATS].median())
SUBJS = sorted(df["subject"].unique())
rng = np.random.default_rng(20260819)
t0 = time.time()

# ---- 预计算全局结构（按版本）：被试内 z 化特征 + 中心化目标 + 被试边界 ----
G = {}
for version in ["5s", "full"]:
    ver = df[df["version"] == version]
    Xs, Yc, Yb, bounds = [], {}, {}, []
    start = 0
    for s in SUBJS:
        g = ver[ver["subject"] == s]
        if len(g) == 0:
            continue
        X = g[ALLFEATS].values.astype(float)
        mu, sd = X.mean(axis=0), X.std(axis=0)
        sd[sd < 1e-8] = 1.0
        Xs.append((X - mu) / sd)
        for d in DIMS:
            Yc.setdefault(d, []).append(g[d].values.astype(float) - g[d].mean())
            Yb.setdefault(d, []).append((g[d] >= 5).values.astype(int))
        n = len(g)
        bounds.append((start, start + n))
        start += n
    G[version] = dict(X=np.vstack(Xs),
                      yc={d: np.concatenate(Yc[d]) for d in DIMS},
                      yb={d: np.concatenate(Yb[d]) for d in DIMS},
                      bounds=bounds, nsubj=len(bounds))

# ================= 1) 回归 =================
print("=" * 78)
print("1) 岭回归（λ=10）预测 0-10 评分（特征被试内 z 化，目标被试内中心化）")
print("=" * 78)
reg_rows = []
for version in ["5s", "full"]:
    Gv = G[version]
    X_all, bounds = Gv["X"], Gv["bounds"]
    for fam, feats in FAMILIES.items():
        idx = [FEAT_IDX[f] for f in feats]
        Xf = X_all[:, idx]
        for d in DIMS:
            y = Gv["yc"][d]
            # --- 被试内 LOO（帽矩阵公式）---
            r_within = []
            for (a, b) in bounds:
                Xz = Xf[a:b]
                yc = y[a:b]
                if len(yc) < 20 or yc.std() == 0:
                    continue
                A = Xz.T @ Xz + LAMBDA * np.eye(len(idx))
                H = Xz @ np.linalg.solve(A, Xz.T)
                h = np.diag(H)
                denom = 1.0 - h
                denom[denom < 1e-6] = 1e-6
                loo_pred = (H @ yc - h * yc) / denom
                if loo_pred.std() > 0:
                    r_within.append(np.corrcoef(loo_pred, yc)[0, 1])
            r_w = np.mean(r_within) if r_within else np.nan
            # --- 跨被试 LOO ---
            preds_all = np.empty(len(y))
            for k, (a, b) in enumerate(bounds):
                tr = np.ones(len(y), bool)
                tr[a:b] = False
                w = ridge_fit(Xf[tr], y[tr])
                preds_all[a:b] = Xf[a:b] @ w
            r_c = np.corrcoef(preds_all, y)[0, 1]
            cnt = 0
            for _ in range(NPERM):
                if np.corrcoef(preds_all, rng.permutation(y))[0, 1] >= r_c:
                    cnt += 1
            p_perm = (cnt + 1) / (NPERM + 1)
            reg_rows.append(dict(version=version, family=fam, dim=d,
                                 r_within=r_w, r_cross=r_c, p_perm=p_perm))
reg = pd.DataFrame(reg_rows)
reg.to_csv(os.path.join(TAB, "ml_regression.csv"), index=False, encoding="utf-8-sig")
print(reg.round(4).to_string(index=False))
print(f"\n跨被试 r 范围 [{reg.r_cross.min():.3f}, {reg.r_cross.max():.3f}]；"
      f"p_perm<0.05: {int((reg.p_perm<0.05).sum())}/{len(reg)}")
sig = reg[reg.p_perm < 0.05].sort_values("p_perm")
if len(sig):
    print("置换显著:")
    print(sig.round(4).to_string(index=False))

# ================= 2) 分类 =================
print("\n" + "=" * 78)
print("2) LDA 二分类（低<5 vs 高>=5）跨被试 LOO，平衡准确率 + 置换（重拟合）")
print("=" * 78)
cls_rows = []
for version in ["5s", "full"]:
    Gv = G[version]
    X_all, bounds = Gv["X"], Gv["bounds"]
    for fam, feats in FAMILIES.items():
        idx = [FEAT_IDX[f] for f in feats]
        Xf = X_all[:, idx]
        for d in DIMS:
            y = Gv["yb"][d]
            preds = np.empty(len(y), bool)
            for k, (a, b) in enumerate(bounds):
                tr = np.ones(len(y), bool)
                tr[a:b] = False
                w, bb = lda_fit(Xf[tr], y[tr])
                preds[a:b] = Xf[a:b] @ w + bb > 0
            acc = ((preds[y == 1].mean()) + (1 - preds[y == 0].mean())) / 2
            cnt = 0
            for _ in range(NPERM):
                yp = rng.permutation(y)
                pp = np.empty(len(yp), bool)
                for k, (a, b) in enumerate(bounds):
                    tr = np.ones(len(yp), bool)
                    tr[a:b] = False
                    w, bb = lda_fit(Xf[tr], yp[tr])
                    pp[a:b] = Xf[a:b] @ w + bb > 0
                acc_p = ((pp[yp == 1].mean()) + (1 - pp[yp == 0].mean())) / 2
                if acc_p >= acc:
                    cnt += 1
            p_perm = (cnt + 1) / (NPERM + 1)
            cls_rows.append(dict(version=version, family=fam, dim=d,
                                 bal_acc=acc, p_perm=p_perm))
            print(f"  {version} {fam} {d}: acc={acc:.3f} p={p_perm:.3f}", flush=True)
cls = pd.DataFrame(cls_rows)
cls.to_csv(os.path.join(TAB, "ml_classification.csv"), index=False, encoding="utf-8-sig")
print(cls.round(4).to_string(index=False))
print(f"\n平衡准确率范围 [{cls.bal_acc.min():.3f}, {cls.bal_acc.max():.3f}]；"
      f"p_perm<0.05: {int((cls.p_perm<0.05).sum())}/{len(cls)}")
sig = cls[cls.p_perm < 0.05].sort_values("p_perm")
if len(sig):
    print("置换显著:")
    print(sig.round(4).to_string(index=False))

# ================= 3) 图片水平 =================
print("\n" + "=" * 78)
print("3) 图片水平岭回归（3 人平均特征 → 图片平均评分，留一 list CV）")
print("=" * 78)
img_rows = []
for version in ["5s", "full"]:
    ver = df[df["version"] == version]
    img = []
    for (li, im), g in ver.groupby(["list_id", "image_name"]):
        row = dict(list_id=li, image_name=im)
        for d in DIMS:
            row[f"y_{d}"] = g[d].mean()
        for f in ALLFEATS:
            row[f] = g[f].mean()
        img.append(row)
    imgdf = pd.DataFrame(img)
    for fam, feats in FAMILIES.items():
        for d in DIMS:
            preds_all, y_all = [], []
            for li in sorted(imgdf["list_id"].unique()):
                tr = imgdf["list_id"] != li
                te = imgdf["list_id"] == li
                Xtr = imgdf.loc[tr, feats].values.astype(float)
                ytr = imgdf.loc[tr, f"y_{d}"].values.astype(float)
                yc = ytr - ytr.mean()
                Xtr_z = (Xtr - Xtr.mean(axis=0)) / (Xtr.std(axis=0) + 1e-8)
                Xte = imgdf.loc[te, feats].values.astype(float)
                Xte_z = (Xte - Xtr.mean(axis=0)) / (Xtr.std(axis=0) + 1e-8)
                w = ridge_fit(Xtr_z, yc)
                preds_all.append(Xte_z @ w)
                y_all.append(imgdf.loc[te, f"y_{d}"].values)
            preds_all = np.concatenate(preds_all)
            y_all = np.concatenate(y_all)
            r = np.corrcoef(preds_all, y_all)[0, 1]
            img_rows.append(dict(version=version, family=fam, dim=d, r_img=r))
imgr = pd.DataFrame(img_rows)
imgr.to_csv(os.path.join(TAB, "ml_regression_image.csv"), index=False, encoding="utf-8-sig")
print(imgr.round(4).to_string(index=False))
print(f"\n图片水平 r 范围 [{imgr.r_img.min():.3f}, {imgr.r_img.max():.3f}]")

# ================= 4) 特征重要性 =================
print("\n" + "=" * 78)
print("4) 特征重要性：跨被试岭回归权重均值（z 化特征，全家族），每维 top 5")
print("=" * 78)
for version in ["5s", "full"]:
    Gv = G[version]
    X_all, bounds = Gv["X"], Gv["bounds"]
    for d in DIMS:
        y = Gv["yc"][d]
        W = []
        for k, (a, b) in enumerate(bounds):
            tr = np.ones(len(y), bool)
            tr[a:b] = False
            W.append(ridge_fit(X_all[tr], y[tr]))
        W = np.mean(W, axis=0)
        idx = np.argsort(-np.abs(W))[:5]
        print(f"  {version} {d}: " + ", ".join(
            f"{ALLFEATS[i].replace('feat_','')}({W[i]:+.2f})" for i in idx))

print(f"\n总耗时 {time.time()-t0:.0f}s")
LOG.close()

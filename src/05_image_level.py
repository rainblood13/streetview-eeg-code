# -*- coding: utf-8 -*-
"""
图片水平分析：
1) 单试次特征分半信度（奇偶 epoch Spearman，按被试）
2) 图片水平聚合：3名评分者均分 × 3名被试平均特征 → 每 list 50 图
3) 图片水平特征×感知评分相关（list 内 z 化后合并，n=300）
4) 图片水平类别×特征（Kruskal-Wallis，FDR）
5) 5秒版 vs 全段版图片水平一致性
输出: figures/img_*.png + tables/img_*.csv
"""

try:
    from config import DATA_ROOT, RAW_DIR, PROJECT_ROOT, IMAGE_LIST_DIR, STIMULI_SOURCE_DIR
except ImportError:
    raise SystemExit("[config] copy config.example.py to config.py and fill in the paths")


import os
import sys
import warnings
import numpy as np
import pandas as pd
from scipy import stats

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")
ROOT = DATA_ROOT
ANALYSIS = os.path.join(ROOT, "analysis")
FIG = os.path.join(ANALYSIS, "figures")
TAB = os.path.join(ANALYSIS, "tables")
os.makedirs(FIG, exist_ok=True)
os.makedirs(TAB, exist_ok=True)
LOG = open(os.path.join(ANALYSIS, "analysis_image_level.log"), "w", encoding="utf-8")
sys.stdout = LOG
sys.stderr = LOG

plt.rcParams.update({
    "font.sans-serif": ["Microsoft YaHei", "SimHei", "sans-serif"],
    "axes.unicode_minus": False,
    "figure.dpi": 150, "savefig.dpi": 200,
    "axes.edgecolor": "#c3c2b7", "axes.labelcolor": "#52514e",
    "xtick.color": "#52514e", "ytick.color": "#52514e",
    "axes.grid": True, "grid.color": "#e1e0d9", "grid.linewidth": 0.8,
    "axes.axisbelow": True,
    "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb",
})
DIMS = ["富有", "安全", "活泼", "美丽", "无聊", "压抑"]
CATS = ["农田", "商业用地", "居住用地", "工业用地", "生态绿地"]
DIV_CMAP = plt.cm.RdYlBu_r

df = pd.read_csv(os.path.join(ANALYSIS, "dataset_master.csv"), encoding="utf-8-sig")
FEAT_COLS = [c for c in df.columns if c.startswith("feat_") and not c.startswith("feat_bad_")
             and c not in ("feat_stimu_ok", "feat_bad_epoch", "feat_n_bad_ch")]
FEAT_COLS = [c for c in FEAT_COLS if not c.startswith("feat_bad_")]
GROUPS = {
    "EEG": [f"feat_{r}_{b}" for r in ["fr", "ce", "pa", "te", "oc"]
            for b in ["delta", "theta", "alpha", "beta", "gamma"]]
            + ["feat_FAA_F4F3", "feat_FAA_F8F7", "feat_global_alpha"],
    "EMG": [c for c in FEAT_COLS if c.startswith("feat_emg") or c.startswith("feat_corr")
            or c.startswith("feat_zyg")],
    "ECG": [c for c in FEAT_COLS if c.startswith("feat_ecg")],
    "EOG": [c for c in FEAT_COLS if c.startswith("feat_eog")],
    "EAR": [c for c in FEAT_COLS if c.startswith("feat_a1") or c.startswith("feat_a2")],
}
GROUP_LABEL = {"EEG": "脑电(20导)", "EMG": "面部肌电", "ECG": "心电",
               "EOG": "眼电", "EAR": "耳朵电"}


def fdr(pvals):
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    n = len(p)
    adj = np.empty(n)
    m = np.maximum.accumulate(p[order] * n / (np.arange(n) + 1.0))
    adj[order] = np.minimum.accumulate(m[::-1])[::-1]
    return np.minimum(adj, 1.0)


# ============ 1) 分半信度 ============
print("=== 1) 单试次特征分半信度（奇偶epoch相关，按被试中位数）===")
rel_rows = []
for version, ver_df in df.groupby("version"):
    good = ver_df[~ver_df["feat_bad_epoch"].astype(bool)]
    for s, g in good.groupby("subject"):
        g = g.sort_values("csv_index").reset_index(drop=True)
        odd = g.index % 2 == 0
        if len(g) < 20:
            continue
        for f in FEAT_COLS:
            a, b = g.loc[odd, f], g.loc[~odd, f]
            nmin = min(len(a), len(b))
            a, b = a.iloc[:nmin], b.iloc[:nmin]
            ab = np.column_stack((a.to_numpy(), b.to_numpy()))
            ab = ab[~np.isnan(ab).any(axis=1)]
            if len(ab) < 10:
                continue
            a, b = ab[:, 0], ab[:, 1]
            if a.std() == 0 or b.std() == 0:
                continue
            r, _ = stats.spearmanr(a, b)
            if not np.isnan(r):
                rel_rows.append(dict(version=version, subject=s, feature=f, r_split=r))
rel = pd.DataFrame(rel_rows)
rel_sum = rel.groupby(["version", "feature"])["r_split"].agg(
    中位数="median", 均值="mean", 正比例=lambda x: (x > 0).mean())
rel_sum.to_csv(os.path.join(TAB, "split_half_reliability.csv"), encoding="utf-8-sig")
for v in ["5s", "full"]:
    m = rel_sum.loc[v]
    print(f"{v}版: 特征分半相关中位数范围 [{m['中位数'].min():.2f}, {m['中位数'].max():.2f}]")
    for g, feats in GROUPS.items():
        gfeats = [f for f in feats if f in m.index]
        if gfeats:
            sub = m.loc[gfeats, "中位数"]
            print(f"  {GROUP_LABEL[g]}: 中位数 {sub.median():.2f} "
                  f"[{sub.min():.2f}, {sub.max():.2f}]")
    print("  最高的10个特征:")
    print("   " + ", ".join(f"{i.replace('feat_','')}({r:.2f})"
                           for i, r in m['中位数'].sort_values(ascending=False).head(10).items()))

# ============ 2) 图片水平聚合 ============
print("\n=== 2) 图片水平聚合（每图 3 人平均）===")
img_rows = []
for version, ver_df in df.groupby("version"):
    good = ver_df[~ver_df["feat_bad_epoch"].astype(bool)]
    for (li, img), g in good.groupby(["list_id", "image_name"]):
        row = dict(version=version, list_id=li, image_name=img,
                   image_category=g["image_category"].iloc[0], n_subj=g.subject.nunique())
        for d in DIMS:
            row[f"score_{d}"] = g[d].mean()
        for f in FEAT_COLS:
            row[f] = g[f].mean()
        img_rows.append(row)
imgdf = pd.DataFrame(img_rows)
print(f"图片水平样本: {imgdf.groupby('version').size().to_dict()}")
print(f"每图被试数分布: {imgdf.n_subj.value_counts().to_dict()}")

# ============ 3) 图片水平特征×评分相关 ============
print("\n=== 3) 图片水平特征×感知评分相关（list 内 z 化，n=300）===")
corr_rows = []
for version, ver_df in imgdf.groupby("version"):
    for grp, feats in GROUPS.items():
        for feat in feats:
            if feat not in ver_df.columns:
                continue
            for d in DIMS:
                rs = []
                for li, g in ver_df.groupby("list_id"):
                    g = g.dropna(subset=[feat, f"score_{d}"])
                    if len(g) < 15:
                        continue
                    zf = (g[feat] - g[feat].mean()) / (g[feat].std() + 1e-30)
                    zs = (g[f"score_{d}"] - g[f"score_{d}"].mean()) / (
                        g[f"score_{d}"].std() + 1e-30)
                    if zf.std() == 0 or zs.std() == 0:
                        continue
                    r, _ = stats.pearsonr(zf, zs)
                    rs.append(r)
                if len(rs) >= 4:
                    zmean = np.mean(np.arctanh(np.clip(rs, -0.999, 0.999)))
                    rpool = np.tanh(zmean)
                    p = 2 * stats.norm.sf(abs(zmean) * np.sqrt(len(rs)))
                    corr_rows.append(dict(version=version, group=grp, feature=feat,
                                          dimension=d, n_list=len(rs),
                                          pooled_r=rpool, p=p,
                                          n_pos=sum(1 for r in rs if r > 0)))
corr = pd.DataFrame(corr_rows)
corr["p_fdr"] = np.nan
for v in corr["version"].unique():
    for g in corr["group"].unique():
        m = (corr["version"] == v) & (corr["group"] == g)
        corr.loc[m, "p_fdr"] = fdr(corr.loc[m, "p"])
corr.to_csv(os.path.join(TAB, "image_level_corr.csv"), index=False, encoding="utf-8-sig")
print("图片水平 FDR<0.05:")
for v in ["5s", "full"]:
    for g in GROUPS:
        m = corr[(corr.version == v) & (corr.group == g)]
        print(f"  {v} {GROUP_LABEL[g]}: {m.p_fdr.lt(0.05).sum()} / {len(m)}")
sig = corr[corr.p_fdr < 0.05].sort_values("p_fdr")
if len(sig):
    print(sig[["version", "feature", "dimension", "pooled_r", "p_fdr"]]
          .round(4).to_string(index=False))

# 热力图
for version in ["5s", "full"]:
    for grp, feats in GROUPS.items():
        m = corr[(corr.version == version) & (corr.group == grp)]
        if m.empty:
            continue
        mp = m.pivot(index="feature", columns="dimension", values="pooled_r")
        pv = m.pivot(index="feature", columns="dimension", values="p_fdr")
        fig, ax = plt.subplots(figsize=(8.5, max(5, len(mp) * 0.34)))
        im = ax.imshow(mp.values, cmap=DIV_CMAP, vmin=-0.3, vmax=0.3)
        ax.set_xticks(range(6)); ax.set_xticklabels(DIMS)
        ax.set_yticklabels([c.replace("feat_", "") for c in mp.index], fontsize=8)
        for i in range(len(mp)):
            for j in range(6):
                v = mp.values[i, j]
                txt = f"{v:.2f}" + ("*" if pv.values[i, j] < 0.05 else "")
                ax.text(j, i, txt, ha="center", va="center", fontsize=7,
                        color="#0b0b0b" if abs(v) < 0.2 else "white")
        ax.set_title(f"{version} 版 图片水平: {GROUP_LABEL[grp]} × 感知评分（*=FDR<0.05）",
                     fontsize=11)
        ax.grid(False)
        fig.colorbar(im, ax=ax, shrink=0.7, label="pooled r")
        fig.tight_layout()
        fig.savefig(os.path.join(FIG, f"img_corr_{grp}_{version}.png"))
        plt.close(fig)

# ============ 4) 图片水平类别×特征 ============
print("\n=== 4) 图片水平类别×特征 ===")
cat_rows = []
for version, ver_df in imgdf.groupby("version"):
    for grp, feats in GROUPS.items():
        for feat in feats:
            if feat not in ver_df.columns:
                continue
            groups = [ver_df.dropna(subset=[feat])[ver_df["image_category"] == c][feat]
                      for c in CATS]
            if all(len(x) >= 30 for x in groups):
                H, p = stats.kruskal(*groups)
                cat_rows.append(dict(version=version, group=grp, feature=feat,
                                     K_W_p=p,
                                     **{f"z_{c}": groups[i].mean() for i, c in enumerate(CATS)}))
cat = pd.DataFrame(cat_rows)
cat["p_fdr"] = np.nan
for v in cat["version"].unique():
    for g in cat["group"].unique():
        m = (cat["version"] == v) & (cat["group"] == g)
        cat.loc[m, "p_fdr"] = fdr(cat.loc[m, "K_W_p"])
cat.to_csv(os.path.join(TAB, "image_category_feature.csv"), index=False,
           encoding="utf-8-sig")
print("图片水平类别效应 FDR<0.05:")
for v in ["5s", "full"]:
    for g in GROUPS:
        m = cat[(cat.version == v) & (cat.group == g)]
        print(f"  {v} {GROUP_LABEL[g]}: {m.p_fdr.lt(0.05).sum()} / {len(m)}")
sigc = cat[cat.p_fdr < 0.05].sort_values("p_fdr")
if len(sigc):
    print(sigc[["version", "feature"] + [f"z_{c}" for c in CATS] + ["p_fdr"]]
          .round(3).to_string(index=False))

# ============ 5) 版本一致性 ============
m5 = corr[corr.version == "5s"].set_index(["feature", "dimension"])["pooled_r"]
mf = corr[corr.version == "full"].set_index(["feature", "dimension"])["pooled_r"]
both = m5.index.intersection(mf.index)
if len(both) > 5:
    r_cons, p_cons = stats.pearsonr(m5.loc[both], mf.loc[both])
    print(f"\n图片水平 5秒 vs 全段 pooled_r 一致性: r={r_cons:.3f} (p={p_cons:.3g}, n={len(both)})")
    fig, ax = plt.subplots(figsize=(5.6, 5.2))
    ax.scatter(m5.loc[both], mf.loc[both], s=18, color="#2a78d6", alpha=0.55)
    lim = max(abs(m5.loc[both]).max(), abs(mf.loc[both]).max()) * 1.1
    ax.plot([-lim, lim], [-lim, lim], color="#c3c2b7", lw=1, ls="--")
    ax.set_xlabel("5秒版 pooled r"); ax.set_ylabel("全段版 pooled r")
    ax.set_title(f"图片水平两版本一致性 (r={r_cons:.2f})", fontsize=12)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "img_version_consistency.png"))
    plt.close(fig)

print("\n全部 图片水平分析完成")
LOG.close()

# -*- coding: utf-8 -*-
"""
脑电+生理-评分关联分析：
1) 组内 Spearman 相关（每被试特征×评分，跨被试随机效应 meta + 符号检验 + 分模态 FDR）
2) 5 类功能区对特征的影响（被试内 z 化 K-W → Fisher 合并 p → FDR）
3) 额叶 alpha 不对称（FAA）专门分析
4) 5秒版 vs 全段版一致性
输出: figures/*.png + tables/*.csv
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
LOG = open(os.path.join(ANALYSIS, "analysis_eeg_scores.log"), "w", encoding="utf-8")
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
QC_COLS = [c for c in FEAT_COLS if c.startswith("feat_bad_")]
FEAT_COLS = [c for c in FEAT_COLS if c not in QC_COLS]

# 分模态特征组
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
print("特征分组:", {k: len(v) for k, v in GROUPS.items()})


def fdr(pvals):
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    n = len(p)
    adj = np.empty(n)
    m = np.maximum.accumulate(p[order] * n / (np.arange(n) + 1.0))
    adj[order] = np.minimum.accumulate(m[::-1])[::-1]
    return np.minimum(adj, 1.0)


def fisher_meta(rhos, n_per=50):
    """随机效应 meta 分析（DerSimonian-Laird）"""
    zs = np.arctanh(np.clip(np.asarray(rhos, float), -0.999, 0.999))
    k = len(zs)
    wf = np.full(k, n_per - 3.0)
    zbar = np.sum(wf * zs) / np.sum(wf)
    Q = np.sum(wf * (zs - zbar) ** 2)
    C = np.sum(wf) - np.sum(wf ** 2) / np.sum(wf)
    tau2 = max(0.0, (Q - (k - 1)) / C)
    wr = 1.0 / (1.0 / wf + tau2)
    zpool = np.sum(wr * zs) / np.sum(wr)
    se = 1.0 / np.sqrt(np.sum(wr))
    p = 2 * stats.norm.sf(abs(zpool / se))
    return np.tanh(zpool), p, tau2


# ============ 1) 特征 × 评分 组内相关 + meta（分模态 FDR） ============
meta_rows = []
for version, ver_df in df.groupby("version"):
    good = ver_df[~ver_df["feat_bad_epoch"].astype(bool)]
    subj_valid = good.groupby("subject").size()
    subj_valid = subj_valid[subj_valid >= 20].index.tolist()
    print(f"\n=== {version} 版: 总epoch {len(ver_df)}, 干净epoch {len(good)}, "
          f"有效被试 {len(subj_valid)} ===")
    for grp, feats in GROUPS.items():
        for feat in feats:
            if feat not in df.columns:
                continue
            for d in DIMS:
                rhos = []
                for s in subj_valid:
                    g = good[good["subject"] == s]
                    g = g.dropna(subset=[feat, d])
                    if len(g) < 10 or g[feat].std() == 0 or g[d].std() == 0:
                        continue
                    r, p = stats.spearmanr(g[feat], g[d])
                    if not np.isnan(r):
                        rhos.append(r)
                if len(rhos) < 5:
                    continue
                prho, p_meta, tau2 = fisher_meta(rhos)
                n_pos = sum(1 for r in rhos if r > 0)
                p_sign = stats.binomtest(n_pos, len(rhos)).pvalue
                meta_rows.append(dict(version=version, group=grp, feature=feat,
                                      dimension=d, n_subj=len(rhos),
                                      pooled_rho=prho, p_meta=p_meta, tau2=tau2,
                                      n_pos=n_pos, p_sign=p_sign,
                                      mean_rho=np.mean(rhos), median_rho=np.median(rhos)))
meta = pd.DataFrame(meta_rows)
# FDR 校正（版本 × 模态组内）
meta["p_fdr"] = np.nan
for v in meta["version"].unique():
    for g in meta["group"].unique():
        m = (meta["version"] == v) & (meta["group"] == g)
        meta.loc[m, "p_fdr"] = fdr(meta.loc[m, "p_meta"])
meta["sig"] = meta["p_fdr"] < 0.05
meta.to_csv(os.path.join(TAB, "feature_score_meta.csv"), index=False, encoding="utf-8-sig")
print(f"\nmeta 结果: {len(meta)} 行")
for v in ["5s", "full"]:
    for g in GROUPS:
        m = meta[(meta.version == v) & (meta.group == g)]
        nsig = m.sig.sum()
        print(f"{v} {GROUP_LABEL[g]}: FDR<0.05 显著对 {nsig} / {len(m)}")
        sig = m[m.sig].sort_values("p_fdr")
        if len(sig):
            print(sig[["feature", "dimension", "pooled_rho", "p_fdr"]].round(4)
                  .to_string(index=False))

# 热力图（分模态）
for version in ["5s", "full"]:
    for grp, feats in GROUPS.items():
        m = meta[(meta.version == version) & (meta.group == grp)]
        if m.empty:
            continue
        mp = m.pivot(index="feature", columns="dimension", values="pooled_rho")
        pv = m.pivot(index="feature", columns="dimension", values="p_fdr")
        fig, ax = plt.subplots(figsize=(8.5, max(5, len(mp) * 0.34)))
        im = ax.imshow(mp.values, cmap=DIV_CMAP, vmin=-0.2, vmax=0.2)
        ax.set_xticks(range(6)); ax.set_xticklabels(DIMS)
        labels = [c.replace("feat_", "") for c in mp.index]
        ax.set_yticklabels(labels, fontsize=8)
        for i in range(len(mp)):
            for j in range(6):
                v = mp.values[i, j]
                txt = f"{v:.2f}" + ("*" if pv.values[i, j] < 0.05 else "")
                ax.text(j, i, txt, ha="center", va="center", fontsize=7,
                        color="#0b0b0b" if abs(v) < 0.14 else "white")
        ax.set_title(f"{version} 版: {GROUP_LABEL[grp]}特征 × 感知评分（meta r，*=FDR<0.05）",
                     fontsize=11)
        ax.grid(False)
        fig.colorbar(im, ax=ax, shrink=0.7, label="pooled rho")
        fig.tight_layout()
        fig.savefig(os.path.join(FIG, f"corr_{grp}_{version}.png"))
        plt.close(fig)

# ============ 2) 类别 × 特征（分模态 FDR） ============
cat_rows = []
for version, ver_df in df.groupby("version"):
    good = ver_df[~ver_df["feat_bad_epoch"].astype(bool)]
    for grp, feats in GROUPS.items():
        for feat in feats:
            if feat not in df.columns:
                continue
            pvals = []
            cat_means = {c: [] for c in CATS}
            for s, g in good.groupby("subject"):
                g = g.dropna(subset=[feat])
                if len(g) < 20:
                    continue
                groups = [g[g["image_category"] == c][feat].values for c in CATS]
                if all(len(x) >= 4 for x in groups):
                    z = (g[feat] - g[feat].mean()) / (g[feat].std() + 1e-30)
                    H, p = stats.kruskal(*[z[g["image_category"] == c] for c in CATS])
                    pvals.append(p)
                    for c in CATS:
                        cat_means[c].append(z[g["image_category"] == c].mean())
            if len(pvals) >= 5:
                fisher_p = stats.chi2.sf(-2 * np.sum(np.log(pvals)), df=2 * len(pvals))
                cat_rows.append(dict(version=version, group=grp, feature=feat,
                                     Fisher合并p=fisher_p, n_subj=len(pvals),
                                     **{f"z_{c}": np.mean(cat_means[c]) for c in CATS}))
cat = pd.DataFrame(cat_rows)
cat["p_fdr"] = np.nan
for v in cat["version"].unique():
    for g in cat["group"].unique():
        m = (cat["version"] == v) & (cat["group"] == g)
        cat.loc[m, "p_fdr"] = fdr(cat.loc[m, "Fisher合并p"])
cat.to_csv(os.path.join(TAB, "category_feature.csv"), index=False, encoding="utf-8-sig")
print(f"\n类别×特征: FDR<0.05 数量:")
for v in ["5s", "full"]:
    for g in GROUPS:
        m = cat[(cat.version == v) & (cat.group == g)]
        print(f"  {v} {GROUP_LABEL[g]}: {m.p_fdr.lt(0.05).sum()} / {len(m)}")
sigc = cat[cat.p_fdr < 0.05].sort_values("p_fdr")
if len(sigc):
    print("显著类别效应:")
    print(sigc[["version", "feature"] + [f"z_{c}" for c in CATS] + ["p_fdr"]]
          .round(3).to_string(index=False))

# 类别特征谱（关键特征热力图）
key_feats = [f for f in FEAT_COLS if any(k in f for k in
              ["FAA", "global_alpha", "fr_alpha", "fr_theta", "oc_alpha",
               "corr_fast", "zyg_fast", "ecg_hr", "eog1_blinks"])]
for version in ["5s", "full"]:
    m = cat[cat.version == version].set_index("feature").loc[
        [f for f in key_feats if f in set(cat[cat.version == version].feature)]]
    pv = cat[cat.version == version].set_index("feature").loc[m.index, "p_fdr"]
    zcols = [f"z_{c}" for c in CATS]
    fig, ax = plt.subplots(figsize=(7.5, max(5, len(m) * 0.42)))
    vmax = np.nanmax(np.abs(m[zcols].values)) * 1.05
    im = ax.imshow(m[zcols].values, cmap=DIV_CMAP, vmin=-vmax, vmax=vmax)
    ax.set_xticks(range(5)); ax.set_xticklabels(CATS)
    ax.set_yticks(range(len(m)))
    ax.set_yticklabels([c.replace("feat_", "") for c in m.index], fontsize=8)
    for i in range(len(m)):
        for j in range(5):
            v = m[zcols].values[i, j]
            ax.text(j, i, f"{v:.2f}" + ("*" if pv.iloc[i] < 0.05 else ""),
                    ha="center", va="center", fontsize=7,
                    color="#0b0b0b" if abs(v) < vmax * 0.55 else "white")
    ax.set_title(f"{version} 版: 各类别关键特征（被试内 z 分均值，*=类别效应FDR<0.05）",
                 fontsize=11)
    ax.grid(False)
    fig.colorbar(im, ax=ax, shrink=0.7, label="z")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, f"category_{version}.png"))
    plt.close(fig)

# ============ 3) FAA 专门分析 ============
print("\n=== FAA（额叶alpha不对称，正值=趋近）===")
for version, ver_df in df.groupby("version"):
    good = ver_df[~ver_df["feat_bad_epoch"].astype(bool)]
    for d in DIMS:
        rhos = []
        for s, g in good.groupby("subject"):
            g = g.dropna(subset=["feat_FAA_F4F3", d])
            r, p = stats.spearmanr(g["feat_FAA_F4F3"], g[d])
            if not np.isnan(r):
                rhos.append(r)
        pr, pm, _ = fisher_meta(rhos)
        npos = sum(1 for r in rhos if r > 0)
        psign = stats.binomtest(npos, len(rhos)).pvalue
        print(f"{version} FAA×{d}: pooled_r={pr:+.3f} meta_p={pm:.3f} "
              f"符号检验p={psign:.3f} ({npos}/{len(rhos)}正)")

# ============ 4) 5秒 vs 全段 一致性（分模态） ============
print("\n=== 5秒版 vs 全段版 pooled_rho 一致性 ===")
for g in GROUPS:
    m5 = meta[(meta.version == "5s") & (meta.group == g)].set_index(
        ["feature", "dimension"])["pooled_rho"]
    mf = meta[(meta.version == "full") & (meta.group == g)].set_index(
        ["feature", "dimension"])["pooled_rho"]
    both = m5.index.intersection(mf.index)
    if len(both) < 5:
        continue
    r_cons, p_cons = stats.pearsonr(m5.loc[both], mf.loc[both])
    print(f"{GROUP_LABEL[g]}: r={r_cons:.3f} (p={p_cons:.3g}, n={len(both)})")
m5a = meta[meta.version == "5s"].set_index(["feature", "dimension"])["pooled_rho"]
mfa = meta[meta.version == "full"].set_index(["feature", "dimension"])["pooled_rho"]
both = m5a.index.intersection(mfa.index)
r_cons, p_cons = stats.pearsonr(m5a.loc[both], mfa.loc[both])
print(f"全部特征合计: r={r_cons:.3f} (p={p_cons:.3g}, n={len(both)})")
fig, ax = plt.subplots(figsize=(5.6, 5.2))
ax.scatter(m5a.loc[both], mfa.loc[both], s=18, color="#2a78d6", alpha=0.55)
lim = max(abs(m5a.loc[both]).max(), abs(mfa.loc[both]).max()) * 1.1
ax.plot([-lim, lim], [-lim, lim], color="#c3c2b7", lw=1, ls="--")
ax.set_xlabel("5秒版 pooled rho"); ax.set_ylabel("全段版 pooled rho")
ax.set_title(f"两个版本的一致性 (r={r_cons:.2f})", fontsize=12)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "version_consistency.png"))
plt.close(fig)

print("\n全部 脑电+生理-评分分析完成")
LOG.close()

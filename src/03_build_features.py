# -*- coding: utf-8 -*-
"""
构建主数据集：
- 18 被试 × 50 图片 × 2 版本（全段 / 5秒）
- 真 EEG（仅 1-20 通道 Fp1...Oz）：5 频段对数功率按脑区分组(仅好通道) + FAA + global alpha
- 生理通道独立特征：
    EMG1/2(皱眉肌) EMG3/4(颧肌)：20-100Hz 快成分 + 1-20Hz 慢成分 log 功率
    ECG1/2(心电)：QRS 检出 → 心率(HR)、RMSSD、SDNN
    EOG1/2(眼电)：眨眼计数 + 1-8Hz 功率(伪迹指标)
    A1/A2(耳朵)：5 频段 log 功率（备用参考）
- 评分(6维) + 类别 + 反应时 + 伪迹QC标记
- 31-32、33-64 通道不纳入（未文档化/疑似放大器伪迹）
输出: analysis/dataset_master.csv
"""
# --- path configuration: copy config.example.py to config.py first ---
try:
    from config import DATA_ROOT, RAW_DIR, PROJECT_ROOT, IMAGE_LIST_DIR, STIMULI_SOURCE_DIR
except ImportError:
    raise SystemExit("[config] copy config.example.py to config.py and fill in the paths")


import os
import sys
import warnings
import numpy as np
import pandas as pd
import mne
from scipy.signal import welch, butter, sosfiltfilt, find_peaks

warnings.filterwarnings("ignore")
ROOT = DATA_ROOT
ANALYSIS = os.path.join(ROOT, "analysis")
LOG = open(os.path.join(ANALYSIS, "build_dataset.log"), "w", encoding="utf-8")
sys.stdout = LOG
sys.stderr = LOG

SFREQ = 256.0
SUBJECTS = [
    ("01", "101062501"), ("02", "101062502"), ("03", "101062901"), ("04", "101062902"),
    ("05", "101062903"), ("06", "101063001"), ("07", "101070401"), ("08", "101070402"),
    ("09", "101070403"), ("10", "101070501"), ("11", "101070502"), ("12", "101070503"),
    ("13", "101070601"), ("14", "101070602"), ("15", "101070603"), ("16", "101070604"),
    ("17", "101070605"), ("18", "101070701"),
]
DIMS = ["富有", "安全", "活泼", "美丽", "无聊", "压抑"]
BANDS = {"delta": (1, 4), "theta": (4, 8), "alpha": (8, 13),
         "beta": (13, 30), "gamma": (30, 45)}

# 真 EEG：EDF 1-20 通道（文件标签与真实电极一致）
EEG_FILES = ["EEG FP1", "EEG FP2", "EEG F3", "EEG F4", "EEG C3", "EEG C4",
             "EEG P3", "EEG P4", "EEG O1", "EEG O2", "EEG F7", "EEG F8",
             "EEG T7", "EEG T8", "EEG P7", "EEG P8", "EEG FZ", "EEG CZ",
             "EEG PZ", "EEG OZ"]
REGIONS = {
    "fr": ["EEG FP1", "EEG FP2", "EEG F3", "EEG F4", "EEG F7", "EEG F8", "EEG FZ"],
    "ce": ["EEG C3", "EEG C4", "EEG CZ"],
    "pa": ["EEG P3", "EEG P4", "EEG P7", "EEG P8", "EEG PZ"],
    "te": ["EEG T7", "EEG T8"],
    "oc": ["EEG O1", "EEG O2", "EEG OZ"],
}
# 生理通道：EDF 位置 -> 真实身份（21-30；文件标签是软件默认名）
PHYSIO = {
    "EEG FC1": "A1", "EEG FC2": "A2",
    "EEG CP1": "ECG1", "EEG CP2": "ECG2",
    "EEG FC5": "EOG1", "EEG FC6": "EOG2",
    "EEG CP5": "EMG1", "EEG CP6": "EMG2",
    "EEG FT9": "EMG3", "EEG FT10": "EMG4",
}
EMG_CORR = ["EMG1", "EMG2"]   # 皱眉肌 corrugator
EMG_ZYG = ["EMG3", "EMG4"]    # 颧肌 zygomaticus

sos_hp1 = butter(4, 1.0, btype="highpass", fs=SFREQ, output="sos")
sos_emg_slow = butter(4, [1, 20], btype="bandpass", fs=SFREQ, output="sos")
sos_emg_fast = butter(4, [20, 100], btype="bandpass", fs=SFREQ, output="sos")
sos_ecg = butter(4, [5, 30], btype="bandpass", fs=SFREQ, output="sos")
sos_eog = butter(4, [1, 8], btype="bandpass", fs=SFREQ, output="sos")


def read_meta_robust(path):
    for enc in ["utf-8-sig", "utf-8", "gb18030"]:
        try:
            return pd.read_csv(path, encoding=enc)
        except UnicodeDecodeError:
            continue
    raise ValueError(f"无法读取 {path}")


def band_logpow(x):
    """x: (nch, nt) µV -> dict band -> (nch,) log10 平均功率"""
    n = x.shape[1]
    nperseg = min(256, n)
    freqs, psd = welch(x, fs=SFREQ, nperseg=nperseg, noverlap=nperseg // 2,
                       axis=1, detrend="linear")
    out = {}
    for bname, (flo, fhi) in BANDS.items():
        m = (freqs >= flo) & (freqs < fhi)
        out[bname] = np.log10(psd[:, m].mean(axis=1))
    return out


def ecg_features(x):
    """QRS 检出 -> HR(bpm), RMSSD(ms), SDNN(ms)；峰值<2 个返回 NaN"""
    xb = sosfiltfilt(sos_ecg, x)
    peaks, _ = find_peaks(xb, height=2.5 * xb.std(), distance=int(0.35 * SFREQ))
    if len(peaks) < 2:
        return np.nan, np.nan, np.nan
    rr = np.diff(peaks) / SFREQ * 1000.0  # ms
    rr = rr[(rr > 300) & (rr < 2500)]    # 合理 R-R 范围
    if len(rr) < 2:
        return np.nan, np.nan, np.nan
    hr = 60000.0 / rr.mean()
    rmssd = np.sqrt(np.mean(np.diff(rr) ** 2))
    sdnn = rr.std()
    return hr, rmssd, sdnn


def eog_blinks(x):
    """1-8Hz 带通后大偏转计数（眨眼）"""
    xb = sosfiltfilt(sos_eog, x)
    peaks, _ = find_peaks(xb, height=3.0 * xb.std(), distance=int(0.25 * SFREQ))
    return len(peaks)


def extract_features(data, ch_names, stimu_ok):
    """data: (66, n) float64 微伏; 返回特征 dict"""
    feat = {}
    n = data.shape[1]
    if n < 256:
        return None, False
    chidx = {c: i for i, c in enumerate(ch_names)}

    # ---- 真 EEG (20 通道) ----
    eeg_data = data[[chidx[c] for c in EEG_FILES]]
    eeg_hp = sosfiltfilt(sos_hp1, eeg_data, axis=1)
    max_abs = np.abs(eeg_hp).max(axis=1)
    std_ch = eeg_hp.std(axis=1)
    bad_ch = (max_abs > 150) | (std_ch < 0.3)
    n_bad = int(bad_ch.sum())
    bad_epoch = n_bad > 5  # 20通道中 >25% 坏
    feat["n_bad_ch"] = n_bad
    feat["bad_epoch"] = bad_epoch
    for c, b in zip(EEG_FILES, bad_ch):
        feat[f"bad_{c.split()[1]}"] = int(b)

    logp = band_logpow(eeg_data)
    for reg, chs in REGIONS.items():
        idx = [EEG_FILES.index(c) for c in chs]
        ok = ~bad_ch[idx]
        for bname in BANDS:
            feat[f"{reg}_{bname}"] = logp[bname][idx][ok].mean() if ok.any() else np.nan
    iF3, iF4 = EEG_FILES.index("EEG F3"), EEG_FILES.index("EEG F4")
    feat["FAA_F4F3"] = (np.log10(10 ** logp["alpha"][iF4] + 1e-30)
                        - np.log10(10 ** logp["alpha"][iF3] + 1e-30))
    iF7, iF8 = EEG_FILES.index("EEG F7"), EEG_FILES.index("EEG F8")
    feat["FAA_F8F7"] = (np.log10(10 ** logp["alpha"][iF8] + 1e-30)
                        - np.log10(10 ** logp["alpha"][iF7] + 1e-30))
    feat["global_alpha"] = np.nanmean(logp["alpha"][~bad_ch])

    # ---- 生理通道 ----
    emg = {}
    for fl, pid in PHYSIO.items():
        i = chidx[fl]
        x = data[i]
        if pid.startswith("EMG"):
            slow = sosfiltfilt(sos_emg_slow, x)
            fast = sosfiltfilt(sos_emg_fast, x)
            feat[f"{pid.lower()}_slow"] = np.log10((slow ** 2).mean() + 1e-30)
            feat[f"{pid.lower()}_fast"] = np.log10((fast ** 2).mean() + 1e-30)
            emg[pid] = fast
        elif pid.startswith("ECG"):
            hr, rmssd, sdnn = ecg_features(x)
            feat[f"{pid.lower()}_hr"] = hr
            feat[f"{pid.lower()}_rmssd"] = rmssd
            feat[f"{pid.lower()}_sdnn"] = sdnn
        elif pid.startswith("EOG"):
            feat[f"{pid.lower()}_blinks"] = eog_blinks(x)
            xb = sosfiltfilt(sos_eog, x)
            feat[f"{pid.lower()}_pow"] = np.log10((xb ** 2).mean() + 1e-30)
        else:  # A1/A2 耳朵电：5 频段 log 功率
            lp = band_logpow(x[None, :])
            for bname in BANDS:
                feat[f"{pid.lower()}_{bname}"] = lp[bname][0]
    # 肌电组合：皱眉肌/颧肌快成分均值
    feat["corr_fast"] = np.mean([np.log10((emg[e] ** 2).mean() + 1e-30)
                                 for e in EMG_CORR])
    feat["zyg_fast"] = np.mean([np.log10((emg[e] ** 2).mean() + 1e-30)
                                for e in EMG_ZYG])
    feat["corr_slow"] = np.mean([feat[f"{e.lower()}_slow"] for e in EMG_CORR])
    feat["zyg_slow"] = np.mean([feat[f"{e.lower()}_slow"] for e in EMG_ZYG])
    # 心电合并（两个导联均值，忽略 NaN）
    hrs = [feat["ecg1_hr"], feat["ecg2_hr"]]
    feat["ecg_hr"] = np.nanmean(hrs)
    feat["ecg_rmssd"] = np.nanmean([feat["ecg1_rmssd"], feat["ecg2_rmssd"]])
    feat["stimu_ok"] = stimu_ok
    return feat, bad_epoch


rows = []
problems = []
for snum, name in SUBJECTS:
    sid = f"S{snum}"
    base5 = os.path.join(ROOT, "aligned 5秒", f"{snum}_{name}")
    baseF = os.path.join(ROOT, "aligned", f"{snum}_{name}")
    meta5 = read_meta_robust(os.path.join(base5, "metadata.csv"))
    metaF = read_meta_robust(os.path.join(baseF, "metadata.csv"))
    score_cols5 = list(meta5.columns[-6:])
    score_colsF = list(metaF.columns[-6:])
    metaF_by_idx = {int(r.csv_index): r for _, r in metaF.iterrows()}

    for csv_idx in range(50):
        r5 = meta5[meta5["csv_index"] == csv_idx].iloc[0]
        f5 = os.path.join(base5, "epochs", r5["edf_filename"])
        try:
            raw5 = mne.io.read_raw_edf(f5, preload=True, verbose="error")
            d5 = raw5.get_data() * 1e6
            ch5 = raw5.ch_names
            assert ch5[:20] == EEG_FILES, f"{sid} 5秒版通道布局异常"
            n5 = d5.shape[1]
            d5 = d5[:, :min(int(5.0 * SFREQ), n5)]
            stimu5 = d5[ch5.index("Stimu")]
            stim_ok5 = stimu5[:int(0.5 * SFREQ)].max() >= 0.5
            feat5, bad5 = extract_features(d5, ch5, stim_ok5)
            if feat5 is None:
                problems.append((sid, csv_idx, "5秒", "太短"))
                continue
            row = dict(subject=sid, subject_num=int(snum), 
                       list_id=f"list{(int(snum)-1)//3+1:02d}",
                       csv_index=csv_idx, version="5s")
            row.update({
                "image_name": r5["image_name"],
                "image_relpath": r5["image_relpath"],
                "image_category": r5["image_category"],
            })
            for k, d in enumerate(DIMS):
                row[d] = float(r5[score_cols5[k]])
            row.update({f"feat_{k}": v for k, v in feat5.items()})
            rows.append(row)
        except Exception as e:
            problems.append((sid, csv_idx, "5秒", str(e)))

        if csv_idx in metaF_by_idx:
            rF = metaF_by_idx[csv_idx]
            fF = os.path.join(baseF, "epochs", rF["edf_filename"])
            try:
                rawF = mne.io.read_raw_edf(fF, preload=True, verbose="error")
                dF = rawF.get_data() * 1e6
                chF = rawF.ch_names
                assert chF[:20] == EEG_FILES, f"{sid} 全段版通道布局异常"
                nF = dF.shape[1]
                dF = dF[:, :min(int(float(rF["duration_sec"]) * SFREQ), nF)]
                stimuF = dF[chF.index("Stimu")]
                stim_okF = stimuF[:int(0.5 * SFREQ)].max() >= 0.5
                featF, badF = extract_features(dF, chF, stim_okF)
                if featF is None:
                    problems.append((sid, csv_idx, "全段", "太短"))
                    continue
                row = dict(subject=sid, subject_num=int(snum), 
                           list_id=f"list{(int(snum)-1)//3+1:02d}",
                           csv_index=csv_idx, version="full")
                row.update({
                    "image_name": rF["image_name"],
                    "image_relpath": rF["image_relpath"],
                    "image_category": rF["image_category"],
                    "duration_sec": float(rF["duration_sec"]),
                    "RT_sec": max(float(rF["duration_sec"]) - 5.0, 0.0),
                    "is_estimated": bool(rF["is_estimated"]),
                })
                for k, d in enumerate(DIMS):
                    row[d] = float(rF[score_colsF[k]])
                row.update({f"feat_{k}": v for k, v in featF.items()})
                rows.append(row)
            except Exception as e:
                problems.append((sid, csv_idx, "全段", str(e)))
        else:
            problems.append((sid, csv_idx, "全段", "metadata中缺失(该被试全段版无此epoch)"))

    print(f"{sid} 完成", flush=True)

df = pd.DataFrame(rows)
df = df.sort_values(["subject_num", "version", "csv_index"]).reset_index(drop=True)
df.to_csv(os.path.join(ANALYSIS, "dataset_master.csv"), index=False, encoding="utf-8-sig")
print(f"\n数据集: {len(df)} 行")
print(df.groupby("version").size())
print("\n问题记录:")
for p in problems:
    print("  ", p)
print("\n坏epoch统计:")
print(df[df["feat_bad_epoch"]].groupby(["subject", "version"]).size().to_string())
print("\nStimu触发缺失统计(epoch开头0.5s无触发):")
print(df[~df["feat_stimu_ok"]].groupby(["subject", "version"]).size().to_string())
print("\n特征缺失率(前20):")
miss = df[[c for c in df.columns if c.startswith("feat_")]].isna().mean().sort_values(ascending=False)
print(miss.head(20).to_string())
LOG.close()

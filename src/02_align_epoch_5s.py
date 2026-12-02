try:
    from config import DATA_ROOT, RAW_DIR, PROJECT_ROOT, IMAGE_LIST_DIR, STIMULI_SOURCE_DIR
except ImportError:
    raise SystemExit("[config] copy config.example.py to config.py and fill in the paths")


import mne
import pandas as pd
import numpy as np
from pathlib import Path
import os


def align_and_export_edfs(edf_path, csv_path, output_dir):
    """
    对齐EEG和图片，导出每个epoch为独立的EDF文件
    从Trigger 1（图片开始）截取固定5秒的脑电数据

    如果第一个Trigger 1丢失，用第一个Trigger 2 - 最长反应时间估算
    """

    output_dir = Path(output_dir)
    epochs_dir = output_dir / 'epochs'
    epochs_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'=' * 60}")
    print(f"处理: {Path(edf_path).name}")
    print('=' * 60)

    # 1. 读取评分CSV
    scores = pd.read_csv(csv_path, encoding='utf-8-sig')
    n_csv = len(scores)
    print(f"✓ 读取CSV: {n_csv} 张图片")

    # 2. 读取EDF
    raw = mne.io.read_raw_edf(edf_path, preload=True, stim_channel='Stimu')
    sfreq = raw.info['sfreq']
    print(f"✓ 读取EDF: 采样率={sfreq:.1f} Hz, 通道数={len(raw.ch_names)}")
    print(f"  刺激通道: Stimu")

    # 3. 提取事件
    events = mne.find_events(raw, stim_channel='Stimu', shortest_event=1)
    print(f"✓ 找到 {len(events)} 个事件")

    unique_events = np.unique(events[:, 2])
    print(f"  事件值: {unique_events}")

    for val in unique_events:
        count = np.sum(events[:, 2] == val)
        print(f"    Trigger {val}: {count} 次")

    # 4. 筛选Trigger 1 和 Trigger 2
    trigger1_events = events[events[:, 2] == 1]
    trigger2_events = events[events[:, 2] == 2]

    n_trigger1 = len(trigger1_events)
    n_trigger2 = len(trigger2_events)

    print(f"\n✓ Trigger 1 (图片开始): {n_trigger1} 个")
    print(f"✓ Trigger 2 (评分提交): {n_trigger2} 个")

    trigger1_times = trigger1_events[:, 0] / sfreq
    trigger2_times = trigger2_events[:, 0] / sfreq

    # 5. 处理第一个Trigger 1丢失的情况（完整保留50张）
    if n_trigger1 == n_csv - 1 and n_trigger2 == n_csv:
        print(f"\n⚠ 检测到第1个Trigger 1丢失")
        print(f"   Trigger 1: {n_trigger1} 个, Trigger 2: {n_trigger2} 个, CSV: {n_csv} 张")
        print(f"   将用 tmax 估算第1张的 Trigger 1，保留全部{n_csv}张图片")

        # ===== 正确配对第2-50张图片 =====
        # 第i张图片（i从2开始）的时长 = T2_i - T1_{i-1}
        durations = []
        for i in range(1, len(trigger2_times)):  # i从1开始对应第2张
            duration = trigger2_times[i] - trigger1_times[i - 1]
            if 1.0 < duration < 60.0:  # 过滤异常值
                durations.append(duration)

        if len(durations) > 0:
            tmax = max(durations)
            print(f"\n   第2-50张图片的反应时间统计:")
            print(f"   有效配对数量: {len(durations)}")
            print(f"   最长反应时间 (tmax): {tmax:.2f} 秒")
            print(f"   最短反应时间: {min(durations):.2f} 秒")
            print(f"   平均反应时间: {np.mean(durations):.2f} 秒")

            # 估算第1个Trigger 1 = 第1个Trigger 2 - tmax
            first_trigger2_time = trigger2_times[0]
            estimated_trigger1 = first_trigger2_time - tmax

            print(f"\n   第1个Trigger 2时间: {first_trigger2_time:.3f}s")
            print(f"   估算第1个Trigger 1: {estimated_trigger1:.3f}s")

            # 构建完整的 trigger1_times 列表（50个）
            # 第1个：估算值；第2-50个：真实的 Trigger 1
            complete_trigger1_times = np.insert(trigger1_times, 0, estimated_trigger1)
            n_trigger1 = len(complete_trigger1_times)
            print(f"   ✅ 补齐后Trigger 1数量: {n_trigger1} (与CSV一致)")

            # 标记第1个是估算的
            is_first_estimated = True
        else:
            print("   ⚠ 无法计算反应时间，使用默认6秒估算")
            estimated_trigger1 = trigger2_times[0] - 6.0
            complete_trigger1_times = np.insert(trigger1_times, 0, estimated_trigger1)
            n_trigger1 = len(complete_trigger1_times)
            is_first_estimated = True
    else:
        # 正常情况下，Trigger 1数量与CSV一致
        complete_trigger1_times = trigger1_times
        is_first_estimated = False

    # 6. 确定最终使用的 trigger1_times
    trigger1_times = complete_trigger1_times
    n_pairs = min(len(trigger1_times), n_csv)  # 应该等于 n_csv

    print(f"\n✓ 最终Trigger 1数量: {len(trigger1_times)}")
    print(f"✓ CSV图片数量: {n_csv}")
    print(f"✓ 可配对的图片数量: {n_pairs}")

    if n_pairs != n_csv:
        print(f"⚠ 警告: 可配对数量({n_pairs})与CSV数量({n_csv})不一致")

    # 7. 固定截取时长
    FIXED_DURATION = 5.0
    print(f"\n✓ 固定截取时长: {FIXED_DURATION} 秒")

    # 8. 导出每个epoch（从Trigger 1 截取5秒）
    metadata = []
    exported_count = 0

    print(f"\n开始裁剪 {n_pairs} 个epoch（从图片开始截取{FIXED_DURATION}秒）...")
    print("-" * 60)

    for i in range(n_pairs):
        t_start = trigger1_times[i]
        t_end = t_start + FIXED_DURATION

        # 检查是否超出EDF范围
        if t_end > raw.times[-1]:
            print(f"  [{i + 1:03d}/{n_pairs}] 跳过: 超出EDF时长 (t_end={t_end:.3f}s > {raw.times[-1]:.3f}s)")
            continue

        # 切取数据（从t_start到t_start+5秒）
        epoch_raw = raw.copy().crop(t_start, t_end)
        edf_filename = f"epoch_{exported_count:03d}.edf"
        edf_fullpath = epochs_dir / edf_filename

        # 标记是否为估算（只有第1张是估算）
        is_estimated = (i == 0 and is_first_estimated)

        try:
            epoch_raw.export(str(edf_fullpath), fmt='edf', overwrite=True)
            estimated_str = " (估算)" if is_estimated else ""
            print(f"  [{i + 1:03d}/{n_pairs}] 已保存: {edf_filename}{estimated_str} "
                  f"(T1: {t_start:.3f}s, 时长: {FIXED_DURATION:.1f}s)")
        except Exception as e:
            print(f"  [{i + 1:03d}/{n_pairs}] 保存失败: {e}")
            continue

        # 提取图片信息
        img_path = str(scores.iloc[i, 0])
        img_name = os.path.basename(img_path)

        categories = ['工业用地', '生态绿地', '农田', '居住用地', '商业用地']
        category = '未知'
        for cat in categories:
            if cat in img_path:
                category = cat
                break

        ratings = scores.iloc[i, 1:7].values

        metadata.append({
            'epoch_id': exported_count,
            'csv_index': i,
            'image_name': img_name,
            'image_relpath': os.path.join(category, img_name),
            'image_category': category,
            'trigger1_time_sec': t_start,
            'trigger2_time_sec': t_end,  # 实际上是 t_start + 5秒
            'duration_sec': FIXED_DURATION,
            'is_estimated': is_estimated,  # 只有第1张为True
            'edf_filename': edf_filename,
            'eeg_file_path': edf_filename,
            '富有': ratings[0],
            '安全': ratings[1],
            '活泼': ratings[2],
            '美丽': ratings[3],
            '无聊': ratings[4],
            '压抑': ratings[5]
        })
        exported_count += 1

    # 9. 保存metadata
    metadata_df = pd.DataFrame(metadata)
    metadata_csv_path = output_dir / 'metadata.csv'
    metadata_df.to_csv(metadata_csv_path, index=False, encoding='utf-8-sig')
    print(f"\n✓ 元数据已保存: {metadata_csv_path}")

    # 10. 生成报告
    if len(metadata) > 0:
        n_estimated = metadata_df['is_estimated'].sum()

        report = f"""
============================================================
EEG与图片对齐报告（固定5秒截取）
============================================================
被试: {Path(edf_path).stem}
原始EDF: {Path(edf_path).name}

采样率: {sfreq:.1f} Hz
刺激通道: Stimu

触发统计:
  总事件: {len(events)}
  Trigger 1 (图片开始): {n_trigger1}
  Trigger 2 (评分提交): {n_trigger2}

导出统计:
  CSV图片数: {n_csv}
  实际导出: {len(metadata)} 个EDF文件
  估算epoch数: {n_estimated} 个（第1张）
  固定截取时长: {FIXED_DURATION} 秒

各类别图片数量:
{metadata_df['image_category'].value_counts().to_string()}
============================================================
"""
    else:
        report = "没有导出任何数据！请检查Trigger"

    report_path = output_dir / 'alignment_report.txt'
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write(report)
    print(f"✓ 报告已保存: {report_path}")

    print(f"\n✅ 完成！共导出 {len(metadata)} 个EDF文件到: {epochs_dir}")
    return metadata_df


def batch_process(data_dir, output_base_dir):
    """
    批量处理所有被试的EEG数据
    """
    data_dir = Path(data_dir)
    output_base_dir = Path(output_base_dir)
    output_base_dir.mkdir(parents=True, exist_ok=True)

    # 查找所有EDF文件
    edf_files = list(data_dir.glob("*.edf"))
    print(f"找到 {len(edf_files)} 个EDF文件")

    # 对每个EDF文件，查找对应的CSV文件
    for edf_path in edf_files:
        # 从EDF文件名提取被试编号
        # 例如: (101062501)01(S01)(1359s).edf -> 01
        import re
        match = re.search(r'\)(\d{2})\(', edf_path.name)
        if match:
            subject_id = match.group(1)
        else:
            # 如果没有匹配，尝试其他模式
            subject_id = edf_path.stem.split('(')[-1].split(')')[0] if '(' in edf_path.stem else edf_path.stem[:2]

        # 查找对应的CSV文件
        # 模式1: scores_01_101062501.csv
        csv_candidates = list(data_dir.glob(f"scores_{subject_id}_*.csv"))
        if not csv_candidates:
            # 模式2: 01_101062501_scores.csv
            csv_candidates = list(data_dir.glob(f"{subject_id}_*_scores.csv"))
        if not csv_candidates:
            # 模式3: 直接匹配被试编号
            csv_candidates = list(data_dir.glob(f"*{subject_id}*.csv"))

        if not csv_candidates:
            print(f"⚠ 未找到被试 {subject_id} 的CSV文件，跳过")
            continue

        csv_path = csv_candidates[0]

        # 创建输出目录
        subject_name = csv_path.stem.replace(f"scores_{subject_id}_", "").replace(f"{subject_id}_", "").replace(
            "_scores", "")
        output_dir = output_base_dir / f"{subject_id}_{subject_name}"

        print(f"\n处理被试: {subject_id} ({subject_name})")
        print(f"EDF: {edf_path.name}")
        print(f"CSV: {csv_path.name}")
        print(f"输出: {output_dir}")

        try:
            align_and_export_edfs(str(edf_path), str(csv_path), str(output_dir))
        except Exception as e:
            print(f"❌ 处理失败: {e}")
            continue


if __name__ == "__main__":
    # ===== 方式1: 单个被试测试 =====
    # align_and_export_edfs(
    #     edf_path=os.path.join(RAW_DIR, "(101062501)01(S01)(1359s).edf"),
    #     csv_path=os.path.join(RAW_DIR, "scores_01_101062501.csv"),
    #     output_dir=os.path.join(DATA_ROOT, "aligned 5s", "01_101062501")
    # )

    # ===== 方式2: 批量处理所有被试 =====
    batch_process(
        data_dir=DATA_ROOT,
        output_base_dir=os.path.join(DATA_ROOT, "aligned 5s")
    )
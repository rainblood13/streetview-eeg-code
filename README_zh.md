# 北京城市功能区街景多模态生理数据集 · 处理与分析代码

配套 ScienceDB 数据集《北京城市功能区街景感知的多模态生理数据集》的代码。

## 脚本

- `01_generate_image_lists.py`：从街景图库生成 list01–list06 六组平衡刺激列表
- `02_align_epoch_full.py`：按 Stimu 触发通道对齐连续 EDF 与评分 CSV，导出完整试次
- `02_align_epoch_5s.py`：同上，导出每试次前 5 秒观看期
- `03_build_features.py`：提取频段功率、FAA、ECG/EOG/EMG 特征，生成 `dataset_master.csv`
- `04_eeg_scores.py`：试次级脑电与六维评分
- `05_image_level.py`：图片水平聚合、分半信度、跨列表复现
- `06_semantic.py`：Cityscapes 语义构成与评分/脑电
- `07_ml_predict.py`：用生理特征预测评分

## 使用

1. 从 ScienceDB 下载并解压数据集；
2. 复制 `config.example.py` 为 `config.py`，填写 `DATA_ROOT`、`RAW_DIR`、`STIMULI_SOURCE_DIR`、`IMAGE_LIST_DIR`；
3. `pip install -r requirements.txt`；
4. 按编号顺序运行脚本。

被试编号已匿名化为 `<序号>_<学号>`（如 `01_101062501`），仓库中不含任何被试姓名。
图片类别目录名为中文，文件为 UTF-8 编码，Linux 下请使用 UTF-8 locale。

# Street-view EEG dataset: processing and analysis code

Code accompanying the dataset **"Multimodal physiological responses to street views of five urban
functional areas in Beijing"**, archived on ScienceDB (DOI to be added).

## Contents

| File | Purpose |
| --- | --- |
| `01_generate_image_lists.py` | Build the six balanced image lists (list01-list06) from the street-view library |
| `02_align_epoch_full.py` | Align continuous EDF with rating CSV using the Stimu trigger channel, export full-trial epochs |
| `02_align_epoch_5s.py` | Same alignment, exporting the first 5 s of each trial (viewing period) |
| `03_build_features.py` | Extract EEG band power, FAA, ECG/EOG/EMG features and assemble `dataset_master.csv` |
| `04_eeg_scores.py` | Trial-level EEG vs. six perceptual ratings |
| `05_image_level.py` | Image-level aggregation, split-half reliability, cross-list replication |
| `06_semantic.py` | Cityscapes semantic composition vs. ratings and EEG |
| `07_ml_predict.py` | Predicting ratings from physiological features |

## Requirements

Python 3.9+. Install with:

```bash
pip install -r requirements.txt
```

## Setup

1. Download the dataset from ScienceDB and unzip it.
2. Copy the template and edit the paths:

```bash
cp config.example.py config.py
```

3. Fill in `DATA_ROOT` (unzipped dataset root), `RAW_DIR` (the 18 continuous EDF recordings plus
   the rating CSVs), `STIMULI_SOURCE_DIR` (the street-view image library) and `IMAGE_LIST_DIR`.

## Pipeline

```bash
python 01_generate_image_lists.py
python 02_align_epoch_full.py
python 02_align_epoch_5s.py
python 03_build_features.py
python 04_eeg_scores.py
```

Epochs are written to `aligned/` and `aligned 5s/`, one directory per subject
(`01_101062501`, `02_101062502`, ...). These correspond to `data/epochs/full` and `data/epochs/5s`
in the published archive.

## Notes on anonymisation

Subject IDs are anonymised: local directories are named `<index>_<student-id>`
(e.g. `01_101062501`), and no participant name appears anywhere in this repository.
Folder names for image categories are Chinese (农田, 商业用地, 居住用地, 工业用地, 生态绿地);
the files are UTF-8 encoded, so use a UTF-8 locale when working on Linux.

## Data availability

Dataset: ScienceDB, DOI `<to be added>`
Raw continuous recordings are not redistributed; the archive provides per-trial epochs and
derived physiological features.

## License

MIT

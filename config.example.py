# -*- coding: utf-8 -*-
"""Path configuration. Copy this file to config.py and edit the values."""

# Root of the unzipped dataset (contains epochs/full, epochs/5s, image_lists, features)
DATA_ROOT = r"D:\data\streetview-eeg"

# Directory holding the 18 continuous EDF recordings and the per-subject rating CSVs
RAW_DIR = r"D:\data\raw_edf"

# Working root for intermediate outputs and figures
PROJECT_ROOT = r"D:\work\streetview-eeg"

# Where the generated image lists are written
IMAGE_LIST_DIR = r"D:\work\streetview-eeg\image_lists"

# Source street-view image library, one sub-folder per functional area
STIMULI_SOURCE_DIR = r"D:\data\stimuli_source"

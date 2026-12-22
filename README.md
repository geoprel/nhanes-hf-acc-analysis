This Github repo is designed to recapitulate the findings of the heart failure (HF) accelerometry (ACC) biomarker characterization project, which uses data from the National Health and Nutrition Examination Survey (NHANES).

Clone this repo and follow the steps below. Path constants live in [`repo_paths.py`](repo_paths.py) (Python) and [`repo_paths.R`](repo_paths.R) (R plotters). Run notebooks with the working directory set to the notebook’s folder (default in Jupyter / VS Code).

## 1. NHANES public-use files

Run [`notebooks/download_nhanes.ipynb`](notebooks/download_nhanes.ipynb) to download mortality, demographic, and related files into [`data/`](data/), and to build the HF participant list.

## 1.1 Raw 80 Hz ACC (external)

Raw accelerometry is **not** stored in this repository. Download and extract participant data from:

- 2011–2012: https://ftp.cdc.gov/pub/pax_g/
- 2013–2014: https://ftp.cdc.gov/pub/pax_h/

Download HF participants (see `data/HF_SEQN.csv` after step 1). Point the pipeline at that folder using either:

- Environment variable `NHANES_RAW_ACC_DIR` (absolute path to the folder containing per-participant ACC files), or
- Default location: `external/nhanes_acc/` at the repo root (create the folder and place extracted data there).

## 2. Feature extraction

### 2.1 PhysioNet features

Minute-level activity counts, MIMS, and step counts (RF and SSL) from Lily Koffman and John Muschelli: https://physionet.org/content/minute-level-step-count-nhanes/1.0.2/

Run [`notebooks/download_physionet.ipynb`](notebooks/download_physionet.ipynb) to download the files into [`feature_extraction/physionet-data/`](feature_extraction/physionet-data/).

Then run [`feature_extraction/timeseries_features/physionet-feature-extraction.ipynb`](feature_extraction/timeseries_features/physionet-feature-extraction.ipynb). This writes a person-level CSV under `feature_extraction/timeseries_features/` called `acc_physionet_features.csv` and also saves the list HF_SEQN_sufficient_wear.csv in the data folder, which is called by later notebooks (HF participant ID list with sufficient ACC wear time).

### 2.2 Raw ACC features (ENMO, SVM, MAD)

Run [`feature_extraction/raw_acc_features/raw_acc_feature_extract.ipynb`](feature_extraction/raw_acc_features/raw_acc_feature_extract.ipynb) after configuring `NHANES_RAW_ACC_DIR` or `external/nhanes_acc/` (where you saved the raw triaxial ACC data in step 1.1). Outputs go to `feature_extraction/raw_acc_features/output/`.

### 2.3 Metadata

Run [`feature_extraction/metadata/metadata_dataset_prep.ipynb`](feature_extraction/metadata/metadata_dataset_prep.ipynb) to build `metadata.csv` and `mortality_df.csv` in `feature_extraction/metadata/`.

### 2.4 Reliability data prep

1. [`feature_extraction/reliability/daily_variable_feature_extraction.ipynb`](feature_extraction/reliability/daily_variable_feature_extraction.ipynb) — PhysioNet-based daily metrics → `feature_extraction/reliability/data/`
2. [`feature_extraction/reliability/daily_variable_feature_extraction_raw.ipynb`](feature_extraction/reliability/daily_variable_feature_extraction_raw.ipynb) — raw ACC daily metrics (requires raw feature parquets)
3. [`feature_extraction/reliability/missing_data.ipynb`](feature_extraction/reliability/missing_data.ipynb) — missingness / wear masks for reliability analyses

## 3. Survival analysis

Notebooks under [`survival/acm/`](survival/acm/) (all-cause mortality) and [`survival/cv/`](survival/cv/) (cardiovascular mortality) read features and metadata via `repo_paths`. Summary tables are written to `survival/acm/results/` and `survival/cv/results/` (gitignored; created when you run the notebooks).

Optional: `python survival/acm/run_all_survival_notebooks.py` and `python survival/cv/run_all_survival_notebooks.py` to execute the full notebook sets.

### 3.1 Fine-Gray Subdistribution Hazard Models

Python doesn't have the best packages for Fine-Gray analysis to assess competing risks. For this sensitivity analysis to assess the competing risk of non-CV mortality, we use R files in `/survival/cv/` called `fine-gray-models.Rmd` and `fine-gray-support.R`. Run the .Rmd file in RStudio.

## 4. Figures (R)

After survival notebooks have populated `results/`, knit the R Markdown files in [`plotter/`](plotter/) (they source `repo_paths.R`). Reliability figures and ICC workflows are in [`reliability-analysis/`](reliability-analysis/).
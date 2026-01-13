# Protein Sequence Classifier

A Python-based pipeline for protein sequence classification using feature extraction, redundancy reduction, feature transformation, and AutoGluon tabular models. Designed for fast training with minimal configuration while supporting end-to-end training and prediction for Kaggle-style datasets.

## Table of Contents

- [Features](#features)
- [Requirements](#requirements)
- [Installation](#installation)
- [Usage](#usage)
  - [Training](#training)
  - [Prediction](#prediction)
  - [Train and Predict](#train-and-predict)
- [Input File Format](#input-file-format)
- [Output File Format](#output-file-format)
- [Feature Extraction](#feature-extraction)
- [Feature Transformation](#feature-transformation)
- [Model Training](#model-training)
- [Kaggle Submission](#kaggle-submission)
- [Examples](#examples)
- [Troubleshooting](#troubleshooting)
- [Notes](#notes)

## Features

- **Redundancy Reduction**: Removes highly similar sequences via CD-HIT clustering
- **Feature Extraction**: Supports multiple feature types including AAC, ATC, BTC, PCP, RRI, DDR, SEP, SER, SPC, and CTC using Pfeature
- **Feature Transformation**: Low variance filtering, normalization (StandardScaler), and optional SelectKBest feature selection
- **AutoGluon Integration**: Rapid tabular model training with medium-quality preset, minimal bagging, and no stacking for speed
- **End-to-End Pipeline**: Train, transform, predict, and generate Kaggle-ready submission CSVs
- **Caching**: Automatic feature caching to speed up repeated runs

## Requirements

- **Python**: 3.8 or higher
- **Packages**:
  - numpy
  - pandas
  - scikit-learn
  - joblib
  - autogluon
  - Pfeature
  - cd-hit (command-line tool)

## Installation

### Step 1: Clone the Repository

```bash
git clone https://github.com/yourusername/protein-classifier.git
cd protein-classifier
```

### Step 2: Install Python Dependencies

```bash
pip install -r requirements.txt
```

If you don't have a `requirements.txt`, install manually:

```bash
pip install numpy pandas scikit-learn joblib autogluon pfeature
```

### Step 3: Install CD-HIT

**Linux / Ubuntu:**
```bash
sudo apt-get install cd-hit
```

**macOS:**
```bash
brew install cd-hit
```

**Windows:**
Download from [CD-HIT GitHub](https://github.com/weizhongli/cdhit) or use WSL

## Usage

### Training

Train a new model with fresh feature computation:

```bash
python protein_classifier.py --train train.csv --model my_model
```

With optional time budget (in seconds):

```bash
python protein_classifier.py --train train.csv --model my_model --time 1200
```

**Parameters:**
- `--train`: Path to training CSV file (required for training)
- `--model`: Directory to save the trained model (required)
- `--time`: Time budget for AutoGluon training in seconds (default: 600)

### Prediction

Generate predictions on a test CSV using a trained model:

```bash
python protein_classifier.py --test test.csv --model my_model --output submission.csv
```

**Parameters:**
- `--test`: Path to test CSV file (required for prediction)
- `--model`: Directory containing the trained model (required)
- `--output`: Output CSV file path (default: `submission.csv`)

### Train and Predict

Perform both training and prediction in a single command:

```bash
python protein_classifier.py --train train.csv --test test.csv --model my_model --output submission.csv
```

Combine all parameters for end-to-end processing.

## Input File Format

### Training CSV

Must contain two columns:

| # Sequence | Label |
|------------|-------|
| MKVLWAALLV | 1 |
| ACDEFGHIKL | 0 |
| LMNPQRSTWV | 1 |

- **# Sequence**: Protein sequence (single letter amino acid codes)
- **Label**: Binary class label (1/0 or positive/negative)

### Test CSV

Must contain two columns:

| # ID | Sequence |
|------|----------|
| 1    | MKVLWAALL |
| 2    | ACDEFGHIK |
| 3    | LMNPQRST  |

- **# ID**: Unique identifier for each sample
- **Sequence**: Protein sequence (note: space before "Sequence" in column name)

## Output File Format

### Submission CSV

Generated output for Kaggle submission:

| # ID | Label |
|------|-------|
| 1    | 0.872 |
| 2    | 0.134 |
| 3    | 0.756 |

- **# ID**: Sample identifier from test set
- **Label**: Predicted probability for the positive class (range: 0–1)
- Fully compatible with Kaggle submission requirements

## Feature Extraction

The pipeline supports multiple feature types from Pfeature:

| Feature | Description |
|---------|-------------|
| **AAC** | Amino Acid Composition - fraction of each amino acid |
| **ATC** | Atomic Composition - atomic properties of protein |
| **BTC** | Bonding Properties - chemical bonding characteristics |
| **PCP** | Physicochemical Properties - physical/chemical traits |
| **RRI** | Relative Residue Influence - positional influence metrics |
| **DDR** | Distance Difference Representation - sequential patterns |
| **SEP** | Structural Element Properties - secondary structure features |
| **SER** | Sequence Entropy Representation - information content |
| **SPC** | Subsequence Composition - n-gram frequencies |
| **CTC** | Composition Transition Distribution - positional transitions |

Feature matrices are automatically cached as CSV files to accelerate repeated runs and prevent redundant computation.

## Feature Transformation

The pipeline applies the following transformation steps:

1. **VarianceThreshold**: Removes features with very low variance across samples
2. **StandardScaler**: Normalizes all features to zero mean and unit variance
3. **SelectKBest** (optional): When training labels are provided, selects the top 500 most discriminative features using F-statistic

The transformation pipeline is saved as `_transformers.pkl` alongside the model for consistent processing during prediction.

## Model Training

The pipeline uses AutoGluon's TabularPredictor with optimized settings:

- **Preset**: Medium-quality (balanced speed and accuracy)
- **Bagging**: Minimal bagging for faster training
- **Stacking**: Disabled for speed
- **Time Budget**: Configurable via `--time` parameter (default: 600 seconds)
- **Output**: Trained model saved to specified directory

### Training Configuration

```python
# Default settings (adjustable via CLI)
time_budget = 600  # seconds
preset_quality = "medium"
num_bag_folds = 1  # minimal bagging
```

## Kaggle Submission

The pipeline automates the submission workflow:

1. **Parse Test Data**: Reads test CSV with ID and Sequence columns
2. **Feature Generation**: Computes features using Pfeature
3. **Redundancy Reduction**: Removes similar sequences via CD-HIT
4. **Apply Transformation**: Uses cached transformation pipeline from training
5. **Prediction**: Generates probability predictions using the trained model
6. **Export**: Saves results as Kaggle-compatible CSV with ID and Label columns

## Examples

### Example 1: Train a Model

```bash
python protein_classifier.py --train data/train.csv --model models/protein_model --time 900
```

Expected output:
```
Loading training data...
Extracting features...
Reducing redundancy via CD-HIT...
Applying feature transformations...
Training AutoGluon model...
Model saved to models/protein_model/
```

### Example 2: Make Predictions

```bash
python protein_classifier.py --test data/test.csv --model models/protein_model --output predictions.csv
```

Expected output:
```
Loading test data...
Extracting features...
Applying feature transformations...
Generating predictions...
Predictions saved to predictions.csv
```

### Example 3: End-to-End Workflow

```bash
python protein_classifier.py \
  --train data/train.csv \
  --test data/test.csv \
  --model models/protein_model \
  --output kaggle_submission.csv \
  --time 1200
```

## Troubleshooting

### CD-HIT Not Found Error

Ensure CD-HIT is properly installed and in your system PATH:

```bash
# Check if CD-HIT is installed
which cd-hit
```

If not found, reinstall using your package manager.

### Import Errors

Reinstall all dependencies:

```bash
pip install --upgrade numpy pandas scikit-learn joblib autogluon pfeature
```

### Memory Issues

For large datasets, consider:
- Reducing the time budget with `--time` parameter
- Using a machine with more RAM
- Processing sequences in batches

### Feature Dimension Mismatch

This occurs when test features don't match training features. The pipeline includes warnings for this. Ensure:
- Test sequences are similar in length/composition to training sequences
- Feature extraction settings are consistent

### Low Model Performance

Try:
- Increasing time budget for AutoGluon training
- Collecting more training data
- Checking sequence quality and labeling accuracy
- Experimenting with different feature types

## Notes

- **CD-HIT Requirement**: Ensure CD-HIT is installed for sequence clustering and redundancy reduction
- **Caching**: Feature matrices are cached automatically; set `cache_enabled=True` for repeated runs
- **Warnings**: The pipeline warns about inconsistent sequences and dimension mismatches—check these carefully
- **Kaggle Optimization**: Designed specifically for rapid prototyping on Kaggle protein sequence datasets
- **Reproducibility**: Use consistent parameter settings across training and prediction runs
- **Model Portability**: Saved models include transformation pipelines, enabling seamless prediction on new data

## Performance Tips

1. **Increase Training Time**: Use `--time 1800` or higher for better model quality
2. **Feature Selection**: The pipeline automatically selects top 500 features; adjust if needed
3. **Data Quality**: Clean sequences and verify labels before training
4. **Batch Processing**: For very large datasets, consider splitting and ensemble approaches

## File Structure

```
protein-classifier/
├── protein_classifier.py      # Main script
├── requirements.txt           # Dependencies
├── README.md                  # This file
├── data/
│   ├── train.csv
│   └── test.csv
├── models/
│   └── protein_model/         # Trained model directory
└── output/
    └── submission.csv         # Predictions
```

## License

This project is provided as-is for educational and research purposes.

## Contributing

Contributions are welcome! Please submit issues and pull requests to improve the classifier.

---

**Ready to classify proteins? Start with the [Usage](#usage) section!** 🧬
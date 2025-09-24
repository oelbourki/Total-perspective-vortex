# Pipeline Testing Guide

This guide shows you how to test all available pipelines to find the best performing one for your EEG BCI system.

## Available Testing Scripts

### 1. Quick Pipeline Test (`quick_pipeline_test.py`)
**Fast testing of all 30 pipeline combinations on a single subject.**

```bash
python quick_pipeline_test.py
```

**What it does:**
- Tests 30 different pipeline combinations
- Uses Subject 1, Experiment: imagery_vs_action__feets
- Provides detailed performance metrics
- Shows top 10 and bottom 5 pipelines
- Analyzes performance by component type

**Results from latest test:**
- **Best Pipeline**: `bandpower_csp_svm` (78.57% accuracy)
- **Best Feature Extractor**: `advanced` (73.81% average)
- **Best Dimensionality Reducer**: `pca` (75.00% average)
- **Best Classifier**: `lda` (78.57% average)

### 2. Comprehensive Pipeline Test (`test_all_pipelines.py`)
**Thorough testing across multiple subjects and experiments with visualizations.**

```bash
python test_all_pipelines.py
```

**What it does:**
- Tests all pipelines on multiple subjects (1-5)
- Tests on all 4 experiments
- Creates detailed visualizations
- Saves results to JSON
- Provides comprehensive analysis

### 3. Hyperparameter Optimization (`optimize_best_pipeline.py`)
**Optimizes hyperparameters for the best performing pipeline.**

```bash
python optimize_best_pipeline.py
```

**What it does:**
- First runs quick test to find best pipeline
- Then optimizes hyperparameters using RandomizedSearchCV
- Compares optimized vs default performance
- Shows improvement achieved

## Pipeline Combinations Tested

### Feature Extractors:
- `bandpower` - Power spectral density in 8-40Hz bands
- `advanced` - Wavelet transforms + statistical features

### Dimensionality Reducers:
- `csp` - Common Spatial Patterns
- `fast_csp` - Fast Common Spatial Patterns
- `pca` - Principal Component Analysis

### Classifiers:
- `random_forest` - Random Forest
- `svm` - Support Vector Machine
- `lda` - Linear Discriminant Analysis
- `logistic_regression` - Logistic Regression
- `mlp` - Multi-layer Perceptron

## Latest Results Summary

### Top Performing Pipelines:
1. **bandpower_csp_svm** - 78.57% accuracy
2. **bandpower_csp_lda** - 78.57% accuracy
3. **bandpower_csp_lr** - 78.57% accuracy
4. **bandpower_fast_csp_lr** - 78.57% accuracy
5. **bandpower_fast_csp_lda** - 78.57% accuracy

### Performance Insights:
- **Mean Accuracy**: 73.57%
- **Standard Deviation**: 6.54%
- **Range**: 64.29% - 78.57%
- **Best Component Types**:
  - Feature Extractor: `advanced`
  - Dimensionality Reducer: `pca`
  - Classifier: `lda`

## How to Use

### Step 1: Quick Test
```bash
cd /home/agi/Total-perspective-vortex/new_vortex
python quick_pipeline_test.py
```

### Step 2: Optimize Best Pipeline
```bash
python optimize_best_pipeline.py
```

### Step 3: Test on Multiple Subjects
```bash
python test_all_pipelines.py
```

## Customizing Tests

### Test Different Subjects
Edit the `subject_ids` list in the scripts:
```python
subject_ids = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
```

### Test Different Experiments
Edit the `experiments` list:
```python
experiments = [
    "hands_vs_feet__action",
    "hands_vs_feet__imagery", 
    "imagery_vs_action__hands",
    "imagery_vs_action__feets"
]
```

### Test Different Components
Add new pipeline combinations in the `pipelines` list in `quick_pipeline_test.py`.

## Understanding Results

### Accuracy Metrics:
- **Test Accuracy**: Performance on held-out test set (30% of data)
- **CV Mean**: Mean cross-validation score on training data
- **CV Std**: Standard deviation of CV scores
- **Training Time**: Time to train the pipeline

### Best Practices:
1. **Start with quick test** to get overview
2. **Focus on top performers** for detailed analysis
3. **Use hyperparameter optimization** for best pipeline
4. **Validate on multiple subjects** for robustness
5. **Consider training time** for real-time applications

## Troubleshooting

### Common Issues:
1. **Memory errors**: Reduce number of subjects or use smaller test set
2. **Slow performance**: Use `quick_pipeline_test.py` instead of comprehensive test
3. **Import errors**: Make sure you're in the correct directory
4. **Data loading errors**: Check if EEGBCI data is downloaded

### Performance Tips:
- Use `n_jobs=-1` for parallel processing
- Reduce `n_iter` in RandomizedSearchCV for faster optimization
- Use smaller `n_components` for faster training
- Test on fewer subjects initially

## Next Steps

1. **Run quick test** to identify best pipelines
2. **Optimize hyperparameters** for top performers
3. **Test on more subjects** for robustness
4. **Implement best pipeline** in your application
5. **Monitor performance** on new data

The testing framework provides a comprehensive way to find the optimal pipeline for your specific EEG BCI application!




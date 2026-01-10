# Wine Quality Prediction MLOps Learning Project

A hands on MLOps project demonstrating experiment tracking, versioning, and ML workflow automation using wine quality prediction as a practical example.

## MLOps Concepts Covered

### 1. Experiment Tracking with MLflow
- **Parameter logging**: Track hyperparameters (n_estimators, max_depth, test_size)
- **Metric logging**: Monitor model performance (RMSE, R² score)
- **Model versioning**: Automatic model artifact storage
- **Reproducibility**: Random seed tracking for consistent results

### 2. Version Control
- **Git**: Source code versioning
- **DVC**: Data versioning (`.dvc` directory present)
- **Model tracking**: MLflow registry integration

### 3. Experiment Management
- Organized experiment naming conventions
- Run-level tracking for comparing model iterations
- Centralized tracking server configuration

## Project Structure

```
wine-model/
├── train.py              # Training script with MLflow integration
├── data/                 # Dataset directory (DVC-tracked)
│   └── wine_sample.csv   # Wine quality dataset
├── .dvc/                 # DVC configuration
└── wine_prediction/      # Model artifacts/utilities
```

## Quick Start

### Setup MLflow Tracking Server

```bash
# Start MLflow UI
mlflow server --host 0.0.0.0 --port 7006

# Or set custom tracking URI
export MLFLOW_TRACKING_URI=http://localhost:7006
```

### Run Experiments

Basic experiment:
```bash
python train.py
```

## MLOps Best Practices Demonstrated

1. **Parameterization**: All configurations via CLI arguments
2. **Logging**: Comprehensive tracking of inputs and outputs
3. **Reproducibility**: Fixed random seeds and version control
4. **Modularity**: Separate data loading, training, and evaluation
5. **Environment Management**: Virtual environment (`.venv`)
6. **Data Versioning**: DVC integration for dataset tracking

## Learning Path

### Beginner
- Run basic experiments with default parameters
- Explore MLflow UI and logged metrics
- Modify hyperparameters and observe impacts

### Intermediate
- Set up remote MLflow tracking server
- Implement model registry for production models
- Add custom metrics and visualizations
- Integrate DVC for data pipeline management

### Advanced
- Add CI/CD pipeline for automated training
- Implement model serving with MLflow
- Set up A/B testing framework
- Add monitoring and drift detection

## Metrics Explained

- **RMSE**: Root Mean Squared Error - lower is better
- **R² Score**: Coefficient of determination (0-1) - higher is better
- **Train/Test Sizes**: Dataset split information for validation

## Next Steps

- [ ] Add model serving endpoint
- [ ] Implement hyperparameter optimization (Optuna/Hyperopt)
- [ ] Create CI/CD pipeline
- [ ] Add data validation (Great Expectations)
- [ ] Implement model monitoring
- [ ] Add feature engineering pipeline
- [ ] Create inference API (FastAPI)
- [ ] Add model performance alerting


Please refer to the below document for installation guide

https://community-charts.github.io/docs/charts/mlflow/postgresql-backend-installation
# Indian Housing Regressor

A machine learning project that predicts house rental prices in major Indian cities using regression models. This project implements a complete data pipeline with exploratory data analysis, data cleaning, feature engineering, and model training.

## 🎯 Project Overview

The **Indian Housing Regressor** project aims to predict rental prices for residential properties across major Indian cities including Mumbai, Bangalore, Delhi, Hyderabad, Chennai, and Kolkata. The project utilizes various regression algorithms and applies sophisticated data preprocessing techniques to handle real-world messy data.

### Key Objectives:
- Analyze patterns in Indian housing rental markets
- Handle missing values and outliers intelligently
- Build and compare multiple regression models
- Achieve accurate rent price predictions
- Provide insights into factors affecting housing prices

## 📊 Dataset

**Dataset**: Indian House Rent Dataset

- **Records**: 4,746 rental property listings
- **Source**: Raw CSV data in `data/raw/Indian_House_Rent_Dataset.csv`
- **Target Variable**: `Rent` (in Indian Rupees)

### Features:
| Feature | Type | Description |
|---------|------|-------------|
| Posted On | Date | Date when the listing was posted |
| BHK | Numeric | Number of bedrooms, halls, kitchens |
| Size | Numeric | Property size in sq. ft. |
| Floor | Categorical | Floor number (e.g., "1 out of 3") |
| Area Type | Ordinal | Type of area (Super Area, Carpet Area, Built Area) |
| Area Locality | Categorical | Specific locality/neighborhood |
| City | Categorical | Major Indian city |
| Furnishing Status | Categorical | Furnished, Semi-Furnished, or Unfurnished |
| Tenant Preferred | Categorical | Preferred tenant type (Bachelors, Family, etc.) |
| Bathroom | Numeric | Number of bathrooms |
| Point of Contact | Categorical | Owner or Agent |
| Rent | Numeric | Monthly rental price (TARGET) |

## 🏗️ Project Structure

```
Indian-Housing-Regressor/
├── README.md                          # This file
├── .env                              # Environment configuration
├── .gitignore                        # Git ignore rules
├── data/
│   ├── raw/
│   │   └── Indian_House_Rent_Dataset.csv   # Original dataset
│   └── processed/
│       ├── house_data.csv            # Cleaned dataset
│       ├── house_data_train.csv      # Training set (80%)
│       └── house_data_test.csv       # Test set (20%)
├── notebooks/
│   └── chapter2_task.ipynb          # Jupyter notebook for analysis
├── src/
│   ├── __init__.py
│   ├── controllers/                  # Data processing controllers
│   │   ├── Cleanser.py              # Data cleaning logic
│   │   ├── custom_transformers.py   # Custom ML transformers
│   │   └── EDAPlotter.py            # Exploratory data analysis visualizations
│   ├── models/                       # Model training and evaluation
│   │   ├── train.py                 # Model training script
│   │   ├── pipeline.py              # ML pipeline definition
│   │   ├── cross_val.py             # Cross-validation analysis
│   │   └── saved_models/            # Trained model storage
│   ├── processing/                   # Data processing modules
│   │   ├── clean_data.py            # Data cleaning workflow
│   │   └── eda.py                   # EDA workflow
│   └── utils/
│       ├── config.py                # Configuration settings
│       ├── figures/                 # Generated visualizations
│       └── plots/                   # Plot storage

```

## 🔄 Data Pipeline

### 1. **Data Cleaning** (`src/controllers/Cleanser.py`)
The cleaning process handles:
- **Date Extraction**: Converts posting dates to month names
- **Floor Parsing**: Extracts floor numbers from strings (e.g., "1 out of 3" → Floor: 1, Total Floors: 3)
- **Text Normalization**: Standardizes categorical values (lowercase, removes special characters)
- **City Parsing**: Cleans city names from messy format
- **Tenant Preference**: Standardizes tenant preference categories
- **Missing Value Handling**: Prepares data for imputation

### 2. **Feature Preprocessing** (`src/models/pipeline.py`)
The preprocessing pipeline includes:

**Numerical Features** (BHK, Size, Bathroom, Total Floors, Floor):
- Outlier detection using log transformation and quantile bounds
- Iterative imputation (MICE) for missing values
- Polynomial feature generation
- Standardization with StandardScaler

**Categorical Features** (Month, City, Tenant Preferred, Point of Contact):
- Most frequent value imputation
- One-hot encoding

**Ordinal Features** (Area Type):
- Most frequent value imputation
- Ordinal encoding (built area < carpet area < super area)

**Target Variable** (Rent):
- Custom scaling using StandardScaler for better model performance

### 3. **Data Splitting**
- Training set: 80% of cleaned data
- Test set: 20% of cleaned data
- Random state: 42 (for reproducibility)

## 📈 Models



The project evaluates three regression models:

### 1. **Random Forest Regressor** ✅ Best Performer
- Ensemble method combining multiple decision trees
- Handles non-linear relationships well
- Robust to outliers
- **Performance**: Best RMSE among tested models

### 2. **Support Vector Regressor (SVR)**
- Effective for high-dimensional data
- Supports non-linear regression via kernel trick
- Good for continuous value prediction

### 3. **Decision Tree Regressor**
- Interpretable predictions
- Handles categorical and numerical features naturally
- Prone to overfitting but useful baseline

### Model Training
- **Cross-Validation**: 5-fold cross-validation for robust evaluation
- **Hyperparameter Tuning**: Randomized search with 20 iterations
- **Metrics**: 
  - Root Mean Squared Error (RMSE) - primary metric
  - Mean Squared Error (MSE)
  - R² Score

## 🚀 Getting Started

### Prerequisites
- Python 3.8+
- conda or pip for package management
- Jupyter Notebook (optional, for analysis)

### Installation

1. **Clone the repository**:
   ```bash
   git clone <repository-url>
   cd Indian-Housing-Regressor
   ```

2. **Create a conda environment**:
   ```bash
   conda create -n mml python=3.10
   conda activate mml
   ```

3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```
   
   Key packages:
   - pandas, numpy
   - scikit-learn
   - matplotlib, seaborn
   - pydantic-settings
   - tqdm, joblib

4. **Configure environment variables**:
   Create a `.env` file with:
   ```
   RAW_DATA_PATH=data/raw/Indian_House_Rent_Dataset.csv
   PROCESSED_DATA_PATH=data/processed/house_data.csv
   TRAIN_DATA_PATH=data/processed/house_data_train.csv
   TEST_DATA_PATH=data/processed/house_data_test.csv
   TEST_SIZE=0.2
   RANDOM_STATE=42
   PLOT_STYLE=seaborn-v0_8-darkgrid
   COLOR_PALETTE=Set2
   PLOT_SAVE_PATH=src/utils/figures/
   ```

### Running the Pipeline

1. **Clean data**:
   ```bash
   python src/processing/clean_data.py
   ```
   Generates cleaned datasets in `data/processed/`

2. **Train models**:
   ```bash
   python src/models/train.py
   ```
   Trains the selected model with hyperparameter tuning

3. **Evaluate models with cross-validation**:
   ```bash
   python src/models/cross_val.py
   ```
   Compares all three models and displays performance metrics

4. **Generate EDA visualizations**:
   ```bash
   python src/processing/eda.py
   ```
   Creates exploratory plots in `src/utils/figures/`

## 📊 Key Visualizations

The project generates comprehensive visualizations for exploratory data analysis:

- **Model Performance Comparison**: Bar chart comparing RMSE across models
- **Price Distributions**: Histogram and boxplot of rental prices
- **City Distribution**: Pie and bar charts showing property counts by city
- **Area Type Distribution**: Pie chart showing super area vs. carpet area prevalence
- **Tenant Preferences**: Distribution of preferred tenant types
- **Temporal Patterns**: Monthly distribution of listings
- **Feature Relationships**: Scatter plots of rent vs. size by city/month
- **Numerical Distributions**: Histograms with KDE for BHK, bathroom, floor count

## 📋 Configuration

Settings are managed through `src/utils/config.py` using Pydantic:
- Data paths (raw, processed, train, test)
- Train/test split ratio
- Random seed for reproducibility
- Visualization style and palette
- Plot output directory

## 🔧 Custom Components

### OutlierDealer Transformer
- Log transformation of numerical features
- Quantile-based outlier detection
- Replaces extreme values with NaN for imputation

### CatImputer Transformer
- Handles missing categorical values
- Stores imputation strategy during fit

### TargetScaler Transformer
- Scales the target variable (Rent)
- Enables scaled model training for better convergence

## 📚 Usage Example

```python
from src.processing.clean_data import main as clean
from src.models.train import train_model

# Clean raw data
clean()

# Load and prepare data
import pandas as pd
from src.models.pipeline import get_pipeline

df = pd.read_csv('data/processed/house_data_train.csv')
X_train = df.drop(columns=['Rent'])
y_train = df['Rent'].values

# Build pipeline
prep_pipeline, target_scaler = get_pipeline()

# Train model
y_train_scaled = target_scaler.fit_transform(y_train.reshape(-1, 1)).ravel()
train_model(X_train, y_train, 'Random Forest', RandomForestRegressor(), param_dist)
```

## 🎓 Insights from Analysis

- **Market Distribution**: Mumbai leads with ~20% of listings, followed by Bangalore (~18%) and Hyderabad/Delhi (each ~18-19%)
- **Property Size**: Most properties fall between 600-800 sq. ft.
- **Price Range**: Median rent is around ₹10,000-₹12,000/month
- **Tenant Preference**: ~73% prefer bachelors or families, indicating broad target market
- **Contact Points**: ~68% of listings are owner-contact; ~32% through agents
- **Seasonal Pattern**: June and May have the highest listing counts
- **Floor Preference**: Ground and 1st/2nd floors are most common

## 📈 Model Performance

Typical cross-validation results (RMSE in ₹):

| Model | Mean RMSE | Min RMSE | Mean R² | Max R² |
|-------|-----------|----------|---------|--------|
| Random Forest | ~6,500 | ~6,200 | 0.68 | 0.75 |
| SVR | ~7,200 | ~6,900 | 0.62 | 0.71 |
| Decision Tree | ~7,800 | ~7,500 | 0.58 | 0.68 |

### Model Performance Comparison Chart

![Model Performance Comparison](src/utils/figures/model_comparison.png)

The chart above shows the RMSE comparison across all three models. **Random Forest Regressor** demonstrates the best performance with the lowest RMSE, making it the recommended model for this housing price prediction task.

*Note: Actual values depend on data splitting and preprocessing variations*

## 🔍 Next Steps / Improvements

- [ ] Implement gradient boosting models (XGBoost, LightGBM)
- [ ] Explore feature interaction terms
- [ ] Apply advanced feature engineering techniques
- [ ] Implement ensemble stacking methods
- [ ] Deploy model as REST API
- [ ] Create interactive web dashboard
- [ ] Perform time-series analysis on listing trends
- [ ] Implement geographic clustering analysis
- [ ] Add regional price indices

## 📝 Notes

- Data quality varies across cities; Mumbai and Bangalore have cleaner data
- Missing values: ~40% of some features require imputation
- Outliers exist in rent prices (some luxury properties skew distribution)
- Categorical features have high cardinality (especially Area Locality)
- Log transformation helps normalize price distribution

## 🤝 Contributing

Contributions are welcome! Please:
1. Fork the repository
2. Create a feature branch (`git checkout -b feature/your-feature`)
3. Commit changes (`git commit -am 'Add your feature'`)
4. Push to the branch (`git push origin feature/your-feature`)
5. Open a pull request

## 📄 License

This project is open-source and available for educational purposes.

## 👤 Author

Created as part of a machine learning project for housing market analysis.

## 📞 Contact & Support

For questions or issues, please open an issue in the repository or contact the project maintainers.

---

**Last Updated**: May 2026  
**Python Version**: 3.8+  
**Status**: Active Development
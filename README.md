# Iris Flower Classification - ML Fundamentals Project

A comprehensive machine learning project demonstrating fundamental ML concepts using the classic Iris dataset. This project showcases the complete ML pipeline from data exploration through model training and evaluation.

## 🎯 Project Overview

This project implements a classification pipeline to predict iris flower species based on sepal and petal measurements. It demonstrates:

- **Data Exploration & Visualization**: Comprehensive EDA with multiple visualization techniques
- **Preprocessing**: Train-test split and feature scaling
- **Model Training**: Logistic Regression (baseline) and Random Forest (advanced)
- **Evaluation**: Multiple metrics including accuracy, confusion matrices, and classification reports
- **Feature Importance**: Analysis of which features drive predictions

## 📊 Key Results

- **Logistic Regression**: 93.33% accuracy
- **Random Forest**: 90.00% accuracy
- **Most Important Feature**: Petal width (45.83%)
- **5 Comprehensive Visualizations** generated

## 🚀 Quick Start

### Prerequisites

- Python 3.7 or higher
- pip package manager

### Installation

1. Clone this repository:
```bash
git clone https://github.com/prashantpurwar12/iris-ml-project.git
cd iris-ml-project
```

2. Install required packages:
```bash
pip install -r requirements.txt
```

### Running the Project

Execute the main script:
```bash
python iris_ml_project.py
```

This will:
- Load and explore the Iris dataset
- Perform exploratory data analysis
- Train both models
- Generate 5 visualization files
- Display performance metrics

## 📁 Project Structure

```
iris-ml-project/
├── iris_ml_project.py          # Main ML pipeline script
├── requirements.txt             # Project dependencies
├── reflection.md                # Detailed project reflection
├── README.md                    # This file
├── 01_pairplot.png             # Feature relationships visualization
├── 02_eda_analysis.png         # Exploratory data analysis
├── 03_confusion_matrices.png   # Model confusion matrices
├── 04_feature_importance.png   # Random Forest feature importance
└── 05_model_comparison.png     # Model performance comparison
```

## 📈 Visualizations

The project generates 5 comprehensive visualizations:

1. **Pairplot**: Shows relationships between all features colored by species
2. **EDA Analysis**: Correlation heatmap and box plots for each feature
3. **Confusion Matrices**: Side-by-side comparison of both models
4. **Feature Importance**: Random Forest feature importance scores
5. **Model Comparison**: Accuracy and F1-score comparisons

## 🔍 Dataset

**Iris Flower Dataset**
- **Samples**: 150 (50 per species)
- **Features**: 4 numeric measurements
  - Sepal length (cm)
  - Sepal width (cm)
  - Petal length (cm)
  - Petal width (cm)
- **Target**: 3 species (Setosa, Versicolor, Virginica)
- **Source**: Built-in scikit-learn dataset

## 🤖 Models

### Logistic Regression (Baseline)
- Simple, interpretable linear model
- Fast training and prediction
- **Accuracy**: 93.33%

### Random Forest Classifier (Advanced)
- Ensemble of 100 decision trees
- Provides feature importance
- **Accuracy**: 90.00%

## 📚 Key Learnings

1. **Start with EDA**: Visualizations revealed that petal features are most discriminative
2. **Simple baselines matter**: Logistic Regression performed excellently despite simplicity
3. **Feature importance**: Petal measurements account for 88% of model decisions
4. **Proper workflow**: Following the standard ML pipeline ensures comprehensive analysis

## 🛠️ Technologies Used

- **Python 3.x**
- **NumPy**: Numerical computing
- **Pandas**: Data manipulation
- **Scikit-learn**: Machine learning algorithms
- **Matplotlib**: Data visualization
- **Seaborn**: Statistical visualizations

## 📖 Documentation

- **reflection.md**: Detailed analysis of what worked, challenges faced, and key learnings
- **Code comments**: Comprehensive inline documentation throughout the script

## 🔮 Future Improvements

- Implement cross-validation for more robust evaluation
- Add hyperparameter tuning (Grid Search/Random Search)
- Try additional algorithms (SVM, KNN, XGBoost)
- Apply to more challenging datasets with class imbalance
- Implement feature engineering techniques

## 📝 License

This project is open source and available under the MIT License.

## 👤 Author

**Your Name**
- GitHub: prashantpurwar12(https://github.com/prashantpurwar12)

## 🙏 Acknowledgments

- Iris dataset from the UCI Machine Learning Repository
- Scikit-learn documentation and examples
- Python data science community

---

**Note**: This project was created as a learning exercise to demonstrate ML fundamentals. The Iris dataset is intentionally simple to focus on understanding the complete ML workflow.

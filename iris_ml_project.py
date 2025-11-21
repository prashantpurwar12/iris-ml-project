import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import warnings
warnings.filterwarnings('ignore')

# Set style for better visualizations
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 8)

print("=" * 70)
print("IRIS FLOWER CLASSIFICATION - ML FUNDAMENTALS PROJECT")
print("=" * 70)
print()

# STEP 1: LOAD AND EXPLORE THE DATASET
print("STEP 1: Loading and Exploring the Dataset")
print("-" * 70)

# Load the Iris dataset
iris = load_iris()
X = iris.data
y = iris.target

# Create a DataFrame for easier manipulation
df = pd.DataFrame(X, columns=iris.feature_names)
df['species'] = pd.Categorical.from_codes(y, iris.target_names)

print(f"Dataset Shape: {df.shape}")
print(f"Features: {list(iris.feature_names)}")
print(f"Target Classes: {list(iris.target_names)}")
print()

# Display basic statistics
print("Dataset Statistics:")
print(df.describe())
print()

# Check for missing values
print(f"Missing Values: {df.isnull().sum().sum()}")
print()

# Class distribution
print("Class Distribution:")
print(df['species'].value_counts())
print()

# STEP 2: EXPLORATORY DATA ANALYSIS (EDA)
print("STEP 2: Performing Exploratory Data Analysis")
print("-" * 70)

# Create a figure with multiple subplots for EDA
fig = plt.figure(figsize=(16, 12))

# 2.1: Pairplot to visualize relationships between features
print("Creating pairplot for feature relationships...")
pairplot_fig = sns.pairplot(df, hue='species', markers=['o', 's', 'D'], 
                             palette='viridis', diag_kind='kde', height=2.5)
pairplot_fig.fig.suptitle('Iris Dataset - Feature Relationships by Species', 
                          y=1.01, fontsize=16, fontweight='bold')
plt.savefig('C:\\Users\\Prash\\Desktop\\Machine Learning\\01_pairplot.png', 
            dpi=300, bbox_inches='tight')
plt.close()

# 2.2: Correlation heatmap
fig, axes = plt.subplots(2, 2, figsize=(16, 12))

# Correlation matrix
correlation_matrix = df.iloc[:, :-1].corr()
sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0,
            square=True, linewidths=1, ax=axes[0, 0])
axes[0, 0].set_title('Feature Correlation Heatmap', fontsize=14, fontweight='bold')

# 2.3: Box plots for each feature
features_numeric = df.iloc[:, :-1]
for idx, col in enumerate(features_numeric.columns):
    row = (idx + 1) // 2
    col_idx = (idx + 1) % 2
    if row < 2:
        sns.boxplot(data=df, x='species', y=col, palette='Set2', ax=axes[row, col_idx])
        axes[row, col_idx].set_title(f'{col} by Species', fontsize=12, fontweight='bold')
        axes[row, col_idx].set_xlabel('Species', fontsize=10)
        axes[row, col_idx].set_ylabel(col, fontsize=10)

plt.tight_layout()
plt.savefig('C:\\Users\\Prash\\Desktop\\Machine Learning\\02_eda_analysis.png', 
            dpi=300, bbox_inches='tight')
plt.close()

print("EDA visualizations saved!")
print()

# STEP 3: DATA PREPROCESSING

print("STEP 3: Preprocessing the Data")
print("-" * 70)

# Split the data into training and testing sets (80-20 split)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"Training set size: {X_train.shape[0]} samples")
print(f"Testing set size: {X_test.shape[0]} samples")
print()

# Feature scaling using StandardScaler
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("Feature scaling completed using StandardScaler")
print(f"Mean of scaled training data: {X_train_scaled.mean(axis=0)}")
print(f"Std of scaled training data: {X_train_scaled.std(axis=0)}")
print()

# STEP 4: MODEL BUILDING AND TRAINING
print("STEP 4: Building and Training Models")
print("-" * 70)

# Model 1: Logistic Regression (Baseline)
print("Training Logistic Regression (Baseline Model)...")
log_reg = LogisticRegression(random_state=42, max_iter=200)
log_reg.fit(X_train_scaled, y_train)
print("✓ Logistic Regression trained successfully")
print()

# Model 2: Random Forest Classifier (Advanced Model)
print("Training Random Forest Classifier (Advanced Model)...")
rf_clf = RandomForestClassifier(n_estimators=100, random_state=42)
rf_clf.fit(X_train_scaled, y_train)
print("✓ Random Forest trained successfully")
print()

# STEP 5: MODEL EVALUATION
print("STEP 5: Evaluating Model Performance")
print("-" * 70)

# Make predictions
y_pred_log_reg = log_reg.predict(X_test_scaled)
y_pred_rf = rf_clf.predict(X_test_scaled)

# Calculate accuracy scores
acc_log_reg = accuracy_score(y_test, y_pred_log_reg)
acc_rf = accuracy_score(y_test, y_pred_rf)

print("MODEL PERFORMANCE SUMMARY")
print("=" * 70)
print(f"Logistic Regression Accuracy: {acc_log_reg:.4f} ({acc_log_reg*100:.2f}%)")
print(f"Random Forest Accuracy:       {acc_rf:.4f} ({acc_rf*100:.2f}%)")
print()

# Detailed classification reports
print("LOGISTIC REGRESSION - Classification Report:")
print("-" * 70)
print(classification_report(y_test, y_pred_log_reg, target_names=iris.target_names))

print("RANDOM FOREST - Classification Report:")
print("-" * 70)
print(classification_report(y_test, y_pred_rf, target_names=iris.target_names))

# STEP 6: VISUALIZATION OF RESULTS

print("STEP 6: Creating Result Visualizations")
print("-" * 70)

# 6.1: Confusion Matrices
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Logistic Regression Confusion Matrix
cm_log_reg = confusion_matrix(y_test, y_pred_log_reg)
sns.heatmap(cm_log_reg, annot=True, fmt='d', cmap='Blues', 
            xticklabels=iris.target_names, yticklabels=iris.target_names,
            ax=axes[0], cbar_kws={'label': 'Count'})
axes[0].set_title(f'Logistic Regression\nAccuracy: {acc_log_reg:.4f}', 
                  fontsize=14, fontweight='bold')
axes[0].set_xlabel('Predicted Label', fontsize=11)
axes[0].set_ylabel('True Label', fontsize=11)

# Random Forest Confusion Matrix
cm_rf = confusion_matrix(y_test, y_pred_rf)
sns.heatmap(cm_rf, annot=True, fmt='d', cmap='Greens', 
            xticklabels=iris.target_names, yticklabels=iris.target_names,
            ax=axes[1], cbar_kws={'label': 'Count'})
axes[1].set_title(f'Random Forest\nAccuracy: {acc_rf:.4f}', 
                  fontsize=14, fontweight='bold')
axes[1].set_xlabel('Predicted Label', fontsize=11)
axes[1].set_ylabel('True Label', fontsize=11)

plt.tight_layout()
plt.savefig('C:\\Users\\Prash\\Desktop\\Machine Learning\\03_confusion_matrices.png', 
            dpi=300, bbox_inches='tight')
plt.close()

# 6.2: Feature Importance (Random Forest)
fig, ax = plt.subplots(figsize=(10, 6))
feature_importance = pd.DataFrame({
    'feature': iris.feature_names,
    'importance': rf_clf.feature_importances_
}).sort_values('importance', ascending=False)

sns.barplot(data=feature_importance, x='importance', y='feature', 
            palette='viridis', ax=ax)
ax.set_title('Random Forest - Feature Importance', fontsize=14, fontweight='bold')
ax.set_xlabel('Importance Score', fontsize=11)
ax.set_ylabel('Feature', fontsize=11)

# Add value labels on bars
for i, v in enumerate(feature_importance['importance']):
    ax.text(v + 0.01, i, f'{v:.4f}', va='center', fontsize=10)

plt.tight_layout()
plt.savefig('C:\\Users\\Prash\\Desktop\\Machine Learning\\04_feature_importance.png', 
            dpi=300, bbox_inches='tight')
plt.close()

# 6.3: Model Comparison
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Accuracy comparison
models = ['Logistic\nRegression', 'Random\nForest']
accuracies = [acc_log_reg, acc_rf]
colors = ['#3498db', '#2ecc71']

bars = axes[0].bar(models, accuracies, color=colors, alpha=0.8, edgecolor='black', linewidth=2)
axes[0].set_ylabel('Accuracy', fontsize=11, fontweight='bold')
axes[0].set_title('Model Accuracy Comparison', fontsize=14, fontweight='bold')
axes[0].set_ylim([0.9, 1.0])
axes[0].grid(axis='y', alpha=0.3)

# Add value labels on bars
for bar, acc in zip(bars, accuracies):
    height = bar.get_height()
    axes[0].text(bar.get_x() + bar.get_width()/2., height + 0.005,
                f'{acc:.4f}', ha='center', va='bottom', fontsize=11, fontweight='bold')

# Per-class performance comparison
classes = iris.target_names
log_reg_report = classification_report(y_test, y_pred_log_reg, 
                                       target_names=iris.target_names, 
                                       output_dict=True)
rf_report = classification_report(y_test, y_pred_rf, 
                                  target_names=iris.target_names, 
                                  output_dict=True)

x = np.arange(len(classes))
width = 0.35

log_reg_f1 = [log_reg_report[cls]['f1-score'] for cls in classes]
rf_f1 = [rf_report[cls]['f1-score'] for cls in classes]

axes[1].bar(x - width/2, log_reg_f1, width, label='Logistic Regression', 
            color='#3498db', alpha=0.8, edgecolor='black', linewidth=1.5)
axes[1].bar(x + width/2, rf_f1, width, label='Random Forest', 
            color='#2ecc71', alpha=0.8, edgecolor='black', linewidth=1.5)

axes[1].set_xlabel('Species', fontsize=11, fontweight='bold')
axes[1].set_ylabel('F1-Score', fontsize=11, fontweight='bold')
axes[1].set_title('Per-Class F1-Score Comparison', fontsize=14, fontweight='bold')
axes[1].set_xticks(x)
axes[1].set_xticklabels(classes)
axes[1].legend(loc='lower right', fontsize=10)
axes[1].set_ylim([0.9, 1.05])
axes[1].grid(axis='y', alpha=0.3)

plt.tight_layout()
plt.savefig('C:\\Users\\Prash\\Desktop\\Machine Learning\\05_model_comparison.png', 
            dpi=300, bbox_inches='tight')
plt.close()

print("All visualizations saved successfully!")
print()

# FINAL SUMMARY

print("=" * 70)
print("PROJECT COMPLETED SUCCESSFULLY!")
print("=" * 70)
print()
print("Generated Files:")
print("  1. 01_pairplot.png - Feature relationships visualization")
print("  2. 02_eda_analysis.png - Exploratory data analysis")
print("  3. 03_confusion_matrices.png - Model confusion matrices")
print("  4. 04_feature_importance.png - Random Forest feature importance")
print("  5. 05_model_comparison.png - Model performance comparison")
print()
print("Key Findings:")
print(f"  • Best Model: {'Random Forest' if acc_rf > acc_log_reg else 'Logistic Regression'}")
print(f"  • Best Accuracy: {max(acc_log_reg, acc_rf):.4f}")
print(f"  • Most Important Feature: {feature_importance.iloc[0]['feature']}")
print()
print("Next Steps: Review the reflection.md file for detailed insights!")
print("=" * 70)

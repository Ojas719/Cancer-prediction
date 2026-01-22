"""
Cancer prediction - modular script

This script loads `data.csv` from a configurable directory, preprocesses the data,
and runs model training (GridSearchCV) for SVC, RandomForest and XGBoost. It
saves trained GridSearchCV objects as pickles into a `models/` folder.

Usage:
 - Put your `data.csv` in the default data folder (see DEFAULT_DATA_DIR) or
   set the DATA_PATH environment variable to the folder containing `data.csv`.
 - Run: python "cancer prediction.py"

Notes:
 - If you want resampling (SMOTE) install `imbalanced-learn`.
 - This script intentionally keeps plotting/EDA optional.
"""
from pathlib import Path
import os
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score, roc_auc_score, roc_curve, auc
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
try:
    from xgboost import XGBClassifier
    XGB_AVAILABLE = True
except Exception:
    XGB_AVAILABLE = False
from sklearn.preprocessing import LabelEncoder
import pickle

# Default dataset path. The user provided the file:
# "C:\Users\OJAS RANA\cancer prediction datatset.csv"
# We set the default directory and filename accordingly. You can still
# override with the DATA_PATH environment variable.
DEFAULT_DATA_DIR = Path("C:/Users/OJAS RANA")
DATA_FILENAME = "cancer prediction datatset.csv"
MODELS_DIR = Path("models")
MODELS_DIR.mkdir(exist_ok=True)

# Containers for metrics and ROC curves
METRICS = []
ROC_CURVES = []


def load_data(data_dir: Path = None) -> pd.DataFrame:
    """Load the dataset from the given folder. Raises FileNotFoundError if not present."""
    data_dir = Path(data_dir) if data_dir is not None else DEFAULT_DATA_DIR
    csv_path = data_dir / DATA_FILENAME
    if not csv_path.exists():
        raise FileNotFoundError(f"Dataset not found at {csv_path}. Please place data.csv there or set DATA_PATH env var.")
    df = pd.read_csv(csv_path)
    return df


def preprocess(df: pd.DataFrame):
    """Preprocess the input dataframe and return X (features) and y (labels).

    - drops 'id' if present
    - encodes 'diagnosis' to 0/1 (B=0, M=1) when possible
    - drops rows with missing values (small datasets; could be changed to impute)
    """
    df = df.copy()
    if 'id' in df.columns:
        df = df.drop('id', axis=1)

    if 'diagnosis' not in df.columns:
        raise KeyError("'diagnosis' column not found in dataset")

    # Map common labels
    if df['diagnosis'].dtype.name == 'object':
        mapping = {'B': 0, 'M': 1}
        if set(df['diagnosis'].unique()).issuperset(set(mapping.keys())):
            df['diagnosis'] = df['diagnosis'].map(mapping)
        else:
            # fallback to LabelEncoder
            df['diagnosis'] = LabelEncoder().fit_transform(df['diagnosis'])

    # drop any rows with missing values
    df = df.dropna()

    X = df.drop('diagnosis', axis=1)
    y = df['diagnosis']
    return X, y


def fit_model(X, y, algo_name: str, algorithm, grid_search_params: dict, cv: int = 5, test_size: float = 0.2, random_state: int = 10):
    """Train GridSearchCV on the provided algorithm and dataset, save model, and print metrics.

    Returns the fitted GridSearchCV object.
    """
    np.random.seed(random_state)
    x_train, x_test, y_train, y_test = train_test_split(X, y, test_size=test_size, stratify=y, random_state=random_state)

    grid = GridSearchCV(estimator=algorithm, param_grid=grid_search_params, cv=cv, scoring='accuracy', verbose=1, n_jobs=-1)
    grid_result = grid.fit(x_train, y_train)

    pred = grid_result.predict(x_test)
    cm = confusion_matrix(y_test, pred)

    # compute probabilities or scores for ROC/AUC when available
    y_score = None
    if hasattr(grid_result, 'predict_proba'):
        try:
            y_score = grid_result.predict_proba(x_test)[:, 1]
        except Exception:
            y_score = None
    if y_score is None and hasattr(grid_result, 'decision_function'):
        try:
            y_score = grid_result.decision_function(x_test)
        except Exception:
            y_score = None

    auc_val = None
    fpr = tpr = None
    if y_score is not None:
        try:
            auc_val = roc_auc_score(y_test, y_score)
            fpr, tpr, _ = roc_curve(y_test, y_score)
        except Exception:
            auc_val = None

    # Save the fitted GridSearch object
    out_path = MODELS_DIR / f"{algo_name}.pkl"
    with open(out_path, 'wb') as f:
        pickle.dump(grid_result, f)

    # record metrics
    metrics = {
        'model': algo_name,
        'best_params': str(grid_result.best_params_),
        'accuracy': float(accuracy_score(y_test, pred)),
        'auc': float(auc_val) if auc_val is not None else None,
        'confusion_matrix': cm.tolist()
    }
    METRICS.append(metrics)
    if fpr is not None and tpr is not None:
        ROC_CURVES.append({'model': algo_name, 'fpr': fpr, 'tpr': tpr, 'auc': auc_val})

    print(f"\n=== Results for {algo_name} ===")
    print("Best Params:", grid_result.best_params_)
    print("Classification Report:\n", classification_report(y_test, pred))
    print("Accuracy Score:", accuracy_score(y_test, pred))
    print("Confusion Matrix:\n", cm)

    return grid_result


def feature_importance_from_forest(forest: RandomForestClassifier, feature_names, top_k: int = 15):
    importances = forest.feature_importances_
    indices = np.argsort(importances)[::-1]
    feat_imp = pd.DataFrame({'Feature': feature_names[indices], 'Importance': importances[indices]})
    return feat_imp.head(top_k)


def main(data_dir: Path = None, do_plots: bool = False):
    # allow data path override using environment variable
    data_dir = Path(os.environ.get('DATA_PATH')) if os.environ.get('DATA_PATH') else data_dir
    data_dir = data_dir or DEFAULT_DATA_DIR

    try:
        df = load_data(data_dir)
    except FileNotFoundError as e:
        print(str(e))
        return

    print("Data loaded. Shape:", df.shape)
    X, y = preprocess(df)
    print("Features:", X.shape[1])

    # Quick baseline random forest without hyperparameter search
    print("\nTraining baseline RandomForestClassifier (n_estimators=500)...")
    x_train, x_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=10)
    baseline_forest = RandomForestClassifier(n_estimators=500, random_state=10)
    baseline_forest.fit(x_train, y_train)
    pred = baseline_forest.predict(x_test)
    print("Baseline Accuracy:", accuracy_score(y_test, pred))
    print(classification_report(y_test, pred))

    # Hyperparameter grids
    svc_param = {
        'C': [0.1, 1, 100],
        'gamma': [0.0001, 0.001, 0.01, 0.1],
        'kernel': ['rbf']
    }
    rf_param = {'n_estimators': [100, 500]}
    xgb_param = {'n_estimators': [100, 500]}

    # Run GridSearchCV for SVC
    fit_model(X, y, 'SVC', SVC(), svc_param, cv=5)

    # GridSearchCV for RandomForest
    fit_model(X, y, 'RandomForest', RandomForestClassifier(), rf_param, cv=5)

    # GridSearchCV for XGBoost (only if xgboost is installed)
    if XGB_AVAILABLE:
        fit_model(X, y, 'XGBoost', XGBClassifier(use_label_encoder=False, eval_metric='logloss'), xgb_param, cv=5)
    else:
        print("xgboost is not installed. To enable XGBoost training, install it with: pip install xgboost")

    # If imblearn is installed, show how to run SMOTE-based training
    try:
        from imblearn.over_sampling import SMOTE
        print("\nImbalanced-learn available: running a small SMOTE experiment...")
        sm = SMOTE(random_state=42)
        X_res, y_res = sm.fit_resample(X, y)
        print("Resampled class distribution:\n", pd.Series(y_res).value_counts())
        fit_model(X_res, y_res, 'RandomForest_SMOTE', RandomForestClassifier(), rf_param, cv=5)
    except Exception:
        print("imbalanced-learn not installed; skip SMOTE resampling. To enable, run: pip install imbalanced-learn")

    # After all model runs, save metrics and plot ROC curves when available
    if METRICS:
        metrics_df = pd.DataFrame(METRICS)
        # Convert confusion_matrix list to strings for CSV
        metrics_df['confusion_matrix'] = metrics_df['confusion_matrix'].apply(lambda x: str(x))
        metrics_path = MODELS_DIR / 'metrics.csv'
        metrics_df.to_csv(metrics_path, index=False)
        print(f"Saved metrics to {metrics_path}")

    if ROC_CURVES:
        plt.figure(figsize=(8, 6))
        for rc in ROC_CURVES:
            plt.plot(rc['fpr'], rc['tpr'], label=f"{rc['model']} (AUC={rc['auc']:.3f})")
        plt.plot([0, 1], [0, 1], linestyle='--', color='gray')
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('ROC Curves')
        plt.legend(loc='lower right')
        roc_path = MODELS_DIR / 'roc_curves.png'
        plt.tight_layout()
        plt.savefig(roc_path)
        print(f"Saved ROC curves to {roc_path}")

    # Optional plots (if user wants to inspect)
    if do_plots:
        sns.set(font_scale=1.2)
        plt.figure(figsize=(12, 10))
        corr = X.corr()
        sns.heatmap(corr, cmap='coolwarm')
        plt.title('Feature correlation')
        plt.show()


if __name__ == '__main__':
    # Allow overriding the default path with the DATA_PATH env var or by editing below.
    data_path_env = os.environ.get('DATA_PATH')
    if data_path_env:
        print(f"Using DATA_PATH from environment: {data_path_env}")
    else:
        print(f"Looking for data.csv in default folder: {DEFAULT_DATA_DIR}")

    try:
        main()
    except Exception as exc:
        print("An error occurred:", exc)

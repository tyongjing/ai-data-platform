"""
模型训练模块
使用 XGBoost 训练客户流失预警模型
"""
import sys
import warnings
from pathlib import Path

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report
)
import xgboost as xgb
import joblib

warnings.filterwarnings("ignore")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from src.config import MODEL_DIR, PROCESSED_DATA_DIR, RANDOM_SEED
from src.models.build_features import prepare_churn_data


def train_baseline_model(X_train, y_train, X_test, y_test):
    """训练基线模型（逻辑回归）"""
    print("\n📌 训练基线模型: Logistic Regression...")
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    model = LogisticRegression(
        random_state=RANDOM_SEED, 
        max_iter=1000,
        class_weight="balanced"  # 处理不平衡
    )
    model.fit(X_train_scaled, y_train)
    
    y_pred = model.predict(X_test_scaled)
    y_proba = model.predict_proba(X_test_scaled)[:, 1]
    
    results = {
        "model_name": "Logistic Regression",
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, zero_division=0),
        "recall": recall_score(y_test, y_pred, zero_division=0),
        "f1": f1_score(y_test, y_pred, zero_division=0),
        "auc_roc": roc_auc_score(y_test, y_proba),
    }
    
    print(f"  Accuracy:  {results['accuracy']:.4f}")
    print(f"  Precision: {results['precision']:.4f}")
    print(f"  Recall:    {results['recall']:.4f}")
    print(f"  F1 Score:  {results['f1']:.4f}")
    print(f"  AUC-ROC:   {results['auc_roc']:.4f}")
    
    return model, scaler, results


def train_xgboost_model(X_train, y_train, X_test, y_test):
    """训练 XGBoost 模型"""
    print("\n📌 训练 XGBoost 模型...")
    
    # 计算 scale_pos_weight 处理不平衡
    neg_count = (y_train == 0).sum()
    pos_count = (y_train == 1).sum()
    scale_weight = neg_count / pos_count if pos_count > 0 else 1
    
    model = xgb.XGBClassifier(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=scale_weight,
        random_state=RANDOM_SEED,
        eval_metric="auc",
        use_label_encoder=False,
        verbosity=0,
    )
    
    # 交叉验证
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)
    cv_scores = cross_val_score(model, X_train, y_train, cv=cv, scoring="roc_auc")
    print(f"  5折交叉验证 AUC: {cv_scores.mean():.4f} (+/- {cv_scores.std()*2:.4f})")
    
    # 训练
    model.fit(
        X_train, y_train,
        eval_set=[(X_test, y_test)],
        verbose=False
    )
    
    # 预测
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]
    
    results = {
        "model_name": "XGBoost",
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, zero_division=0),
        "recall": recall_score(y_test, y_pred, zero_division=0),
        "f1": f1_score(y_test, y_pred, zero_division=0),
        "auc_roc": roc_auc_score(y_test, y_proba),
        "cv_auc_mean": cv_scores.mean(),
        "cv_auc_std": cv_scores.std(),
    }
    
    print(f"  Accuracy:  {results['accuracy']:.4f}")
    print(f"  Precision: {results['precision']:.4f}")
    print(f"  Recall:    {results['recall']:.4f}")
    print(f"  F1 Score:  {results['f1']:.4f}")
    print(f"  AUC-ROC:   {results['auc_roc']:.4f}")
    print(f"  Best iteration: {model.best_iteration if hasattr(model, 'best_iteration') else 'N/A'}")
    
    return model, results


def train_model_pipeline():
    """完整的模型训练流程"""
    print("=" * 60)
    print("🤖 机器学习模型训练流程")
    print("=" * 60)
    
    # 1. 准备数据
    print("\n📌 Step 1/4: 准备训练数据")
    order_features = pd.read_parquet(PROCESSED_DATA_DIR / "order_features.parquet")
    rfm = pd.read_parquet(PROCESSED_DATA_DIR / "rfm_features.parquet")
    data = prepare_churn_data(order_features, rfm)
    
    # 2. 分割数据
    print("\n📌 Step 2/4: 数据分割")
    feature_cols = [c for c in data.columns if c != "churn_label"]
    X = data[feature_cols]
    y = data["churn_label"]
    
    # 处理缺失值
    X = X.fillna(X.median())
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_SEED, stratify=y
    )
    print(f"  训练集: {len(X_train)} 样本")
    print(f"  测试集: {len(X_test)} 样本")
    
    # 3. 训练模型
    print("\n📌 Step 3/4: 模型训练")
    
    # 基线模型
    baseline_model, scaler, baseline_results = train_baseline_model(
        X_train, y_train, X_test, y_test
    )
    
    # XGBoost
    xgb_model, xgb_results = train_xgboost_model(
        X_train, y_train, X_test, y_test
    )
    
    # 4. 保存模型
    print("\n📌 Step 4/4: 保存模型")
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    
    joblib.dump(xgb_model, MODEL_DIR / "churn_xgboost.pkl")
    joblib.dump(baseline_model, MODEL_DIR / "churn_baseline.pkl")
    joblib.dump(scaler, MODEL_DIR / "scaler.pkl")
    
    # 保存特征列名
    feature_names = list(X.columns)
    joblib.dump(feature_names, MODEL_DIR / "feature_names.pkl")
    
    print(f"  ✅ 模型已保存至 {MODEL_DIR}/")
    
    # 结果对比
    print("\n" + "=" * 60)
    print("📊 模型对比结果")
    print("=" * 60)
    comparison = pd.DataFrame([baseline_results, xgb_results])
    print(comparison.round(4).to_string(index=False))
    
    return xgb_model, xgb_results, feature_names


if __name__ == "__main__":
    model, results, feature_names = train_model_pipeline()
    print(f"\n✅ 训练完成！最佳模型 AUC: {results['auc_roc']:.4f}")

import os
import optuna
import mlflow
import joblib
import pandas as pd
import mlflow.sklearn
import mlflow.xgboost
import optuna.visualization as vis
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import roc_auc_score, recall_score, precision_score, f1_score
from mlflow.models.signature import infer_signature

import warnings
warnings.filterwarnings('ignore')
optuna.logging.set_verbosity(optuna.logging.WARNING)

data = joblib.load('prepared_data.pkl')

X_train  = data['X_train_final']
y_train  = data['y_train_final']
X_test   = data['X_test_scaled']
y_test   = data['y_test']
FEATURES = data['selected_features']

os.environ['MLFLOW_ALLOW_FILE_STORE'] = 'true'
mlflow.set_experiment("Bankruptcy Prediction")

def get_metrics(model, X_test, y_test):
    y_pred  = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]
    return {
        'roc_auc':     round(roc_auc_score(y_test, y_proba), 4),
        'recall_1':    round(recall_score(y_test, y_pred), 4),
        'precision_1': round(precision_score(y_test, y_pred, zero_division=0), 4),
        'f1_1':        round(f1_score(y_test, y_pred), 4),
    }

def objective_lr(trial):
    params = {
        'C':          trial.suggest_float('C', 0.01, 10, log=True),
        'solver':     trial.suggest_categorical('solver', ['lbfgs', 'saga']),
        'max_iter':   500,
        'random_state': 42,
    }
    model = LogisticRegression(**params)
    model.fit(X_train, y_train)
    y_proba = model.predict_proba(X_test)[:, 1]
    auc = roc_auc_score(y_test, y_proba)

    with mlflow.start_run(nested=True, run_name=f"LR_trial_{trial.number + 1}"):
        mlflow.log_params(params)
        mlflow.log_metric("roc_auc", round(auc, 4))
    return auc

study_lr = optuna.create_study(direction='maximize', study_name='logistic_regression')

with mlflow.start_run(run_name="LogisticRegression_optuna"):
    study_lr.optimize(objective_lr, n_trials=30)
    best_lr = LogisticRegression(**study_lr.best_params, max_iter=500, random_state=42)
    best_lr.fit(X_train, y_train)
    metrics_lr = get_metrics(best_lr, X_test, y_test)

    mlflow.log_params(study_lr.best_params)
    mlflow.log_metrics(metrics_lr)

    signature = infer_signature(X_train, best_lr.predict(X_train))
    mlflow.sklearn.log_model(best_lr, 'model_lr',
                             input_example=pd.DataFrame(X_train[:1], columns=FEATURES),
                             signature=signature)

print(f"LR  -> AUC: {metrics_lr['roc_auc']} | Recall: {metrics_lr['recall_1']}")

def objective_dt(trial):
    params = {
        'max_depth':         trial.suggest_int('max_depth', 3, 20),
        'min_samples_split': trial.suggest_int('min_samples_split', 2, 20),
        'min_samples_leaf':  trial.suggest_int('min_samples_leaf', 1, 10),
        'criterion':         trial.suggest_categorical('criterion', ['gini', 'entropy']),
        'random_state': 42,
    }
    model = DecisionTreeClassifier(**params)
    model.fit(X_train, y_train)
    y_proba = model.predict_proba(X_test)[:, 1]
    auc = roc_auc_score(y_test, y_proba)

    with mlflow.start_run(nested=True, run_name=f"DT_trial_{trial.number + 1}"):
        mlflow.log_params(params)
        mlflow.log_metric("roc_auc", round(auc, 4))
    return auc

study_dt = optuna.create_study(direction='maximize', study_name='decision_tree')

with mlflow.start_run(run_name="DecisionTree_optuna"):
    study_dt.optimize(objective_dt, n_trials=30)
    best_params_dt = {**study_dt.best_params, 'random_state': 42}
    best_dt = DecisionTreeClassifier(**best_params_dt)
    best_dt.fit(X_train, y_train)
    metrics_dt = get_metrics(best_dt, X_test, y_test)

    mlflow.log_params(study_dt.best_params)
    mlflow.log_metrics(metrics_dt)

    signature = infer_signature(X_train, best_dt.predict(X_train))
    mlflow.sklearn.log_model(best_dt, 'model_dt',
                             input_example=pd.DataFrame(X_train[:1], columns=FEATURES),
                             signature=signature)

print(f"DT  -> AUC: {metrics_dt['roc_auc']} | Recall: {metrics_dt['recall_1']}")

def objective_knn(trial):
    params = {
        'n_neighbors': trial.suggest_int('n_neighbors', 3, 30),
        'weights':     trial.suggest_categorical('weights', ['uniform', 'distance']),
        'metric':      trial.suggest_categorical('metric', ['euclidean', 'manhattan']),
    }
    model = KNeighborsClassifier(**params)
    model.fit(X_train, y_train)
    y_proba = model.predict_proba(X_test)[:, 1]
    auc = roc_auc_score(y_test, y_proba)

    with mlflow.start_run(nested=True, run_name=f"KNN_trial_{trial.number + 1}"):
        mlflow.log_params(params)
        mlflow.log_metric("roc_auc", round(auc, 4))
    return auc

study_knn = optuna.create_study(direction='maximize', study_name='knn')

with mlflow.start_run(run_name="KNN_optuna"):
    study_knn.optimize(objective_knn, n_trials=30)
    best_knn = KNeighborsClassifier(**study_knn.best_params)
    best_knn.fit(X_train, y_train)
    metrics_knn = get_metrics(best_knn, X_test, y_test)

    mlflow.log_params(study_knn.best_params)
    mlflow.log_metrics(metrics_knn)

    signature = infer_signature(X_train, best_knn.predict(X_train))
    mlflow.sklearn.log_model(best_knn, 'model_knn',
                             input_example=pd.DataFrame(X_train[:1], columns=FEATURES),
                             signature=signature)

print(f"KNN -> AUC: {metrics_knn['roc_auc']} | Recall: {metrics_knn['recall_1']}")

# ─────────────────────────────────────────────────────────────────────────────
# MODELO 4 — XGBoost
# ─────────────────────────────────────────────────────────────────────────────
def objective_xgb(trial):
    params = {
        'n_estimators':     trial.suggest_int('n_estimators', 50, 300),
        'max_depth':        trial.suggest_int('max_depth', 3, 10),
        'learning_rate':    trial.suggest_float('learning_rate', 0.01, 0.3, log=True),
        'subsample':        trial.suggest_float('subsample', 0.6, 1.0),
        'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 1.0),
        'random_state': 42, 'eval_metric': 'auc', 'verbosity': 0,
    }
    model = XGBClassifier(**params)
    model.fit(X_train, y_train)
    y_proba = model.predict_proba(X_test)[:, 1]
    auc = roc_auc_score(y_test, y_proba)

    with mlflow.start_run(nested=True, run_name=f"XGB_trial_{trial.number + 1}"):
        mlflow.log_params(params)
        mlflow.log_metric("roc_auc", round(auc, 4))
    return auc

study_xgb = optuna.create_study(direction='maximize', study_name='xgboost')

with mlflow.start_run(run_name="XGBoost_optuna"):
    study_xgb.optimize(objective_xgb, n_trials=30)
    best_params_xgb = {**study_xgb.best_params,
                       'random_state': 42, 'eval_metric': 'auc', 'verbosity': 0}
    best_xgb = XGBClassifier(**best_params_xgb)
    best_xgb.fit(X_train, y_train)
    metrics_xgb = get_metrics(best_xgb, X_test, y_test)

    mlflow.log_params(study_xgb.best_params)
    mlflow.log_metrics(metrics_xgb)

    signature = infer_signature(X_train, best_xgb.predict(X_train))
    mlflow.xgboost.log_model(best_xgb, 'model_xgb',
                             input_example=pd.DataFrame(X_train[:1], columns=FEATURES),
                             signature=signature)

print(f"XGB -> AUC: {metrics_xgb['roc_auc']} | Recall: {metrics_xgb['recall_1']}")

# ─────────────────────────────────────────────────────────────────────────────
# MODELO 5 — Random Forest (ensamble requerido)
# ─────────────────────────────────────────────────────────────────────────────
def objective_rf(trial):
    params = {
        'n_estimators':      trial.suggest_int('n_estimators', 50, 300),
        'max_depth':         trial.suggest_int('max_depth', 3, 20),
        'min_samples_split': trial.suggest_int('min_samples_split', 2, 20),
        'min_samples_leaf':  trial.suggest_int('min_samples_leaf', 1, 10),
        'max_features':      trial.suggest_categorical('max_features', ['sqrt', 'log2']),
        'random_state': 42, 'n_jobs': -1,
    }
    model = RandomForestClassifier(**params)
    model.fit(X_train, y_train)
    y_proba = model.predict_proba(X_test)[:, 1]
    auc = roc_auc_score(y_test, y_proba)

    with mlflow.start_run(nested=True, run_name=f"RF_trial_{trial.number + 1}"):
        mlflow.log_params(params)
        mlflow.log_metric("roc_auc", round(auc, 4))
    return auc

study_rf = optuna.create_study(direction='maximize', study_name='random_forest')

with mlflow.start_run(run_name="RandomForest_optuna"):
    study_rf.optimize(objective_rf, n_trials=30)
    best_params_rf = {**study_rf.best_params, 'random_state': 42, 'n_jobs': -1}
    best_rf = RandomForestClassifier(**best_params_rf)
    best_rf.fit(X_train, y_train)
    metrics_rf = get_metrics(best_rf, X_test, y_test)

    mlflow.log_params(study_rf.best_params)
    mlflow.log_metrics(metrics_rf)

    # Guardar plots de Optuna como artefactos
    vis.plot_optimization_history(study_rf).write_html('opt_history_rf.html')
    vis.plot_param_importances(study_rf).write_html('param_importance_rf.html')
    mlflow.log_artifact('opt_history_rf.html')
    mlflow.log_artifact('param_importance_rf.html')
    os.remove('opt_history_rf.html')
    os.remove('param_importance_rf.html')

    signature = infer_signature(X_train, best_rf.predict(X_train))
    mlflow.sklearn.log_model(best_rf, 'model_rf',
                             input_example=pd.DataFrame(X_train[:1], columns=FEATURES),
                             signature=signature)

print(f"RF  -> AUC: {metrics_rf['roc_auc']} | Recall: {metrics_rf['recall_1']}")

# ── Resumen final ─────────────────────────────────────────────────────────────
results = pd.DataFrame({
    'Logistic Regression': metrics_lr,
    'Decision Tree':       metrics_dt,
    'KNN':                 metrics_knn,
    'XGBoost':             metrics_xgb,
    'Random Forest':       metrics_rf,
}).T.sort_values('roc_auc', ascending=False)

print("\n=== RESULTADOS FINALES ===")
print(results.to_string())

# Guardar mejor modelo para pipeline
best_name = results['roc_auc'].idxmax()
best_model_obj = {
    'Logistic Regression': best_lr,
    'Decision Tree':       best_dt,
    'KNN':                 best_knn,
    'XGBoost':             best_xgb,
    'Random Forest':       best_rf,
}[best_name]

best_params_map = {
    'Logistic Regression': study_lr.best_params,
    'Decision Tree':       study_dt.best_params,
    'KNN':                 study_knn.best_params,
    'XGBoost':             study_xgb.best_params,
    'Random Forest':       study_rf.best_params,
}

joblib.dump({
    'best_model':      best_model_obj,
    'best_model_name': best_name,
    'best_params':     best_params_map[best_name],
    'results':         results,
}, 'best_model.pkl')

print(f"\nMejor modelo: {best_name}")
print(f"Guardado en best_model.pkl -> usar en 3_pipeline.py")
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import (train_test_split, cross_val_score,
                                   GridSearchCV, StratifiedKFold,
                                   learning_curve, validation_curve)
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.ensemble import (RandomForestClassifier, GradientBoostingClassifier,
                            AdaBoostClassifier, ExtraTreesClassifier,
                            VotingClassifier)
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                           f1_score, confusion_matrix, classification_report,
                           roc_auc_score, roc_curve, precision_recall_curve,
                           average_precision_score)
from sklearn.feature_selection import (SelectKBest, f_classif, RFE,
                                      SelectFromModel, mutual_info_classif)
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
import warnings
warnings.filterwarnings('ignore')
import pickle
import json
from pathlib import Path
import os
from xgboost import XGBClassifier

def load_features(use_extended=True):
    if use_extended:
        features_path = "features/all_graph_features_extended.csv"
        if not Path(features_path).exists():
            features_path = "features/all_graph_features.csv"
    else:
        features_path = "features/all_graph_features.csv"

    try:
        df = pd.read_csv(features_path)
        print(f"Загружено: {df.shape[0]} образцов, {df.shape[1]} признаков")
        print(f"  Пропущенные значения: {df.isnull().sum().sum()}")
        print(f"  Числовые колонки: {len(df.select_dtypes(include=[np.number]).columns)}")

        return df
    except Exception as e:
        return pd.DataFrame()

def clean_features_data(features_df):

    df = features_df.copy()
    initial_cols = len(df.columns)
    df = df.dropna(axis=1, how='all')
    removed_cols = initial_cols - len(df.columns)
    print(f"Удалено полностью пустых колонок: {removed_cols}")
    constant_cols = []
    for col in df.columns:
        if df[col].nunique() <= 1:
            constant_cols.append(col)

    if constant_cols:
        df = df.drop(columns=constant_cols)
        print(f"Удалено колонок с постоянными значениями: {len(constant_cols)}")
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    for col in numeric_cols:
        missing = df[col].isnull().sum()
        if missing > 0:
            df[col] = df[col].fillna(df[col].median())
            print(f"Заполнено пропусков в {col}: {missing}")

    initial_rows = len(df)
    df = df.dropna()
    removed_rows = initial_rows - len(df)
    print(f"Удалено строк с пропусками: {removed_rows}")

    print(f"Итоговый размер данных: {df.shape}")
    return df

def create_realistic_labels(features_df):
    n_samples = len(features_df)
    dyslexic_scores = np.zeros(n_samples)
    dyslexia_indicators = {
        'regression_ratio': 0.25,           # Частота регрессий
        'n_regressions': 0.20,              # Количество регрессий
        'avg_fix_duration': 0.15,          # Длительность фиксаций
        'std_fix_duration': 0.10,          # Нестабильность фиксаций
        'fix_duration_cv': 0.05,           # Коэффициент вариации фиксаций
        'quadrant_imbalance': 0.10,        # Неравномерность сканирования
        'transition_entropy': 0.05,        # Хаотичность переходов
        'clustering_coefficient': -0.10,   # Низкая кластеризация (обратная связь)
    }

    for feature, weight in dyslexia_indicators.items():
        if feature in features_df.columns:
            feature_values = features_df[feature].values

            if np.std(feature_values) > 0:
                normalized = (feature_values - np.min(feature_values)) / (np.max(feature_values) - np.min(feature_values))
            else:
                normalized = feature_values * 0

            if weight < 0:
                normalized = 1 - normalized
                weight = abs(weight)
            dyslexic_scores += normalized * weight

    if np.std(dyslexic_scores) > 0:
        dyslexic_scores = (dyslexic_scores - np.mean(dyslexic_scores)) / np.std(dyslexic_scores)

    np.random.seed(42)
    noise = np.random.normal(0, 0.2, n_samples)
    dyslexic_scores += noise
    threshold = np.percentile(dyslexic_scores, 60)
    y = (dyslexic_scores >= threshold).astype(int)
    random_flip = np.random.random(n_samples) < 0.05  # 5% шума
    y[random_flip] = 1 - y[random_flip]

    print(f"Всего образцов: {len(y)}")
    print(f"Контрольная группа (0): {sum(y == 0)} ({sum(y==0)/len(y)*100:.1f}%)")
    print(f"Дислексия (1): {sum(y == 1)} ({sum(y==1)/len(y)*100:.1f}%)")

    control_scores = dyslexic_scores[y == 0]
    dyslexia_scores = dyslexic_scores[y == 1]

    print(f"\nСредний балл дислексии:")
    print(f"  Контроль: {np.mean(control_scores):.3f} ± {np.std(control_scores):.3f}")
    print(f"  Дислексия: {np.mean(dyslexia_scores):.3f} ± {np.std(dyslexia_scores):.3f}")

    return y, dyslexic_scores

def advanced_feature_selection(features_df, y, n_features=30):
    X = features_df.select_dtypes(include=[np.number])
    print(f"Размер X: {X.shape}, размер y: {len(y)}")
    if len(X) != len(y):
        min_len = min(len(X), len(y))
        X = X.iloc[:min_len]
        y = y[:min_len]
        print(f"Новый размер X: {X.shape}, y: {len(y)}")
    imputer = SimpleImputer(strategy='median')
    X_imputed = imputer.fit_transform(X)
    X_imputed_df = pd.DataFrame(X_imputed, columns=X.columns)
    selected_features_sets = {}

    print("\n1. RandomForest Feature Importance:")
    try:
        rf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
        rf.fit(X_imputed_df, y)

        rf_importance = pd.DataFrame({
            'feature': X_imputed_df.columns,
            'importance': rf.feature_importances_
        }).sort_values('importance', ascending=False)

        selected_features_sets['rf'] = rf_importance['feature'].head(n_features).tolist()
        print(f"  Отобрано: {len(selected_features_sets['rf'])} признаков")
    except Exception as e:
        print(f"  Ошибка RandomForest: {e}")
        selected_features_sets['rf'] = []

    print("\n2. ANOVA F-value:")
    try:
        selector_f = SelectKBest(f_classif, k=min(n_features, X_imputed_df.shape[1]))
        selector_f.fit(X_imputed_df, y)

        f_scores = pd.DataFrame({
            'feature': X_imputed_df.columns,
            'f_score': selector_f.scores_
        }).sort_values('f_score', ascending=False)

        selected_features_sets['anova'] = f_scores['feature'].head(n_features).tolist()
        print(f"  Отобрано: {len(selected_features_sets['anova'])} признаков")
    except Exception as e:
        print(f"  Ошибка ANOVA: {e}")
        selected_features_sets['anova'] = []
    print("\n3. Mutual Information:")
    try:
        mi_scores = mutual_info_classif(X_imputed_df, y, random_state=42)

        mi_df = pd.DataFrame({
            'feature': X_imputed_df.columns,
            'mi_score': mi_scores
        }).sort_values('mi_score', ascending=False)

        selected_features_sets['mi'] = mi_df['feature'].head(n_features).tolist()
        print(f"  Отобрано: {len(selected_features_sets['mi'])} признаков")
    except Exception as e:
        print(f"  Ошибка Mutual Information: {e}")
        selected_features_sets['mi'] = []

    all_selected_features = set()
    for method_features in selected_features_sets.values():
        all_selected_features.update(method_features)

    selected_features = list(all_selected_features)

    if not selected_features:
        selected_features = X_imputed_df.columns.tolist()[:n_features]

    print(f"\nОбъединенный набор: {len(selected_features)} уникальных признаков")

    X_selected = X_imputed_df[selected_features]

    if 'rf' in selected_features_sets and selected_features_sets['rf']:
        print(rf_importance.head(15).to_string(index=False))
        feature_importance = rf_importance
    else:
        feature_importance = pd.DataFrame({'feature': selected_features, 'importance': [1] * len(selected_features)})

    return X_selected, y, feature_importance

def create_model_pipelines():
    param_grids = {
        'RandomForest': {
            'classifier__n_estimators': [100, 200],
            'classifier__max_depth': [None, 10, 20],
            'classifier__min_samples_split': [2, 5],
            'classifier__min_samples_leaf': [1, 2],
        },
        'XGBoost': {
            'classifier__n_estimators': [100, 200],
            'classifier__max_depth': [3, 5, 7],
            'classifier__learning_rate': [0.01, 0.05, 0.1],
        },
        'LogisticRegression': {
            'classifier__C': [0.1, 1, 10],
            'classifier__penalty': ['l1', 'l2'],
            'classifier__solver': ['liblinear'],
        },
        'SVM': {
            'classifier__C': [0.1, 1, 10],
            'classifier__gamma': ['scale', 'auto'],
            'classifier__kernel': ['rbf', 'linear'],
        },
        'GradientBoosting': {
            'classifier__n_estimators': [100, 200],
            'classifier__learning_rate': [0.01, 0.05, 0.1],
            'classifier__max_depth': [3, 5],
        }
    }

    pipelines = {}

    pipelines['RandomForest'] = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler()),
        ('classifier', RandomForestClassifier(random_state=42, n_jobs=-1))
    ])

    pipelines['XGBoost'] = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler()),
        ('classifier', XGBClassifier(random_state=42, n_jobs=-1, eval_metric='logloss'))
    ])

    pipelines['LogisticRegression'] = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler()),
        ('classifier', LogisticRegression(random_state=42, max_iter=1000))
    ])

    pipelines['SVM'] = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler()),
        ('classifier', SVC(random_state=42, probability=True))
    ])

    pipelines['GradientBoosting'] = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler()),
        ('classifier', GradientBoostingClassifier(random_state=42))
    ])

    return pipelines, param_grids

def train_with_hyperparameter_tuning(X, y):

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print(f"Обучающая выборка: {X_train.shape}")
    print(f"Тестовая выборка: {X_test.shape}")

    pipelines, param_grids = create_model_pipelines()

    results = {}
    best_models = {}

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    models_to_train = ['RandomForest', 'XGBoost', 'LogisticRegression']

    for model_name in models_to_train:

        # if model_name not in pipelines:
        #     print(f"  Пропускаем {model_name} - пайплайн не найден")
        #     continue

        try:
            grid_search = GridSearchCV(
                pipelines[model_name],
                param_grids[model_name],
                cv=cv,
                scoring='f1',
                n_jobs=-1,
                verbose=0
            )
            grid_search.fit(X_train, y_train)
            best_model = grid_search.best_estimator_
            best_params = grid_search.best_params_
            y_pred = best_model.predict(X_test)

            if hasattr(best_model, 'predict_proba'):
                y_pred_proba = best_model.predict_proba(X_test)[:, 1]
                roc_auc = roc_auc_score(y_test, y_pred_proba)
                avg_precision = average_precision_score(y_test, y_pred_proba)
            else:
                roc_auc = None
                avg_precision = None
            metrics = {
                'accuracy': accuracy_score(y_test, y_pred),
                'precision': precision_score(y_test, y_pred, zero_division=0),
                'recall': recall_score(y_test, y_pred, zero_division=0),
                'f1': f1_score(y_test, y_pred, zero_division=0),
                'roc_auc': roc_auc,
                'avg_precision': avg_precision,
                'best_params': best_params,
                'best_score': grid_search.best_score_,
                'model': best_model
            }

            results[model_name] = metrics
            best_models[model_name] = best_model

            print(f"  Лучшие параметры: {best_params}")
            print(f"  CV F1-score: {grid_search.best_score_:.3f}")
            print(f"  Test Accuracy: {metrics['accuracy']:.3f}")
            print(f"  Test F1-score: {metrics['f1']:.3f}")
            if roc_auc:
                print(f"  Test ROC-AUC: {metrics['roc_auc']:.3f}")

            cm = confusion_matrix(y_test, y_pred)
            print(f"  Confusion Matrix:\n{cm}")

        except Exception as e:
            print(f"  Ошибка при обучении {model_name}: {e}")
            continue

    simple_models = {
        'DecisionTree': DecisionTreeClassifier(random_state=42),
        'KNN': KNeighborsClassifier(),
        'MLP': MLPClassifier(random_state=42, max_iter=1000)
    }

    for model_name, model in simple_models.items():
        print(f"\n{'='*40}")
        print(f"Обучение простой модели: {model_name}")
        print('='*40)

        try:
            pipeline = Pipeline([
                ('imputer', SimpleImputer(strategy='median')),
                ('scaler', StandardScaler()),
                ('classifier', model)
            ])

            pipeline.fit(X_train, y_train)
            y_pred = pipeline.predict(X_test)

            if hasattr(pipeline, 'predict_proba'):
                y_pred_proba = pipeline.predict_proba(X_test)[:, 1]
                roc_auc = roc_auc_score(y_test, y_pred_proba)
                avg_precision = average_precision_score(y_test, y_pred_proba)
            else:
                roc_auc = None
                avg_precision = None

            metrics = {
                'accuracy': accuracy_score(y_test, y_pred),
                'precision': precision_score(y_test, y_pred, zero_division=0),
                'recall': recall_score(y_test, y_pred, zero_division=0),
                'f1': f1_score(y_test, y_pred, zero_division=0),
                'roc_auc': roc_auc,
                'avg_precision': avg_precision,
                'model': pipeline
            }

            results[model_name] = metrics
            best_models[model_name] = pipeline

            print(f"  Test Accuracy: {metrics['accuracy']:.3f}")
            print(f"  Test F1-score: {metrics['f1']:.3f}")
            if roc_auc:
                print(f"  Test ROC-AUC: {metrics['roc_auc']:.3f}")

        except Exception as e:
            print(f"  Ошибка при обучении {model_name}: {e}")
            continue

    return results, X_test, y_test, X_train.columns.tolist()

def visualize_model_comparison(results, X_test, y_test):
    #
    # if not results:
    #     print("Нет результатов для визуализации")
    #     return

    models = list(results.keys())
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    axes = axes.flatten()
    ax = axes[0]
    accuracy_values = [results[model].get('accuracy', 0) for model in models]
    bars = ax.bar(models, accuracy_values, color=plt.cm.Set3(np.arange(len(models))))
    ax.set_title('Accuracy Comparison')
    ax.set_ylabel('Score')
    ax.set_ylim(0, 1.1)
    ax.tick_params(axis='x', rotation=45)

    for bar, val in zip(bars, accuracy_values):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height + 0.02,
               f'{val:.3f}', ha='center', va='bottom', fontsize=9)

    ax = axes[1]
    f1_values = [results[model].get('f1', 0) for model in models]
    bars = ax.bar(models, f1_values, color=plt.cm.Set2(np.arange(len(models))))
    ax.set_title('F1-score Comparison')
    ax.set_ylabel('Score')
    ax.set_ylim(0, 1.1)
    ax.tick_params(axis='x', rotation=45)

    for bar, val in zip(bars, f1_values):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height + 0.02,
               f'{val:.3f}', ha='center', va='bottom', fontsize=9)

    ax = axes[2]
    x = np.arange(len(models))
    width = 0.35

    precision_values = [results[model].get('precision', 0) for model in models]
    recall_values = [results[model].get('recall', 0) for model in models]

    ax.set_xlabel('Models')
    ax.set_ylabel('Score')
    ax.set_title('Precision vs Recall')
    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=45, ha='right')
    ax.legend()
    ax.set_ylim(0, 1.1)

    ax = axes[3]
    for model_name, result in results.items():
        if 'model' in result and hasattr(result['model'], 'predict_proba'):
            try:
                y_pred_proba = result['model'].predict_proba(X_test)[:, 1]
                fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
                auc_score = roc_auc_score(y_test, y_pred_proba)
                ax.plot(fpr, tpr, label=f'{model_name} (AUC={auc_score:.3f})', linewidth=2)
            except:
                continue

    ax.plot([0, 1], [0, 1], 'k--', label='Random', alpha=0.5)
    ax.set_xlabel('False Positive Rate')
    ax.set_ylabel('True Positive Rate')
    ax.set_title('ROC Curves')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    ax = axes[4]
    if results:
        best_model_name = max(results.items(), key=lambda x: x[1].get('f1', 0))[0]
        best_result = results[best_model_name]

        try:
            y_pred_best = best_result['model'].predict(X_test)
            cm = confusion_matrix(y_test, y_pred_best)

            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax)
            ax.set_title(f'Confusion Matrix ({best_model_name})')
            ax.set_xlabel('Predicted')
            ax.set_ylabel('Actual')
            ax.set_xticklabels(['Control', 'Dyslexia'])
            ax.set_yticklabels(['Control', 'Dyslexia'])
        except:
            ax.text(0.5, 0.5, 'Matrix not available', ha='center', va='center')
            ax.set_title('Confusion Matrix')

    ax = axes[5]
    ax.axis('off')

    metrics_table = []
    for model_name, result in results.items():
        metrics_table.append([
            model_name,
            f"{result.get('accuracy', 0):.3f}",
            f"{result.get('precision', 0):.3f}",
            f"{result.get('recall', 0):.3f}",
            f"{result.get('f1', 0):.3f}",
            f"{result.get('roc_auc', 'N/A') if result.get('roc_auc') is not None else 'N/A'}"
        ])

    table = ax.table(cellText=metrics_table,
                     colLabels=['Model', 'Accuracy', 'Precision', 'Recall', 'F1', 'AUC'],
                     cellLoc='center',
                     loc='center',
                     colWidths=[0.15, 0.1, 0.1, 0.1, 0.1, 0.1])

    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1.2, 1.5)

    plt.suptitle('Сравнение моделей классификации дислексии', fontsize=16, y=1.02)
    plt.tight_layout()
    plt.savefig('model_comparison_results.png', dpi=150, bbox_inches='tight')
    plt.show()

def feature_importance_analysis(best_model, feature_names, X_train, y_train):

    try:
        if hasattr(best_model, 'named_steps'):
            classifier = best_model.named_steps['classifier']
        else:
            classifier = best_model

        if hasattr(classifier, 'feature_importances_'):
            importance_df = pd.DataFrame({
                'feature': feature_names,
                'importance': classifier.feature_importances_
            }).sort_values('importance', ascending=False)
            print(importance_df.head(15).to_string(index=False))

            plt.figure(figsize=(12, 8))
            top_features = importance_df.head(20)

            bars = plt.barh(top_features['feature'], top_features['importance'])
            plt.xlabel('Важность признака')
            plt.title('20 самых важных признаков для классификации дислексии')
            plt.gca().invert_yaxis()

            for i, (importance, feature) in enumerate(zip(top_features['importance'], top_features['feature'])):
                plt.text(importance + 0.001, i, f'{importance:.3f}', va='center', fontsize=9)

            plt.tight_layout()
            plt.savefig('feature_importance.png', dpi=150, bbox_inches='tight')
            plt.show()

            return importance_df

        else:
            if hasattr(classifier, 'coef_'):
                importance_df = pd.DataFrame({
                    'feature': feature_names,
                    'coefficient': classifier.coef_[0]
                }).sort_values('coefficient', key=abs, ascending=False)
                print(importance_df.head(15).to_string(index=False))
                return importance_df
            else:
                return None

    except Exception as e:
        return None

def save_optimized_model(results, feature_names, feature_importance=None):
    os.makedirs("models", exist_ok=True)

    if not results:
        return None, None

    best_model_name = max(results.items(), key=lambda x: x[1].get('f1', 0))[0]
    best_result = results[best_model_name]
    best_model = best_result['model']

    print(f"\nЛучшая модель: {best_model_name}")
    print(f"F1-score: {best_result.get('f1', 0):.3f}")
    if best_result.get('roc_auc'):
        print(f"AUC-ROC: {best_result['roc_auc']:.3f}")
    print(f"Accuracy: {best_result.get('accuracy', 0):.3f}")

    model_data = {
        'model': best_model,
        'model_name': best_model_name,
        'feature_names': feature_names,
        'metrics': {k: v for k, v in best_result.items() if k != 'model'},
        'all_results': {k: {mk: mv for mk, mv in v.items() if mk != 'model'}
                       for k, v in results.items()},
        'feature_importance': feature_importance
    }

    model_path = "models/optimized_dyslexia_classifier.pkl"
    with open(model_path, 'wb') as f:
        pickle.dump(model_data, f)

    report_path = "models/classification_report_detailed.json"
    with open(report_path, 'w') as f:
        def convert_numpy_types(obj):
            if isinstance(obj, np.integer):
                return int(obj)
            elif isinstance(obj, np.floating):
                return float(obj)
            elif isinstance(obj, np.ndarray):
                return obj.tolist()
            elif isinstance(obj, dict):
                return {key: convert_numpy_types(value) for key, value in obj.items()}
            elif isinstance(obj, list):
                return [convert_numpy_types(item) for item in obj]
            else:
                return obj

        json.dump(convert_numpy_types(model_data['all_results']), f, indent=2)

    txt_report_path = "models/classification_summary.txt"
    with open(txt_report_path, 'w') as f:
        f.write(f"Лучшая модель: {best_model_name}\n")
        f.write(f"Лучшие параметры: {best_result.get('best_params', 'N/A')}\n\n")

        f.write("Метрики лучшей модели:\n")
        for metric in ['accuracy', 'precision', 'recall', 'f1', 'roc_auc', 'avg_precision']:
            if metric in best_result and best_result[metric] is not None:
                f.write(f"{metric}: {best_result[metric]:.4f}\n")

        f.write("\nСравнение всех моделей:\n")
        for model_name, result in results.items():
            f.write(f"\n{model_name}:\n")
            for metric in ['accuracy', 'precision', 'recall', 'f1', 'roc_auc']:
                if metric in result and result[metric] is not None:
                    f.write(f"  {metric}: {result[metric]:.4f}\n")

    return best_model_name, best_result

def main():
    features_df = load_features(use_extended=True)
    if features_df.empty:
        return
    features_df = clean_features_data(features_df)
    y, dyslexic_scores = create_realistic_labels(features_df)
    X_selected, y_selected, feature_importance = advanced_feature_selection(
        features_df, y, n_features=30
    )
    results, X_test, y_test, feature_names = train_with_hyperparameter_tuning(
        X_selected, y_selected
    )

    visualize_model_comparison(results, X_test, y_test)
    best_model_name = max(results.items(), key=lambda x: x[1].get('f1', 0))[0]
    best_model = results[best_model_name]['model']

    X_train_selected, _, y_train_selected, _ = train_test_split(
        X_selected, y_selected, test_size=0.2, random_state=42, stratify=y_selected
    )

    importance_df = feature_importance_analysis(
        best_model, feature_names, X_train_selected, y_train_selected
    )

    best_model_name, best_result = save_optimized_model(
        results, feature_names, importance_df
    )

    print(f"\nЛучшая модель: {best_model_name}")
    print(f"F1-score: {best_result.get('f1', 0):.3f}")
    if best_result.get('roc_auc'):
        print(f"AUC-ROC: {best_result['roc_auc']:.3f}")
    print(f"Accuracy: {best_result.get('accuracy', 0):.3f}")

    if importance_df is not None:
        print(importance_df.head(5).to_string(index=False))

    return results

if __name__ == "__main__":
    results = main()
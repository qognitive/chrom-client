import pandas as pd

from sklearn.ensemble import AdaBoostClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, roc_auc_score
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier
from catboost import CatBoostClassifier
from tabpfn import TabPFNClassifier
from sklearn.calibration import CalibratedClassifierCV

from utils.data import load_data
from utils.repeated_group_kfold import RepeatedGroupKFold

data = load_data()

LST_THRESHOLD = 12
PROB_THRESHOLD = 0.6
INCLUDE_TABPFN = False # TabPFN requires login credentials and is disabled by default. Set to True to include it in the benchmarks.

X = data.loc[:, ~data.columns.isin(["LST", "case_number"])]
y = (data['LST'] > LST_THRESHOLD).astype(int)

skf = RepeatedGroupKFold(n_splits=5, random_state=42, n_repeats=5)
groups_args = {'groups': data['case_number'].to_numpy()}

models = {
    "Logistic Regression": LogisticRegression(random_state=42),
    "Nearest Neighbors 5": KNeighborsClassifier(5),
    "Nearest Neighbors 32": KNeighborsClassifier(32),
    "Linear SVM": CalibratedClassifierCV(SVC(kernel="linear", C=0.025, random_state=42), ensemble=False),
    "RBF SVM": CalibratedClassifierCV(SVC(gamma=0.001, C=1.0, random_state=42), ensemble=False),
    "Random Forest": RandomForestClassifier(max_depth=5, n_estimators=50, random_state=42, class_weight='balanced'),
    "MLP": MLPClassifier(hidden_layer_sizes= (256, 32), alpha=.002, max_iter=1000, random_state=42),
    "AdaBoost": AdaBoostClassifier(random_state=42),
    "Naive Bayes": GaussianNB(),
    "XGBoost": XGBClassifier(),
    "CatBoost": CatBoostClassifier(verbose=False, allow_writing_files=False),
    **({"TabPFN": TabPFNClassifier()} if INCLUDE_TABPFN else {}),
}

performance_metrics_dict = {}
for name, model in models.items():
    print(f"Training {name}...")
    model_metric_dict = {}

    for fold_i, (train_index, test_index) in enumerate(skf.split(X, y, **groups_args)):
        X_train, X_test = X.iloc[train_index], X.iloc[test_index]
        y_train, y_test = y.iloc[train_index], y.iloc[test_index]

        scaler = StandardScaler().fit(X_train)
        X_train = pd.DataFrame(scaler.transform(X_train), index=X_train.index, columns=X_train.columns)
        X_test = pd.DataFrame(scaler.transform(X_test), index=X_test.index, columns=X_test.columns)

        model.fit(X_train, y_train)

        for tt, _X, _y in [('train', X_train, y_train), ('val', X_test, y_test)]:
            y_pred_prob = model.predict_proba(_X)[:, 1]
            tn, fp, fn, tp = confusion_matrix(_y, y_pred_prob > PROB_THRESHOLD).ravel()
            sensitivity = tp / (tp + fn) if (tp + fn) != 0 else 0
            specificity = tn / (tn + fp) if (tn + fp) != 0 else 0

            model_metric_dict[(tt, fold_i)] = pd.Series({
                "sensitivity": sensitivity,
                "specificity": specificity,
                "balanced_accuracy": (sensitivity + specificity) / 2,
                "roc_auc": roc_auc_score(_y, y_pred_prob),
            })

    performance_metrics_dict[name] = pd.concat(model_metric_dict, axis=1)

perf = pd.concat(performance_metrics_dict).T.groupby(level=0)
perf_mean = perf.mean().T.unstack()
perf_sd = perf.std().T.unstack()

print(perf_mean, '\n\n', perf_sd)

import pandas as pd

from sklearn.metrics import confusion_matrix
from sklearn.ensemble import AdaBoostRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, ElasticNet
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler, QuantileTransformer
from sklearn.svm import SVR
from xgboost import XGBRegressor
from catboost import CatBoostRegressor
from tabpfn import TabPFNRegressor

from utils.data import load_data
from utils.repeated_group_kfold import RepeatedGroupKFold

data = load_data()

LST_THRESHOLD = 12
INCLUDE_TABPFN = False # TabPFN requires login credentials and is disabled by default. Set to True to include it in the benchmarks.

X = data.loc[:, ~data.columns.isin(["LST", "case_number"])]
y = data['LST']

skf = RepeatedGroupKFold(n_splits=5, random_state=42, n_repeats=5)
groups_args = {'groups': data['case_number'].to_numpy()}

models = {
    "Linear Regression": LinearRegression(),
    "Elastic Net": ElasticNet(alpha=0.01, l1_ratio=0.5),
    "Nearest Neighbors 5": KNeighborsRegressor(5),
    "Nearest Neighbors 32": KNeighborsRegressor(32),
    "Linear SVM": SVR(kernel="linear", C=0.01),
    "RBF SVM": SVR(gamma=0.01, C=1.0),
    "Random Forest": RandomForestRegressor(max_depth=5, min_samples_leaf=1, n_estimators=50, random_state=42),
    "MLP": MLPRegressor(hidden_layer_sizes= (256, 32), alpha=.002, learning_rate_init=.01, max_iter=1000, random_state=42),
    "AdaBoost": AdaBoostRegressor(random_state=42),
    "XGBoost": XGBRegressor(),
    "CatBoost": CatBoostRegressor(verbose=False, allow_writing_files=False),
    **({"TabPFN": TabPFNRegressor()} if INCLUDE_TABPFN else {}),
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

        y_scaler = QuantileTransformer(n_quantiles=100, output_distribution="uniform").fit(y_train.to_frame())
        model.fit(X_train, y_scaler.transform(y_train.to_frame())[:, 0])

        for tt, _X, _y in [('train', X_train, y_train), ('val', X_test, y_test)]:
            pred = y_scaler.inverse_transform(pd.DataFrame(model.predict(_X), columns=['LST']))[:, 0]
            tn, fp, fn, tp = confusion_matrix(_y > LST_THRESHOLD, pred > LST_THRESHOLD).ravel()
            sensitivity = tp / (tp + fn) if (tp + fn) != 0 else 0
            specificity = tn / (tn + fp) if (tn + fp) != 0 else 0

            model_metric_dict[(tt, fold_i)] = pd.Series({
                "sensitivity": sensitivity,
                "specificity": specificity,
                "balanced_accuracy": (sensitivity + specificity) / 2,
            })

    performance_metrics_dict[name] = pd.concat(model_metric_dict, axis=1)

perf = pd.concat(performance_metrics_dict).T.groupby(level=0)
print(perf.mean().T.unstack(), '\n\n', perf.std().T.unstack())

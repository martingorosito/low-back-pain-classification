"""Data loading, models and evaluation for the low back pain classification notebooks."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import make_scorer, recall_score
from sklearn.model_selection import RepeatedStratifiedKFold, cross_validate, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DATA_FILE = ROOT / 'data' / 'Dataset_spine.csv'
RESULTS_DIR = ROOT / 'results'
FIGURES_DIR = ROOT / 'figures'

SEED = 42

# Column names as described at the bottom of the CSV file.
COLUMNS = {
    'Col1': 'pelvic_incidence',
    'Col2': 'pelvic_tilt',
    'Col3': 'lumbar_lordosis_angle',
    'Col4': 'sacral_slope',
    'Col5': 'pelvic_radius',
    'Col6': 'degree_spondylolisthesis',
    'Col7': 'pelvic_slope',
    'Col8': 'direct_tilt',
    'Col9': 'thoracic_slope',
    'Col10': 'cervical_tilt',
    'Col11': 'sacrum_angle',
    'Col12': 'scoliosis_slope',
}

# The six attributes of the original UCI Vertebral Column dataset. The other six columns were added
# in the Kaggle version of the dataset and their origin is not documented.
UCI_FEATURES = list(COLUMNS.values())[:6]
EXTRA_FEATURES = list(COLUMNS.values())[6:]
FEATURE_SETS = {'All 12 features': UCI_FEATURES + EXTRA_FEATURES, 'UCI 6 features': UCI_FEATURES}

# One patient has a degree of spondylolisthesis of 418, more than twice the next largest value. It is
# treated as a recording error: set to missing and imputed with the median inside each training fold.
SPONDYLOLISTHESIS_MAX = 200

CLASS_NAMES = ['Normal', 'Abnormal']


def load_data(clean=True):
    """Return the features and the outcome (1 = Abnormal, 0 = Normal)."""
    df = pd.read_csv(DATA_FILE, usecols=list(COLUMNS) + ['Class_att']).rename(columns=COLUMNS)
    y = (df.pop('Class_att') == 'Abnormal').astype(int).rename('abnormal')
    if clean:
        df.loc[df['degree_spondylolisthesis'] > SPONDYLOLISTHESIS_MAX, 'degree_spondylolisthesis'] = np.nan
    return df, y


class KerasMLP(ClassifierMixin, BaseEstimator):
    """Feed-forward network in Keras with a scikit-learn interface, so it can be cross-validated
    with the other models. Training stops early on the loss of a stratified validation split and
    keeps the best weights."""

    def __init__(self, hidden_layers=(8, 4), learning_rate=1e-3, epochs=500, batch_size=16,
                 validation_size=0.15, patience=30, random_state=None):
        self.hidden_layers = hidden_layers
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.batch_size = batch_size
        self.validation_size = validation_size
        self.patience = patience
        self.random_state = random_state

    def fit(self, X, y):
        import tensorflow as tf

        if self.random_state is not None:
            tf.keras.utils.set_random_seed(self.random_state)
        X = np.asarray(X, dtype='float32')
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        self.n_features_in_ = X.shape[1]
        X_train, X_val, y_train, y_val = train_test_split(
            X, y, test_size=self.validation_size, stratify=y, random_state=self.random_state)

        layers = [tf.keras.Input(shape=(X.shape[1],))]
        layers += [tf.keras.layers.Dense(units, activation='relu') for units in self.hidden_layers]
        layers += [tf.keras.layers.Dense(1, activation='sigmoid')]
        model = tf.keras.Sequential(layers)
        model.compile(optimizer=tf.keras.optimizers.Adam(self.learning_rate), loss='binary_crossentropy')
        stop = tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=self.patience,
                                                restore_best_weights=True)
        self.history_ = model.fit(X_train, y_train, validation_data=(X_val, y_val), epochs=self.epochs,
                                  batch_size=self.batch_size, callbacks=[stop], verbose=0).history
        self.model_ = model
        return self

    def predict_proba(self, X):
        p = self.model_(np.asarray(X, dtype='float32'), training=False).numpy().ravel()
        return np.column_stack([1 - p, p])

    def predict(self, X):
        return self.classes_[(self.predict_proba(X)[:, 1] >= 0.5).astype(int)]


def make_models():
    """The four models compared. Imputation and scaling are part of each pipeline, so they are fitted
    on the training folds only."""
    impute = ('impute', SimpleImputer(strategy='median'))
    scale = ('scale', StandardScaler())
    return {
        'Logistic Regression': Pipeline([impute, scale, ('model', LogisticRegression(max_iter=1000))]),
        'Random Forest': Pipeline([impute, ('model', RandomForestClassifier(
            n_estimators=500, min_samples_leaf=2, random_state=SEED))]),
        'MLP (scikit-learn)': Pipeline([impute, scale, ('model', MLPClassifier(
            hidden_layer_sizes=(8, 4), alpha=1e-2, max_iter=3000, random_state=SEED))]),
        'MLP (Keras)': Pipeline([impute, scale, ('model', KerasMLP(hidden_layers=(8, 4), random_state=SEED))]),
    }


SCORING = {
    'ROC AUC': 'roc_auc',
    'Balanced accuracy': 'balanced_accuracy',
    'Sensitivity': 'recall',  # recall of the Abnormal class
    'Specificity': make_scorer(recall_score, pos_label=0),  # recall of the Normal class
    'F1': 'f1',
}


def cross_validate_models(X, y, models, n_splits=10, n_repeats=3):
    """Repeated stratified k-fold cross-validation. Returns one row per model, fold and metric."""
    cv = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=SEED)
    rows = []
    for name, model in models.items():
        scores = cross_validate(model, X, y, cv=cv, scoring=SCORING)
        for metric in SCORING:
            for fold, value in enumerate(scores[f'test_{metric}']):
                rows.append({'model': name, 'fold': fold, 'metric': metric, 'value': value})
    return pd.DataFrame(rows)


def summarise(results, by=('model',)):
    """Mean ± SD of each metric across folds."""
    stats = results.groupby(list(by) + ['metric'], sort=False)['value'].agg(['mean', 'std'])
    table = stats.apply(lambda r: f"{r['mean']:.3f} ± {r['std']:.3f}", axis=1).unstack('metric')
    return table[list(SCORING)]


def save_figure(fig, name, dpi=150):
    FIGURES_DIR.mkdir(exist_ok=True)
    fig.savefig(FIGURES_DIR / f'{name}.png', dpi=dpi, bbox_inches='tight')

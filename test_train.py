import numpy as np
from sklearn.metrics import f1_score

from train import load_data, train_model

MIN_F1 = 0.70

# Test 1: Data ada 5 features dan 10,000 rows
def test_data_shape():
    X_train, X_test, _, _ = load_data()

    assert X_train.shape[1] == 5
    assert len(X_train) + len(X_test) == 10000


# Test 2: No missing values
def test_no_missing_values():
    X_train, X_test, y_train, y_test = load_data()

    assert not X_train.isna().any().any()
    assert not X_test.isna().any().any()
    assert not y_train.isna().any()
    assert not y_test.isna().any()


# Test 3: Predictions antara 0 atau 1
def test_prediction_shape():
    X_train, X_test, y_train, _ = load_data()

    model = train_model(X_train, y_train)
    predictions = model.predict(X_test)

    assert len(predictions) == len(X_test)
    assert set(np.unique(predictions)) <= {0, 1}


# Test 4: F1 score min 0.70
def test_f1_score():
    X_train, X_test, y_train, y_test = load_data()

    model = train_model(X_train, y_train)
    predictions = model.predict(X_test)

    f1 = f1_score(y_test, predictions, average='weighted')

    assert f1 >= MIN_F1, (
        f'F1 Score {f1:.4f} is below {MIN_F1}'
    )

import pandas as pd
import json
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score

BEST_CONFIG = {
    'n_estimators': 300,
    'max_depth': None,
    'random_state': 42
}


# 1. Load dataset
def load_data():
    data = pd.read_csv('./ai4i2020.csv')

    data = data.rename(
      columns={
          'Air temperature [K]': 'air_temp_k',
          'Process temperature [K]': 'process_temp_k',
          'Rotational speed [rpm]': 'rotational_speed_rpm',
          'Torque [Nm]': 'torque_nm',
          'Tool wear [min]' : 'tool_wear_min'
      }
  )

    X = data[['air_temp_k', 'process_temp_k', 'rotational_speed_rpm', 'torque_nm', 'tool_wear_min']]
    y = data['Machine failure']

    return train_test_split(
        X, y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )


# 2. Train model
def train_model(X_train, y_train):
    model = RandomForestClassifier(**BEST_CONFIG)
    model.fit(X_train, y_train)

    return model


# 3. Main training process
if __name__ == '__main__':

    # Load data
    X_train, X_test, y_train, y_test = load_data()

    # Train model
    model = train_model(X_train, y_train)

    # Evaluate model
    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)
    f1 = f1_score(y_test, predictions, average='weighted')

    print(f'Accuracy: {accuracy:.4f}')
    print(f'F1 Score: {f1:.4f}')

    # Save model
    joblib.dump(model, 'model.joblib')

    # Save metrics
    with open('metrics.json', 'w') as f:
        json.dump({
            'accuracy': round(accuracy, 4),
            'f1_score': round(f1, 4)
        }, f, indent=4)

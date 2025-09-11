import mlflow
import mlflow.sklearn
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

wine = load_wine()

X = wine.data
y = wine.target

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

max_depth = 11
n_estimators = 11

mlflow.set_experiment("expe2")
with mlflow.start_run():
    mlflow.set_tracking_uri('http://localhost:5000')
    
    # Train model
    rf = RandomForestClassifier(max_depth=max_depth, n_estimators=n_estimators, random_state=42)
    rf.fit(X_train, y_train)
    y_pred = rf.predict(X_test)

    # Evaluate model
    accuracy = accuracy_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)

    # Log Confusion Matrix as an artifact
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=wine.target_names, yticklabels=wine.target_names)
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title('Confusion Matrix')
    cm_path = "confusion_matrix.png"
    plt.savefig(cm_path)
    plt.close()

    # Log metrics and parameters
    mlflow.log_metric("accuracy", accuracy)
    mlflow.log_param("max_depth", max_depth)
    mlflow.log_param("n_estimators", n_estimators)

    # Log artifacts (Confusion Matrix + Python Script + Model)
    mlflow.log_artifact(cm_path)
    mlflow.log_artifact(__file__)  # Log the current script as an artifact

    # Log model as an artifact
    model_path = "Random-Forest-Model"
    mlflow.sklearn.log_model(rf, "model")
    mlflow.sklearn.log_model(rf, model_path)
    model_uri = f"runs:/{mlflow.active_run().info.run_id}/model"
    mlflow.register_model(model_uri, "RandomForestModel")
    print(f"Model registered successfully under the name 'RandomForestModel'")
    
    # Log tags (metadata)
    mlflow.set_tags({
        "author": "Akshat", 
        "project": "Wine Classification", 
        "model": "RandomForestClassifier", 
        "dataset": "wine"
    })

    print(accuracy)

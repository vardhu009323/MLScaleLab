import json
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

def load_experiment_results():
    results = []
    result_files = Path("results").glob("*.json")

    for file in result_files:
        with open(file, "r") as f:
            data = json.load(f)
            results.append(data)

    return results

def extract_comparison_metrics(results):
    comparison_data = []

    for experiment in results:
        metrics = {
            "model": experiment["model"],
            "accuracy": experiment["accuracy"],
            "training_time": experiment["training_time"],
            "prediction_time": experiment["prediction_time"]
        }

        comparison_data.append(metrics)

    return comparison_data

def create_comparison_table(comparison_data):
    df = pd.DataFrame(comparison_data)
    return df

def rank_models(df):
    ranked_df = df.sort_values(
        by="accuracy",
        ascending=False
    )

    return ranked_df

def analyze_computational_cost(df):
    fastest_training = df.loc[df["training_time"].idxmin()]
    fastest_prediction = df.loc[df["prediction_time"].idxmin()]

    print("Fastest training model:", fastest_training["model"])
    print("Fastest prediction model:", fastest_prediction["model"])

def plot_model_accuracy(df):
    plt.figure(figsize=(8, 5))

    plt.bar(df["model"], df["accuracy"])

    plt.title("Model Accuracy Comparison")
    plt.xlabel("Model")
    plt.ylabel("Accuracy")

    plt.ylim(0, 1)

    plt.savefig("results/model_accuracy.png", dpi=300, bbox_inches="tight")
    plt.close()

def plot_training_time(df):
    plt.figure(figsize=(8, 5))

    plt.bar(df["model"], df["training_time"])

    plt.title("Model Training Time Comparison")
    plt.xlabel("Model")
    plt.ylabel("Training Time (seconds)")

    plt.savefig(
        "results/training_time.png",
        dpi=300,
        bbox_inches="tight"
    )
    plt.close()

def plot_prediction_time(df):
    plt.figure(figsize=(8, 5))

    plt.bar(df["model"], df["prediction_time"])

    plt.title("Model Prediction Time Comparison")
    plt.xlabel("Model")
    plt.ylabel("Prediction Time (seconds)")

    plt.savefig(
        "results/prediction_time.png",
        dpi=300,
        bbox_inches="tight"
    )
    plt.close()

def plot_confusion_matrices(results):
    classes = ["GALAXY", "QSO", "STAR"]

    for experiment in results:
        cm = experiment["confusion_matrix"]

        plt.figure(figsize=(6, 5))
        plt.imshow(cm, interpolation="nearest")

        plt.title(f'{experiment["model"]} Confusion Matrix')
        plt.xlabel("Predicted Label")
        plt.ylabel("Actual Label")

        plt.xticks(range(3), classes)
        plt.yticks(range(3), classes)

        plt.colorbar()

        plt.savefig(
            f'results/{experiment["model"].lower().replace(" ", "_")}_confusion_matrix.png',
            dpi=300,
            bbox_inches="tight"
        )

        plt.close()

def extract_class_metrics(results):
    class_data = []

    for experiment in results:
        report = experiment["classification_report"]

        metrics = {
            "model": experiment["model"],
            "GALAXY_F1": report["GALAXY"]["f1-score"],
            "QSO_F1": report["QSO"]["f1-score"],
            "STAR_F1": report["STAR"]["f1-score"]
        }

        class_data.append(metrics)

    return class_data
def create_class_comparison_table(class_data):
    df = pd.DataFrame(class_data)
    return df

def rank_class_performance(df):
    classes = ["GALAXY_F1", "QSO_F1", "STAR_F1"]

    for class_name in classes:
        best_model = df.loc[df[class_name].idxmax()]

        print(
            f"Best model for {class_name}: "
            f"{best_model['model']} "
            f"({best_model[class_name]:.4f})"
        )

def plot_classwise_f1(class_df):
    classes = ["GALAXY_F1", "QSO_F1", "STAR_F1"]

    class_df.plot(
        x="model",
        y=classes,
        kind="bar",
        figsize=(10, 6)
    )

    plt.title("Class-wise F1 Score Comparison")
    plt.xlabel("Model")
    plt.ylabel("F1 Score")
    plt.ylim(0, 1)
    plt.xticks(rotation=0)

    plt.savefig(
        "results/classwise_f1_comparison.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

def save_comparison_table(df):
    df.to_csv("results/model_comparison.csv", index=False)

def save_class_comparison_table(df):
    df.to_csv("results/classwise_comparison.csv", index=False)

def identify_best_models(df):
    best_accuracy_model = df.loc[df["accuracy"].idxmax(), "model"]
    best_training_time_model = df.loc[df["training_time"].idxmin(), "model"]
    best_prediction_time_model = df.loc[df["prediction_time"].idxmin(), "model"]

    return {
        "best_accuracy_model": best_accuracy_model,
        "best_training_time_model": best_training_time_model,
        "best_prediction_time_model": best_prediction_time_model
    }

def recommend_model(df, criterion):
    if criterion == "accuracy":
        best_model = df.loc[df["accuracy"].idxmax()]
        reason = f"{best_model['model']} achieved the highest accuracy."

    elif criterion == "training_time":
        best_model = df.loc[df["training_time"].idxmin()]
        reason = f"{best_model['model']} had the lowest training time."

    elif criterion == "prediction_time":
        best_model = df.loc[df["prediction_time"].idxmin()]
        reason = f"{best_model['model']} had the lowest prediction time."

    else:
        raise ValueError(
            "Invalid criterion. Choose from 'accuracy', "
            "'training_time', or 'prediction_time'."
        )

    return {
        "model": best_model["model"],
        "metric": criterion,
        "value": best_model[criterion],
        "reason": reason
    }

import time 
import json 

from src.data_loader import load_astronomical_data
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from src.experiment_comparison import (
    load_experiment_results,
    extract_comparison_metrics,
    create_comparison_table,
    rank_models,
    analyze_computational_cost,
    plot_model_accuracy,
    plot_training_time,
    plot_prediction_time,
    plot_confusion_matrices,
    extract_class_metrics,
    create_class_comparison_table,
    rank_class_performance,
    plot_classwise_f1,
    save_comparison_table,
    recommend_model 
)


def main():
    data = load_astronomical_data()

    x = data[["u", "g", "r", "i", "z"]]
    y = data["class"]

    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42, stratify=y)

    scaler = StandardScaler()

    x_train_scaled = scaler.fit_transform(x_train)
    x_test_scaled = scaler.transform(x_test)

    model = LogisticRegression()

    start_time = time.perf_counter()
    model.fit(x_train_scaled, y_train)
    end_time = time.perf_counter()
    training_time = end_time - start_time
    

    start_time = time.perf_counter()
    y_pred = model.predict(x_test_scaled)
    end_time = time.perf_counter()
    prediction_time = end_time - start_time
    

    accuracy = accuracy_score(y_test, y_pred)

    report = classification_report(y_test, y_pred, output_dict=True)
    
    cm = confusion_matrix(y_test, y_pred)

    experiment_results = {
        "model": "Logistic Regression",
        "accuracy": accuracy,
        "training_time": training_time,
        "prediction_time": prediction_time,
        "classification_report": report,
        "confusion_matrix": cm.tolist(),
        "experiment_id": "EXP_001",
        "dataset": "star-galaxy-quasar-classification",
        "features": ["u", "g", "r", "i", "z"],
        "test_size": 0.2,
        "random_state": 42
    }

    with open("results/logistic_regression.json", "w") as file:
        json.dump(experiment_results, file, indent=4)

    

    tree_model = DecisionTreeClassifier(random_state = 42)
    start_time = time.perf_counter()
    tree_model.fit(x_train, y_train)
    end_time = time.perf_counter()
    tree_training_time = end_time - start_time

    start_time = time.perf_counter()
    tree_pred = tree_model.predict(x_test)
    end_time = time.perf_counter()
    tree_prediction_time = end_time - start_time
    
    
    tree_accuracy = accuracy_score(y_test, tree_pred)

    tree_report = classification_report(
        y_test,
        tree_pred,
        output_dict=True
    )

    tree_cm = confusion_matrix(y_test, tree_pred)



    tree_experiment_results = {
            "model": "Decision Tree",
            "accuracy": tree_accuracy,
            "training_time": tree_training_time,
            "prediction_time": tree_prediction_time,
            "classification_report": tree_report,
            "confusion_matrix": tree_cm.tolist(),
            "experiment_id": "EXP_002",
            "dataset": "star-galaxy-quasar-classification",
            "features": ["u", "g", "r", "i", "z"],
            "test_size": 0.2,
            "random_state": 42
    }

    with open("results/decision_tree.json", "w") as file:
        json.dump(tree_experiment_results, file, indent=4)



    ran_model = RandomForestClassifier(random_state=42)
    start_time = time.perf_counter()
    ran_model.fit(x_train, y_train)
    end_time = time.perf_counter()
    ran_training_time = end_time - start_time
    
    start_time = time.perf_counter()
    ran_pred = ran_model.predict(x_test)
    end_time = time.perf_counter()
    ran_prediction_time = end_time - start_time
    

    ran_accuracy = accuracy_score(y_test, ran_pred)

    report = classification_report(y_test, ran_pred, output_dict=True)

    ran_cm = confusion_matrix(y_test, ran_pred)

    random_forest_experiment_results = {
                "model": "Random Forest",
                "accuracy": ran_accuracy,
                "training_time": ran_training_time,
                "prediction_time": ran_prediction_time,
                "classification_report": report,
                "confusion_matrix": ran_cm.tolist(),
                "experiment_id": "EXP_003",
                "dataset": "star-galaxy-quasar-classification",
                "features": ["u", "g", "r", "i", "z"],
                "test_size": 0.2,
                "random_state": 42
        }

    with open("results/random_forest.json", "w") as file:
        json.dump(random_forest_experiment_results, file, indent=4)

    results = load_experiment_results()

    print("\nLoaded experiments:")
    for experiment in results:
        print(experiment["experiment_id"], experiment["model"])


    comparison_data = extract_comparison_metrics(results)

    df = create_comparison_table(comparison_data)

    ranked_df = rank_models(df)

    plot_model_accuracy(ranked_df)

    save_comparison_table(ranked_df)

    plot_training_time(ranked_df)

    plot_prediction_time(ranked_df)

    plot_confusion_matrices(results)

    class_data = extract_class_metrics(results)

    class_df = create_class_comparison_table(class_data)


    print("\nClass-wise F1 Comparison:")
    print(class_df.to_string(index=False))

    print("\nClass-wise Best Models:")
    rank_class_performance(class_df)

    plot_classwise_f1(class_df)

    print("\nModel Comparison:")
    print(ranked_df.to_string(index=False))
    print("\nComputational Cost Analysis:")
    analyze_computational_cost(ranked_df)

    print("\n===== MODEL RECOMMENDATIONS =====")
    accuracy_recommendation = recommend_model(ranked_df, "accuracy")
    training_recommendation = recommend_model(ranked_df, "training_time")
    prediction_recommendation = recommend_model(ranked_df, "prediction_time")

    print(f"Recommended model based on accuracy: {accuracy_recommendation}")
    print(f"Recommended model based on training time: {training_recommendation}")
    print(f"Recommended model based on prediction time: {prediction_recommendation}")

if __name__ == "__main__":
    main()
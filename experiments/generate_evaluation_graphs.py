import os
import csv
import tensorflow as tf
import matplotlib.pyplot as plt

from pathlib import Path

# =====================================================
# PATHS
# =====================================================

PROJECT_DIR = Path(__file__).resolve().parent.parent

MODEL_DIR = PROJECT_DIR / "models"
COMPARISON_DIR = MODEL_DIR / "comparison"

OUTPUT_DIR = PROJECT_DIR / "outputs" / "evaluation"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# =====================================================
# MODEL PARAMETERS
# =====================================================

print("Loading MobileNetV3Small to calculate parameters...")

v3_path = COMPARISON_DIR / "MobileNetV3Small.keras"

v3_model = tf.keras.models.load_model(v3_path)

v3_parameters = v3_model.count_params()

# =====================================================
# COMPARISON DATA
# =====================================================

models = [
    {
        "model": "MobileNetV2",
        "accuracy": 90.56,
        "roc_auc": 0.9876,
        "size": 23.31,
        "parameters": 2264389,
        "latency": 186.21
    },
    {
        "model": "MobileNetV3Small",
        "accuracy": 83.99,
        "roc_auc": 0.9737,
        "size": 8.63,
        "parameters": v3_parameters,
        "latency": 153.70
    },
    {
        "model": "EfficientNetB0",
        "accuracy": 91.38,
        "roc_auc": 0.9870,
        "size": 27.67,
        "parameters": 4055976,
        "latency": 288.30
    }
]

# =====================================================
# SAVE FINAL CSV
# =====================================================

csv_path = OUTPUT_DIR / "model_comparison_final.csv"

with open(csv_path, "w", newline="") as file:

    writer = csv.DictWriter(
        file,
        fieldnames=models[0].keys()
    )

    writer.writeheader()
    writer.writerows(models)

print("\nFinal comparison CSV saved:", csv_path)

# =====================================================
# GRAPH GENERATION FUNCTION
# =====================================================

def generate_graph(
    metric,
    title,
    ylabel,
    filename,
    suffix=""
):

    names = [item["model"] for item in models]

    values = [item[metric] for item in models]

    plt.figure(figsize=(9, 5))

    bars = plt.bar(names, values)

    plt.title(title, fontsize=15)
    plt.xlabel("Model")
    plt.ylabel(ylabel)

    plt.grid(axis="y", alpha=0.25)

    for bar, value in zip(bars, values):

        plt.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{value}{suffix}",
            ha="center",
            va="bottom",
            fontsize=10
        )

    plt.tight_layout()

    graph_path = OUTPUT_DIR / filename

    plt.savefig(
        graph_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print("Graph saved:", graph_path)


# =====================================================
# GENERATE FOUR GRAPHS
# =====================================================

generate_graph(
    "accuracy",
    "Test Accuracy Comparison",
    "Accuracy (%)",
    "accuracy_comparison.png",
    "%"
)

generate_graph(
    "roc_auc",
    "Macro ROC-AUC Comparison",
    "Macro ROC-AUC",
    "roc_auc_comparison.png"
)

generate_graph(
    "size",
    "Model Storage Size Comparison",
    "Model Size (MB)",
    "model_size_comparison.png",
    " MB"
)

generate_graph(
    "latency",
    "Inference Latency Comparison",
    "Average Latency (ms)",
    "inference_latency_comparison.png",
    " ms"
)

generate_graph(
    "parameters",
    "Model Parameter Count Comparison",
    "Parameters",
    "parameter_comparison.png"
)

print("\n====================================")
print("EVALUATION GRAPHS GENERATED")
print("====================================")

print("Output directory:", OUTPUT_DIR)
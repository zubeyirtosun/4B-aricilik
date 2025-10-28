import pandas as pd
import matplotlib.pyplot as plt
import os

def plot_metrics(csv_path, model_name, output_dir):
    df = pd.read_csv(csv_path)
    epochs = df['epoch']

    # Grafik 1: Loss (train/box_loss ve val/box_loss)
    plt.figure(figsize=(10, 5))
    plt.plot(epochs, df['train/box_loss'], label='Train Box Loss')
    plt.plot(epochs, df['val/box_loss'], label='Val Box Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Box Loss')
    plt.title(f'{model_name} - Box Loss')
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{output_dir}/{model_name}_box_loss.png")
    plt.close()

    # Grafik 2: mAP@0.5 ve mAP@0.5:0.95
    plt.figure(figsize=(10, 5))
    plt.plot(epochs, df['metrics/mAP50(B)'], label='mAP@0.5')
    plt.plot(epochs, df['metrics/mAP50-95(B)'], label='mAP@0.5:0.95')
    plt.xlabel('Epoch')
    plt.ylabel('mAP')
    plt.title(f'{model_name} - mAP')
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{output_dir}/{model_name}_mAP.png")
    plt.close()

    # Grafik 3: Precision ve Recall
    plt.figure(figsize=(10, 5))
    plt.plot(epochs, df['metrics/precision(B)'], label='Precision')
    plt.plot(epochs, df['metrics/recall(B)'], label='Recall')
    plt.xlabel('Epoch')
    plt.ylabel('Değer')
    plt.title(f'{model_name} - Precision & Recall')
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{output_dir}/{model_name}_precision_recall.png")
    plt.close()

    print(f"{model_name} için grafikler kaydedildi.")

if __name__ == "__main__":
    # Dosya yolları
    base_dir = "yolov8_comparison_optimized_200_epochs"
    logs = [
        ("nano_optimized_logs.csv", "nano_optimized"),
        ("small_optimized_logs.csv", "small_optimized")
    ]
    for log_file, model_name in logs:
        plot_metrics(f"{base_dir}/{log_file}", model_name, base_dir) 
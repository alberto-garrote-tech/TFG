import os
import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    roc_curve,
    auc,
    recall_score
)

# --- CONFIGURACIÓN ---
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) if "scripts" in __file__ else os.path.abspath(".")
VAL_DIR = os.path.join(BASE_DIR, "data", "processed", "val")
MODEL_PATH = os.path.join(BASE_DIR, "models", "best_model.pth")
REPORTS_DIR = os.path.join(BASE_DIR, "reports", "figures")

BATCH_SIZE = 32
device = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))

# Transformaciones idénticas a validación
eval_transforms = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])


def evaluar_sistema():
    os.makedirs(REPORTS_DIR, exist_ok=True)

    if not os.path.exists(MODEL_PATH):
        print(f"[-] Error: No se encontró el archivo de pesos en '{MODEL_PATH}'.")
        return

    # 1. Cargar datos de validación
    dataset_val = datasets.ImageFolder(VAL_DIR, eval_transforms)
    loader_val = DataLoader(dataset_val, batch_size=BATCH_SIZE, shuffle=False)
    class_names = dataset_val.classes

    print(f"[*] Evaluando sobre: {len(dataset_val)} muestras de validación.")
    print(f"[*] Dispositivo: {device}")

    # 2. Cargar modelo y pesos óptimos
    checkpoint = torch.load(MODEL_PATH, map_location=device)
    model = models.resnet18(weights=None)
    num_ftrs = model.fc.in_features
    model.fc = torch.nn.Linear(num_ftrs, len(class_names))

    state_dict = checkpoint.get("state_dict", checkpoint)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()

    y_true = []
    y_pred = []
    y_scores = []

    # 3. Inferencia completa
    with torch.no_grad():
        for inputs, labels in loader_val:
            inputs = inputs.to(device)
            outputs = model(inputs)
            probs = torch.nn.functional.softmax(outputs, dim=1)

            _, preds = torch.max(outputs, 1)

            y_true.extend(labels.cpu().numpy())
            y_pred.extend(preds.cpu().numpy())
            # Probabilidad de la clase positiva (Maligno -> índice 1)
            y_scores.extend(probs[:, 1].cpu().numpy())

    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    y_scores = np.array(y_scores)

    # 4. Reporte clínico de métricas
    print("\n" + "=" * 50)
    print("           REPORTE DE CLASIFICACIÓN CLÍNICA")
    print("=" * 50)
    print(classification_report(y_true, y_pred, target_names=class_names, digits=4))

    # Matriz de confusión
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()
    
    sensibilidad = tp / (tp + fn) if (tp + fn) > 0 else 0
    especificidad = tn / (tn + fp) if (tn + fp) > 0 else 0

    print(f"[*] Sensibilidad (Recall Maligno): {sensibilidad * 100:.2f}% (Capacidad de detectar lesión)")
    print(f"[*] Especificidad (Recall Benigno): {especificidad * 100:.2f}% (Capacidad de descartar sanos)")
    print(f"[*] Falsos Negativos: {fn} (Malignos clasificados como Benignos)")
    print(f"[*] Falsos Positivos: {fp} (Benignos clasificados como Malignos)")

    # 5. Generar y guardar Matriz de Confusión
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names)
    plt.title('Matriz de Confusión')
    plt.xlabel('Diagnóstico Predicho')
    plt.ylabel('Diagnóstico Real')
    plt.tight_layout()
    cm_path = os.path.join(REPORTS_DIR, "confusion_matrix.png")
    plt.savefig(cm_path, dpi=300)
    plt.close()
    print(f"\n[+] Matriz de confusión guardada en: {cm_path}")

    # 6. Generar y guardar Curva ROC-AUC
    fpr, tpr, _ = roc_curve(y_true, y_scores)
    roc_auc = auc(fpr, tpr)

    plt.figure(figsize=(6, 5))
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'Curva ROC (AUC = {roc_auc:.4f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=1.5, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('Tasa de Falsos Positivos (1 - Especificidad)')
    plt.ylabel('Tasa de Verdaderos Positivos (Sensibilidad)')
    plt.title('Curva ROC')
    plt.legend(loc="lower right")
    plt.grid(True)
    plt.tight_layout()
    roc_path = os.path.join(REPORTS_DIR, "roc_curve.png")
    plt.savefig(roc_path, dpi=300)
    plt.close()
    print(f"[+] Curva ROC guardada en: {roc_path}")


if __name__ == "__main__":
    evaluar_sistema()
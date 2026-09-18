import os
import copy
import time
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt

# --- CONFIGURACIÓN EXPERIMENTAL ---
DATA_DIR = os.path.join("data", "processed")
MODEL_SAVE_DIR = "models"
MODEL_SAVE_PATH = os.path.join(MODEL_SAVE_DIR, "best_model.pth")
PLOT_SAVE_PATH = os.path.join(MODEL_SAVE_DIR, "training_history.png")

BATCH_SIZE = 32
NUM_EPOCHS = 15
LEARNING_RATE = 0.0005

# 1. Detección de aceleración por hardware
device = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))

# 2. Pipeline de Data Augmentation y Normalización
data_transforms = {
    'train': transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.5),
        transforms.RandomRotation(degrees=15),
        transforms.ColorJitter(brightness=0.1, contrast=0.1),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ]),
    'val': transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ]),
}


def guardar_grafica_rendimiento(historial):
    """Genera y guarda la gráfica de convergencia para la memoria del TFG."""
    epocas = range(1, len(historial['train_acc']) + 1)
    
    plt.figure(figsize=(12, 5))
    
    # Gráfica de Precisión (Accuracy)
    plt.subplot(1, 2, 1)
    plt.plot(epocas, historial['train_acc'], 'b-o', label='Entrenamiento')
    plt.plot(epocas, historial['val_acc'], 'r-o', label='Validación')
    plt.title('Evolución de la Precisión (Accuracy)')
    plt.xlabel('Época')
    plt.ylabel('Exactitud')
    plt.grid(True)
    plt.legend()

    # Gráfica de Pérdida (Loss)
    plt.subplot(1, 2, 2)
    plt.plot(epocas, historial['train_loss'], 'b-o', label='Entrenamiento')
    plt.plot(epocas, historial['val_loss'], 'r-o', label='Validación')
    plt.title('Evolución de la Pérdida (Cross-Entropy Loss)')
    plt.xlabel('Época')
    plt.ylabel('Pérdida')
    plt.grid(True)
    plt.legend()

    plt.tight_layout()
    plt.savefig(PLOT_SAVE_PATH, dpi=300)
    print(f"[+] Gráfica de entrenamiento guardada en: {PLOT_SAVE_PATH}")


def entrenar_modelo():
    os.makedirs(MODEL_SAVE_DIR, exist_ok=True)

    # 3. Cargar imágenes particionadas
    if not os.path.exists(DATA_DIR):
        print(f"[-] Error: No existe '{DATA_DIR}'. Ejecuta primero prepare_dataset.py.")
        return

    image_datasets = {
        x: datasets.ImageFolder(os.path.join(DATA_DIR, x), data_transforms[x])
        for x in ['train', 'val']
    }
    dataloaders = {
        x: DataLoader(image_datasets[x], batch_size=BATCH_SIZE, shuffle=(x == 'train'), num_workers=2, pin_memory=True if torch.cuda.is_available() else False)
        for x in ['train', 'val']
    }
    dataset_sizes = {x: len(image_datasets[x]) for x in ['train', 'val']}
    class_names = image_datasets['train'].classes
    num_classes = len(class_names)

    print(f"[*] Clases a entrenar: {class_names} ({num_classes} clases)")
    print(f"[*] Muestras en Train: {dataset_sizes['train']} | Muestras en Val: {dataset_sizes['val']}")
    print(f"[*] Dispositivo de cómputo en uso: {device}")

    # 4. Cargar arquitectura ResNet-18 preentrenada
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)

    # Congelar capas base para Transfer Learning inicial
    for param in model.parameters():
        param.requires_grad = False

    # Descongelar el último bloque residual (layer4) para afinar características histológicas
    for param in model.layer4.parameters():
        param.requires_grad = True

    # Reemplazar la capa fully connected (fc) por el número de clases de tu dataset
    num_ftrs = model.fc.in_features
    model.fc = nn.Linear(num_ftrs, num_classes)
    model = model.to(device)

    criterion = nn.CrossEntropyLoss()
    # Optimizador Adam sobre layer4 y fc
    optimizer = optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=LEARNING_RATE
    )

    best_model_wts = copy.deepcopy(model.state_dict())
    best_acc = 0.0

    historial = {
        'train_loss': [], 'train_acc': [],
        'val_loss': [], 'val_acc': []
    }

    inicio_tiempo = time.time()

    # 5. Bucle principal de entrenamiento
    for epoch in range(NUM_EPOCHS):
        print(f"\nÉpoca {epoch + 1}/{NUM_EPOCHS}")
        print("-" * 25)

        for phase in ['train', 'val']:
            if phase == 'train':
                model.train()
            else:
                model.eval()

            running_loss = 0.0
            running_corrects = 0

            for inputs, labels in dataloaders[phase]:
                inputs = inputs.to(device)
                labels = labels.to(device)

                optimizer.zero_grad()

                with torch.set_grad_enabled(phase == 'train'):
                    outputs = model(inputs)
                    _, preds = torch.max(outputs, 1)
                    loss = criterion(outputs, labels)

                    if phase == 'train':
                        loss.backward()
                        optimizer.step()

                running_loss += loss.item() * inputs.size(0)
                running_corrects += torch.sum(preds == labels.data)

            epoch_loss = running_loss / dataset_sizes[phase]
            epoch_acc = (running_corrects.double() / dataset_sizes[phase]).item()

            historial[f'{phase}_loss'].append(epoch_loss)
            historial[f'{phase}_acc'].append(epoch_acc)

            print(f"[{phase.upper():5s}] Pérdida: {epoch_loss:.4f} | Precisión: {epoch_acc * 100:.2f}%")

            # Guardar el mejor modelo según validación
            if phase == 'val' and epoch_acc > best_acc:
                best_acc = epoch_acc
                best_model_wts = copy.deepcopy(model.state_dict())

    tiempo_total = time.time() - inicio_tiempo
    print(f"\n[+] Entrenamiento completado en {tiempo_total // 60:.0f}m {tiempo_total % 60:.0f}s")
    print(f"[+] Mejor Precisión en Validación: {best_acc * 100:.2f}%")

    # Guardar checkpoint
    torch.save({
        'state_dict': best_model_wts,
        'classes': class_names
    }, MODEL_SAVE_PATH)
    print(f"[+] Pesos óptimos guardados en: {MODEL_SAVE_PATH}")

    # Generar visualización
    guardar_grafica_rendimiento(historial)


if __name__ == "__main__":
    entrenar_modelo()
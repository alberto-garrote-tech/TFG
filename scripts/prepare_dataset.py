import os
import shutil
import random

# Configuración de rutas
RAW_DIR = os.path.join("data", "raw")
OUTPUT_DIR = os.path.join("data", "processed")
SPLIT_RATIO = 0.8  # 80% entrenamiento, 20% validación
SEED = 42
EXTENSIONES_VALIDAS = ('.png', '.jpg', '.jpeg', '.tif', '.tiff')


def preparar_dataset():
    if not os.path.exists(RAW_DIR):
        print(f"[-] Error: No existe el directorio de origen '{RAW_DIR}'.")
        print("    Asegúrate de tener tus imágenes dentro de data/raw/Benigno y data/raw/Maligno.")
        return

    # Fijar semilla para reproducibilidad experimental
    random.seed(SEED)

    # Detectar carpetas de clases presentes en data/raw
    clases = [d for d in os.listdir(RAW_DIR) if os.path.isdir(os.path.join(RAW_DIR, d))]
    
    if not clases:
        print(f"[-] Error: No se encontraron subcarpetas de clases dentro de '{RAW_DIR}'.")
        return

    print(f"[*] Clases detectadas en data/raw: {clases}")
    print(f"[*] Partición configurada: {int(SPLIT_RATIO * 100)}% Train / {int((1 - SPLIT_RATIO) * 100)}% Val")

    # Crear la estructura de carpetas en data/processed
    for split in ['train', 'val']:
        for clase in clases:
            os.makedirs(os.path.join(OUTPUT_DIR, split, clase), exist_ok=True)

    total_train = 0
    total_val = 0

    # Procesar cada clase por separado para mantener el balanceo
    for clase in clases:
        ruta_clase = os.path.join(RAW_DIR, clase)
        
        # Obtener todas las imágenes válidas
        imagenes = [
            f for f in os.listdir(ruta_clase)
            if f.lower().endswith(EXTENSIONES_VALIDAS) and os.path.isfile(os.path.join(ruta_clase, f))
        ]

        if not imagenes:
            print(f"[!] Advertencia: La clase '{clase}' no contiene imágenes con extensiones válidas.")
            continue

        # Mezclar aleatoriamente
        random.shuffle(imagenes)

        # Calcular punto de corte
        punto_corte = int(len(imagenes) * SPLIT_RATIO)
        train_imgs = imagenes[:punto_corte]
        val_imgs = imagenes[punto_corte:]

        # Copiar a data/processed/train/
        for img in train_imgs:
            origen = os.path.join(ruta_clase, img)
            destino = os.path.join(OUTPUT_DIR, 'train', clase, img)
            shutil.copy2(origen, destino)

        # Copiar a data/processed/val/
        for img in val_imgs:
            origen = os.path.join(ruta_clase, img)
            destino = os.path.join(OUTPUT_DIR, 'val', clase, img)
            shutil.copy2(origen, destino)

        total_train += len(train_imgs)
        total_val += len(val_imgs)

        print(f"[*] Clase '{clase}': {len(train_imgs)} train | {len(val_imgs)} val (Total: {len(imagenes)})")

    print("\n[+] Partición finalizada con éxito:")
    print(f"    - Total imágenes en Train: {total_train}")
    print(f"    - Total imágenes en Val:   {total_val}")
    print(f"    - Directorio generado:     {os.path.abspath(OUTPUT_DIR)}")


if __name__ == "__main__":
    preparar_dataset()
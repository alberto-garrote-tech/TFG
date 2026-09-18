import os
import shutil
import kagglehub

DESTINO_BASE = os.path.join("data", "raw")
DIR_BENIGNO = os.path.join(DESTINO_BASE, "Benigno")
DIR_MALIGNO = os.path.join(DESTINO_BASE, "Maligno")

DATASET_HANDLE = "ambarish/breakhis"

def organizar_dataset(ruta_descarga: str):
    os.makedirs(DIR_BENIGNO, exist_ok=True)
    os.makedirs(DIR_MALIGNO, exist_ok=True)

    contador_benigno = 0
    contador_maligno = 0
    extensiones_validas = (".png", ".jpg", ".jpeg")

    print("[*] Procesando y organizando imagenes hacia data/raw...")

    for root, _, files in os.walk(ruta_descarga):
        for file in files:
            if file.lower().endswith(extensiones_validas):
                ruta_completa = os.path.join(root, file)
                ruta_lower = ruta_completa.lower()

                if "benign" in ruta_lower:
                    destino = os.path.join(DIR_BENIGNO, f"b_{contador_benigno}_{file}")
                    shutil.copy2(ruta_completa, destino)
                    contador_benigno += 1
                elif "malignant" in ruta_lower:
                    destino = os.path.join(DIR_MALIGNO, f"m_{contador_maligno}_{file}")
                    shutil.copy2(ruta_completa, destino)
                    contador_maligno += 1

    print("\n[+] Organizacion completada:")
    print(f"    - Muestras benignas copiadas: {contador_benigno}")
    print(f"    - Muestras malignas copiadas: {contador_maligno}")
    print(f"    - Directorio de salida: {os.path.abspath(DESTINO_BASE)}")

def main():
    print(f"[*] Descargando dataset '{DATASET_HANDLE}' via kagglehub...")
    path_descarga = kagglehub.dataset_download(DATASET_HANDLE)
    print(f"[+] Dataset descargado en cache: {path_descarga}")
    organizar_dataset(path_descarga)

if __name__ == "__main__":
    main()

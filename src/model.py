import torch
import torchvision.transforms as transforms
from torchvision.models import resnet18, ResNet18_Weights
from PIL import Image

class ClasificadorPyTorch:
    def __init__(self):
        """
        Carga el modelo preentrenado ResNet18 y define las
        transformaciones necesarias para las imágenes de entrada.
        """
        # 1. Cargar pesos preentrenados oficiales de ImageNet
        self.weights = ResNet18_Weights.DEFAULT
        self.model = resnet18(weights=self.weights)
        
        # Poner el modelo en modo evaluación (desactiva Dropout, BatchNorm, etc.)
        self.model.eval()
        
        # Obtener las categorías/etiquetas originales
        self.categories = self.weights.meta["categories"]

        # 2. Pipeline de preprocesamiento estándar de PyTorch
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406], 
                std=[0.229, 0.224, 0.225]
            )
        ])

    def preprocesar_imagen(self, imagen_pil: Image.Image) -> torch.Tensor:
        """Convierte una imagen PIL a un Tensor listo para la red neuronal."""
        # Asegurar que la imagen está en formato RGB (3 canales)
        if imagen_pil.mode != "RGB":
            imagen_pil = imagen_pil.convert("RGB")
            
        tensor_imagen = self.transform(imagen_pil)
        # Añadir dimensión de batch: (3, 224, 224) -> (1, 3, 224, 224)
        return tensor_imagen.unsqueeze(0)

    def predecir(self, imagen_pil: Image.Image, top_k: int = 3) -> dict:
        """
        Ejecuta el paso de inferencia (Feed-Forward) y devuelve
        las top-k clases más probables con sus porcentajes.
        """
        tensor_entrada = self.preprocesar_imagen(imagen_pil)

        # Ejecutar inferencia sin calcular gradientes (ahorra memoria y tiempo)
        with torch.no_grad():
            outputs = self.model(tensor_entrada)
            # Convertir logits en probabilidades con Softmax
            probabilities = torch.nn.functional.softmax(outputs[0], dim=0)

        # Extraer las top-k clases con mayor probabilidad
        top_prob, top_catid = torch.topk(probabilities, top_k)

        top_predicciones = {}
        for i in range(top_k):
            clase_nombre = self.categories[top_catid[i]].capitalize()
            porcentaje = float(top_prob[i]) * 100
            top_predicciones[clase_nombre] = round(porcentaje, 2)

        # La clase con mayor probabilidad
        clase_principal = list(top_predicciones.keys())[0]
        confianza_principal = float(top_prob[0])

        return {
            "clase_principal": clase_principal,
            "confianza": confianza_principal,
            "detalles": f"Inferencia ejecutada con éxito sobre arquitectura ResNet-18 en PyTorch.",
            "top_predicciones": top_predicciones
        }
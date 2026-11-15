import os
import torch
import torch.nn as nn
import numpy as np
import cv2
from PIL import Image
import torchvision.transforms as transforms
from torchvision.models import resnet18, ResNet18_Weights

class DiagnosticoOncologicoModel:
    def __init__(self, weights_path: str = None, classes: list = None):
        self.device = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
        self.classes = classes if classes else ["Benigno", "Maligno"]
        
        # Arquitectura base
        self.model = resnet18(weights=ResNet18_Weights.DEFAULT)
        num_ftrs = self.model.fc.in_features
        self.model.fc = nn.Linear(num_ftrs, len(self.classes))
        
        # Cargar pesos entrenados si existen
        if weights_path and os.path.exists(weights_path):
            checkpoint = torch.load(weights_path, map_location=self.device)
            state_dict = checkpoint.get("state_dict", checkpoint)
            self.model.load_state_dict(state_dict)
            
        self.model.to(self.device)
        self.model.eval()

        # Hooks para Grad-CAM sobre la última capa convolucional
        self.gradients = None
        self.activations = None
        self._register_hooks()

        # Pipeline de preprocesamiento clínico
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

    def _register_hooks(self):
        target_layer = self.model.layer4[-1]
        def forward_hook(module, input, output):
            self.activations = output.detach()
        def backward_hook(module, grad_input, grad_output):
            self.gradients = grad_output[0].detach()

        target_layer.register_forward_hook(forward_hook)
        target_layer.register_full_backward_hook(backward_hook)

    def preprocesar(self, imagen_pil: Image.Image) -> torch.Tensor:
        if imagen_pil.mode != "RGB":
            imagen_pil = imagen_pil.convert("RGB")
        return self.transform(imagen_pil).unsqueeze(0).to(self.device)

    def inferir_y_explicar(self, imagen_pil: Image.Image, umbral_activacion: float = 0.4):
        tensor = self.preprocesar(imagen_pil)
        tensor.requires_grad = True
        
        output = self.model(tensor)
        probs = torch.nn.functional.softmax(output[0], dim=0)
        
        score, pred_idx = torch.max(probs, dim=0)
        clase_predicha = self.classes[pred_idx.item()]
        confianza = score.item()

        # Grad-CAM backward pass
        self.model.zero_grad()
        output[0, pred_idx].backward()

        # Ponderación de canales según gradientes medios
        pooled_gradients = torch.mean(self.gradients, dim=[0, 2, 3])
        for i in range(self.activations.size(1)):
            self.activations[:, i, :, :] *= pooled_gradients[i]

        heatmap = torch.mean(self.activations, dim=1).squeeze().cpu().numpy()
        heatmap = np.maximum(heatmap, 0)
        if np.max(heatmap) > 0:
            heatmap /= np.max(heatmap)

        # Dimensiones originales de la imagen de la biopsia
        img_np = np.array(imagen_pil.convert("RGB"))
        h_orig, w_orig = img_np.shape[:2]

        # Redimensionar el heatmap al tamaño original de la biopsia
        heatmap_resized = cv2.resize(heatmap, (w_orig, h_orig))

        # =========================================================================
        # NUEVO: CÁLCULO DE PORCENTAJE DE ÁREA AFECTADA (DESCARTANDO FONDO BLANCO)
        # =========================================================================
        # 1. Convertir imagen original a escala de grises para detectar el fondo blanco (brillo > 230)
        grises = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)
        mascara_tejido = grises < 230  # True donde hay tejido real analizable
        
        if mascara_tejido.sum() > 0:
            # 2. Filtrar el mapa térmico aplicando la máscara de tejido útil
            heatmap_tecido = heatmap_resized * mascara_tejido
            # 3. Contar píxeles que superan el umbral clínico respecto al total de tejido real
            pixeles_sospechosos = np.sum((heatmap_tecido > umbral_activacion) & mascara_tejido)
            porcentaje_afectacion = (pixeles_sospechosos / mascara_tejido.sum()) * 100
        else:
            porcentaje_afectacion = 0.0
        # =========================================================================

        # Superposición del mapa térmico en la imagen original
        heatmap_colored = cv2.applyColorMap(np.uint8(255 * heatmap_resized), cv2.COLORMAP_JET)
        heatmap_colored = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)
        
        superposicion = np.uint8(0.6 * img_np + 0.4 * heatmap_colored)
        imagen_cam = Image.fromarray(superposicion)

        # Desglose de probabilidades
        desglose = {self.classes[i]: round(float(probs[i].item()) * 100, 2) for i in range(len(self.classes))}

        return {
            "clase": clase_predicha,
            "confianza": confianza,
            "porcentaje_afectacion": round(float(porcentaje_afectacion), 2),  # <--- Nuevo valor devuelto
            "desglose": desglose,
            "cam_pil": imagen_cam,
            "device": str(self.device)
        }
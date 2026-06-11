#Integrity theory deep scan: backend inference API template
#Dependencies: onnxruntime, numpy, opencv-python, pillow, torchvision
import io
import numpy as np
import cv2
import onnxruntime as ort
from PIL import Image, ImageChops, ImageEnhance
import torchvision.transforms as transforms

class V9DeepfakeDetector:
    def __init__(self, onnx_model_path):
        #Providers prioritize GPU (CUDA) if available, else falls back to CPU
        providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']
        self.session = ort.InferenceSession(onnx_model_path, providers=providers)
        
        self.base_transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

    def _extract_fft(self, img_pil):
        #generates the 1024-float high-frequency map
        img_resized = img_pil.resize((256, 256), Image.Resampling.LANCZOS)
        img_np = np.array(img_resized.convert('L')) 
        
        f_transform = np.fft.fft2(img_np)
        f_shift = np.fft.fftshift(f_transform)
        magnitude_spectrum = 20 * np.log(np.abs(f_shift) + 1e-8)
        
        h, w = magnitude_spectrum.shape
        cy, cx = h // 2, w // 2
        magnitude_spectrum[cy-32:cy+32, cx-32:cx+32] = 0 
        
        high_freq_map = cv2.resize(magnitude_spectrum, (32, 32))
        return high_freq_map.flatten().astype(np.float32)

    def _generate_ela(self, img_pil, quality=90):
        #generates the Error Level Analysis forensic map in RAM
        buffer = io.BytesIO()
        img_pil.save(buffer, format="JPEG", quality=quality)
        buffer.seek(0)
        compressed_img = Image.open(buffer)
        
        ela_image = ImageChops.difference(img_pil, compressed_img)
        extrema = ela_image.getextrema()
        max_diff = max([ex[1] for ex in extrema]) if extrema else 1
        if max_diff == 0: max_diff = 1
        scale = 255.0 / max_diff
        
        return ImageEnhance.Brightness(ela_image).enhance(scale)

    def scan_image(self, image_file_bytes):
        #The main API entry point. 
        #Accepts raw image bytes (e.g. from an HTTP POST request).
        try:
            img_pil = Image.open(io.BytesIO(image_file_bytes)).convert('RGB')
        except Exception as e:
            return {"status": "error", "message": "Invalid image file format"}

        #generate mathematical streams
        spatial_tensor = self.base_transform(img_pil).numpy()
        freq_tensor = self._extract_fft(img_pil)
        
        ela_pil = self._generate_ela(img_pil)
        forensic_tensor = self.base_transform(ela_pil).numpy()

        #add batch dimension(ONNX expects [batch, channels, height, width])
        ort_inputs = {
            'spatial_stream': np.expand_dims(spatial_tensor, axis=0),
            'freq_stream': np.expand_dims(freq_tensor, axis=0),
            'forensic_stream': np.expand_dims(forensic_tensor, axis=0)
        }

        #ONNX inference
        ort_outs = self.session.run(None, ort_inputs)
        logits = ort_outs[0][0]

        #Softmax & Argmax postprocessing
        exp_logits = np.exp(logits - np.max(logits))
        probabilities = exp_logits / exp_logits.sum()
        
        predicted_class = np.argmax(probabilities)
        confidence = float(probabilities[predicted_class] * 100)

        result_label = "REAL" if predicted_class == 0 else "FAKE"

        return {
            "status": "success",
            "prediction": result_label,
            "confidence_percent": round(confidence, 2),
            "probabilities": {
                "real": float(probabilities[0]),
                "fake": float(probabilities[1])
            }
        }

#example usage
if __name__ == "__main__":
    #initialize the scanner once when the server boots
    scanner = V9DeepfakeDetector("integritytheorydeepscan.onnx")
    
    #simulate an image upload via API
    with open("test_image.jpg", "rb") as f:
        image_bytes = f.read()
        
    #scan and return JSON
    result = scanner.scan_image(image_bytes)
    print(result)

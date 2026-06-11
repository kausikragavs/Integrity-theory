#Integritytheory quickscan: backend inference API template
#Dependencies: onnxruntime, numpy, pillow
#note: PyTorch/Torchvision are intentionally removed for production speed

import io
import numpy as np
import onnxruntime as ort
from PIL import Image

class V5DeepfakeDetector:
    def __init__(self, onnx_model_path):
        #initializes the ONNXRuntime session
        #Prioritize GPU if available, fall back to CPU 
        providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']
        self.session = ort.InferenceSession(onnx_model_path, providers=providers)
        
        #get exact input names from the ONNX graph 
        self.input_names = [inp.name for inp in self.session.get_inputs()]

    def _prepare_spatial_tensor(self, img_pil):
        #Replicates torchvision resize, totensor, and normalize
        img_resized = img_pil.resize((224, 224), Image.BILINEAR)
        img_np = np.array(img_resized, dtype=np.float32) / 255.0
        
        #HWC to CHW format
        img_np = np.transpose(img_np, (2, 0, 1))
        
        #ImageNet normalization
        mean = np.array([0.485, 0.456, 0.406]).reshape(3, 1, 1)
        std = np.array([0.229, 0.224, 0.225]).reshape(3, 1, 1)
        normalized = (img_np - mean) / std
        
        return normalized.astype(np.float32)

    def _extract_fft(self, img_pil):
        #replicates the exact V5 32x32 center-crop FFT math in pure Numpy
        #resize to 256x256 and convert to grayscale
        img_gray = img_pil.resize((256, 256), Image.BILINEAR).convert('L')
        gray_np = np.array(img_gray, dtype=np.float32) / 255.0 
        
        #2D fast fourier transform
        f_transform = np.fft.fft2(gray_np)
        f_shift = np.fft.fftshift(f_transform)
        magnitude_spectrum = np.abs(f_shift)
        
        #isolate the 32x32 center frequencies(low/mid frequency trap)
        cy, cx = 128, 128
        cropped_fft = magnitude_spectrum[cy-16:cy+16, cx-16:cx+16]
        
        #apply log(1 + x) to compress the massive magnitude spikes
        cropped_fft = np.log(1 + cropped_fft)
        
        return cropped_fft.flatten().astype(np.float32)

    def _extract_metadata(self, img_pil, raw_bytes):
        #extracts standard EXIF and C2PA content credentials
        has_exif = 1.0 if img_pil.getexif() else 0.0
        has_c2pa = 0.0
        
        #fast byte scanning for content authenticity initiative signatures
        if b'JUMBF' in raw_bytes or b'c2pa' in raw_bytes:
            has_c2pa = 1.0
            
        return np.array([has_exif, has_c2pa], dtype=np.float32)

    def scan_image(self, image_file_bytes):
        #The main API entry point. 
        #accepts raw image bytes from an HTTP request.
        try:
            img_pil = Image.open(io.BytesIO(image_file_bytes)).convert('RGB')
        except Exception as e:
            return {"status": "error", "message": f"Invalid image format: {e}"}

        #generate mathematical streams
        spatial_tensor = self._prepare_spatial_tensor(img_pil)
        freq_tensor = self._extract_fft(img_pil)
        meta_tensor = self._extract_metadata(img_pil, image_file_bytes)

        #add batch dimension[batch, ...]
        ort_inputs = {
            self.input_names[0]: np.expand_dims(spatial_tensor, axis=0),
            self.input_names[1]: np.expand_dims(freq_tensor, axis=0),
            self.input_names[2]: np.expand_dims(meta_tensor, axis=0)
        }

        #ONNX inference pass
        ort_outs = self.session.run(None, ort_inputs)
        logits = ort_outs[0][0]

        #softmax & Argmax calculation
        exp_logits = np.exp(logits - np.max(logits))
        probabilities = exp_logits / exp_logits.sum()
        
        predicted_class = np.argmax(probabilities)
        confidence = float(probabilities[predicted_class] * 100)

        result_label = "REAL" if predicted_class == 0 else "FAKE"

        return {
            "status": "success",
            "prediction": result_label,
            "confidence_percent": round(confidence, 2),
            "forensic_flags": {
                "exif_detected": bool(meta_tensor[0]),
                "c2pa_detected": bool(meta_tensor[1])
            },
            "probabilities": {
                "real": float(probabilities[0]),
                "fake": float(probabilities[1])
            }
        }


if __name__ == "__main__":
    #initialize the scanner globally when the server boots
    scanner = V5DeepfakeDetector("integritytheoryquickscan.onnx")
    
    #simulate an HTTP image upload
    try:
        with open("test_image.jpg", "rb") as f:
            image_bytes = f.read()
            
        result = scanner.scan_image(image_bytes)
        print(result)
        
    except FileNotFoundError:
        print("Provide a valid 'test_image.jpg' in the directory to run the local test")

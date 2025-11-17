import base64
import os
from io import BytesIO
import torch
import requests
from typing import Optional
from PIL import Image
from qwen_vl_utils import process_vision_info
from transformers import AutoModelForImageTextToText, AutoProcessor, GenerationConfig
from config import MODEL_NAME, DEVICE, DTYPE

MODEL_SERVER_URL = os.environ.get('MODEL_SERVER_URL', 'http://localhost:5000')
USE_SERVER = os.environ.get('USE_MODEL_SERVER', 'true').lower() == 'true'

class Model:
    
    def __init__(self, model_name: Optional[str] = None, device: Optional[str] = None, use_server: Optional[bool] = None):
        self.model_name = model_name or MODEL_NAME
        self.device = device or DEVICE
        self.use_server = use_server if use_server is not None else USE_SERVER
        self.server_url = MODEL_SERVER_URL
        self.model = None
        self.processor = None
        
        if self.use_server:
            
            if self._check_server():
                print(f"  [ADK Model] Connected to model server at {self.server_url}")
                return
            else:
                raise RuntimeError(
                    f"[ADK Model] Model server at {self.server_url} is not reachable. "
                    "Start the server or set USE_MODEL_SERVER=false to load locally."
                )
        
        print(f"  [ADK Model] Loading {self.model_name} on {self.device}")
        
        self.processor = AutoProcessor.from_pretrained(
            self.model_name, 
            trust_remote_code=True
        )
        
        self.model = AutoModelForImageTextToText.from_pretrained(
            self.model_name,
            dtype=DTYPE if self.device == "cuda" else torch.float32,
            attn_implementation="sdpa",
            device_map="cuda:0" if self.device == "cuda" else "cpu",
        )
        
        print(f"  ✓ [ADK Model] Ready on {self.device}")
    
    def _check_server(self) -> bool:
        try:
            response = requests.get(f"{self.server_url}/health", timeout=2)
            return response.status_code == 200 and response.json().get('model_loaded', False)
        except:
            return False
    
    def generate(
        self, 
        prompt: str, 
        max_tokens: int = 2048,
        temperature: float = 0.0,
        **kwargs
    ) -> str:
        if self.use_server:
            return self._generate_via_server(prompt, max_tokens, temperature, **kwargs)
        else:
            return self._generate_direct(prompt, max_tokens, temperature, **kwargs)
    
    def _generate_via_server(self, prompt: str, max_tokens: int, temperature: float, **kwargs) -> str:
        try:
            response = requests.post(
                f"{self.server_url}/generate",
                json={
                    'prompt': prompt,
                    'max_tokens': max_tokens,
                    'temperature': temperature,
                    **kwargs
                },
                timeout=300
            )
            response.raise_for_status()
            result = response.json()
            if result.get('status') == 'error':
                raise RuntimeError(f"Server error: {result.get('error')}")
            return result.get('response', '')
        except requests.exceptions.RequestException as e:
            raise RuntimeError(f"Failed to connect to model server: {e}")
    
    def _generate_direct(self, prompt: str, max_tokens: int, temperature: float, **kwargs) -> str:
        messages = [{"role": "user", "content": [{"type": "text", "text": prompt}]}]
        
        text = self.processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )
        
        inputs = self.processor(
            text=[text],
            padding=True,
            return_tensors="pt"
        )
        
        if hasattr(self.model, 'device'):
            model_device = self.model.device
        elif hasattr(self.model, 'hf_device_map'):
            model_device = next(self.model.parameters()).device
        else:
            model_device = torch.device(self.device)
        
        inputs = inputs.to(model_device)
        
        with torch.no_grad():
            out_ids = self.model.generate(
                **inputs,
                max_new_tokens=max_tokens,
                do_sample=temperature > 0.0,
                temperature=temperature if temperature > 0.0 else None,
                top_p=kwargs.get('top_p', 1.0),
                num_beams=kwargs.get('num_beams', 1),
                repetition_penalty=kwargs.get('repetition_penalty', 1.0),
                use_cache=kwargs.get('use_cache', True),
            )
        
        trimmed = [o[len(i):] for i, o in zip(inputs['input_ids'], out_ids)]
        response = self.processor.batch_decode(
            trimmed,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False
        )[0]
        
        return response
    
    def transcribe_image(
        self,
        image: Image.Image,
        instruction: str,
        max_tokens: int = 750
    ) -> str:
        if self.use_server:
            return self._transcribe_image_via_server(image, instruction, max_tokens)
        return self._transcribe_image_direct(image, instruction, max_tokens)
    
    def _transcribe_image_via_server(
        self,
        image: Image.Image,
        instruction: str,
        max_tokens: int
    ) -> str:
        buffer = BytesIO()
        image.save(buffer, format="PNG")
        image_b64 = base64.b64encode(buffer.getvalue()).decode("utf-8")
        try:
            response = requests.post(
                f"{self.server_url}/vision_transcribe",
                json={
                    "image": image_b64,
                    "instruction": instruction,
                    "max_tokens": max_tokens,
                },
                timeout=300
            )
            response.raise_for_status()
            payload = response.json()
            if payload.get("status") != "success":
                raise RuntimeError(payload.get("error", "Unknown OCR server error"))
            return payload.get("response", "")
        except requests.exceptions.RequestException as e:
            raise RuntimeError(f"OCR server request failed: {e}")
    
    def _transcribe_image_direct(
        self,
        image: Image.Image,
        instruction: str,
        max_tokens: int
    ) -> str:
        if self.processor is None or self.model is None:
            raise RuntimeError("Model not initialized for direct generation")
        
        messages = [{
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": instruction},
            ]
        }]
        text = self.processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )
        image_inputs, video_inputs = process_vision_info(messages)
        inputs = self.processor(
            text=[text],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt"
        )
        
        if hasattr(self.model, 'device'):
            model_device = self.model.device
        elif hasattr(self.model, 'hf_device_map'):
            model_device = next(self.model.parameters()).device
        else:
            model_device = torch.device(self.device if torch.cuda.is_available() else "cpu")
        
        inputs = inputs.to(model_device)
        
        out_ids = self.model.generate(
            **inputs,
            generation_config=GenerationConfig(
                max_new_tokens=max_tokens,
                do_sample=False,
                temperature=0.0,
                num_beams=1,
                repetition_penalty=1.0,
            ),
        )
        
        trimmed = [o[len(i):] for i, o in zip(inputs['input_ids'], out_ids)]
        response = self.processor.batch_decode(
            trimmed,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False
        )[0]
        return response
    
    def close(self):
        if self.use_server:

            return
        
        if hasattr(self, 'model') and self.model is not None:
            del self.model
        if hasattr(self, 'processor') and self.processor is not None:
            del self.processor
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

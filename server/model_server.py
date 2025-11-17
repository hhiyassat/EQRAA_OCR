import base64
import os
import sys
import signal
from io import BytesIO
import torch
from flask import Flask, request, jsonify
from transformers import AutoModelForImageTextToText, AutoProcessor
from PIL import Image
from qwen_vl_utils import process_vision_info

script_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(script_dir)
sys.path.insert(0, parent_dir)

import config
MODEL_NAME = config.MODEL_NAME
DEVICE = config.DEVICE
DTYPE = config.DTYPE

app = Flask(__name__)
model_instance = None
processor_instance = None

def load_model():
    global model_instance, processor_instance
    
    if model_instance is not None:
        return model_instance, processor_instance
    
    print(f"[Model Server] Loading {MODEL_NAME} on {DEVICE}...")
    
    processor_instance = AutoProcessor.from_pretrained(
        MODEL_NAME, 
        trust_remote_code=True
    )
    
    model_instance = AutoModelForImageTextToText.from_pretrained(
        MODEL_NAME,
        dtype=DTYPE if DEVICE == "cuda" else torch.float32,
        attn_implementation="sdpa",
        device_map="cuda:0" if DEVICE == "cuda" else "cpu",
    )
    
    print(f"[Model Server] ✓ Model ready on {DEVICE}")
    return model_instance, processor_instance

@app.route('/health', methods=['GET'])
def health():
    return jsonify({"status": "ok", "model_loaded": model_instance is not None})

@app.route('/generate', methods=['POST'])
def generate():
    global model_instance, processor_instance
    
    if model_instance is None:
        model_instance, processor_instance = load_model()
    
    try:
        data = request.json
        prompt = data.get('prompt', '')
        max_tokens = data.get('max_tokens', 2048)
        temperature = data.get('temperature', 0.0)
        
        messages = [{"role": "user", "content": [{"type": "text", "text": prompt}]}]
        
        text = processor_instance.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )
        
        inputs = processor_instance(
            text=[text],
            padding=True,
            return_tensors="pt"
        )
        
        if hasattr(model_instance, 'device'):
            model_device = model_instance.device
        elif hasattr(model_instance, 'hf_device_map'):
            model_device = next(model_instance.parameters()).device
        else:
            model_device = torch.device(DEVICE)
        
        inputs = inputs.to(model_device)
        
        with torch.no_grad():
            out_ids = model_instance.generate(
                **inputs,
                max_new_tokens=max_tokens,
                do_sample=temperature > 0.0,
                temperature=temperature if temperature > 0.0 else None,
                top_p=data.get('top_p', 1.0),
                num_beams=data.get('num_beams', 1),
                repetition_penalty=data.get('repetition_penalty', 1.0),
                use_cache=data.get('use_cache', True),
            )
        
        trimmed = [o[len(i):] for i, o in zip(inputs['input_ids'], out_ids)]
        response = processor_instance.batch_decode(
            trimmed,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False
        )[0]
        
        return jsonify({"response": response, "status": "success"})
    
    except Exception as e:
        return jsonify({"error": str(e), "status": "error"}), 500

@app.route('/vision_transcribe', methods=['POST'])
def vision_transcribe():
    global model_instance, processor_instance

    if model_instance is None:
        model_instance, processor_instance = load_model()

    try:
        data = request.json or {}
        image_b64 = data.get('image')
        instruction = data.get('instruction', '')
        max_tokens = data.get('max_tokens', 750)
        if not image_b64:
            return jsonify({"error": "Missing image payload", "status": "error"}), 400

        image_bytes = base64.b64decode(image_b64)
        image = Image.open(BytesIO(image_bytes)).convert("RGB")

        messages = [{
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": instruction},
            ],
        }]

        text = processor_instance.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )
        image_inputs, video_inputs = process_vision_info(messages)
        inputs = processor_instance(
            text=[text],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
        )

        if hasattr(model_instance, 'device'):
            model_device = model_instance.device
        elif hasattr(model_instance, 'hf_device_map'):
            model_device = next(model_instance.parameters()).device
        else:
            model_device = torch.device(DEVICE)

        inputs = inputs.to(model_device)

        out_ids = model_instance.generate(
            **inputs,
            max_new_tokens=max_tokens,
            do_sample=False,
            temperature=0.0,
            num_beams=1,
            repetition_penalty=1.0,
        )

        trimmed = [o[len(i):] for i, o in zip(inputs['input_ids'], out_ids)]
        response = processor_instance.batch_decode(
            trimmed,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False
        )[0]

        return jsonify({"response": response, "status": "success"})

    except Exception as e:
        return jsonify({"error": str(e), "status": "error"}), 500

def cleanup(signum, frame):
    global model_instance, processor_instance
    print("\n[Model Server] Shutting down...")
    if model_instance is not None:
        del model_instance
    if processor_instance is not None:
        del processor_instance
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    sys.exit(0)

if __name__ == '__main__':
    signal.signal(signal.SIGINT, cleanup)
    signal.signal(signal.SIGTERM, cleanup)
    
    print("=" * 70)
    print("ADK Model Server - Starting...")
    print("=" * 70)
    load_model()
    
    port = int(os.environ.get('MODEL_SERVER_PORT', 5000))
    print(f"\n[Model Server] Server running on http://localhost:{port}")
    print(f"[Model Server] Health check: http://localhost:{port}/health")
    print(f"[Model Server] Press Ctrl+C to stop\n")
    
    app.run(host='0.0.0.0', port=port, threaded=True, debug=False)

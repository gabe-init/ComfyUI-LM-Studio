import requests
import json
import time
import re
import os
import tempfile
import numpy as np
from PIL import Image
from typing import Optional, Dict, Tuple, Any

# Try to import LM Studio SDK
try:
    import lmstudio as lms
    HAS_SDK = True
    print("LM Studio SDK found and loaded")
except ImportError:
    lms = None
    HAS_SDK = False
    print("LM Studio SDK not found. Using API fallback. Install SDK with: pip install lmstudio")

class LMStudioNode:
    """
    Unified LM Studio Chat Interface with Vision Support
    Supports both text-only and text+image inputs
    """
    # Class-level cache for model listing to prevent network spam
    _models_cache = {} 
    CACHE_TTL = 30 # Seconds

    def __init__(self):
        self.default_stats = "Tokens per Second: 0.00\nInput Tokens: 0\nOutput Tokens: 0"

    @classmethod
    def INPUT_TYPES(cls) -> Dict[str, Any]:
        return {
            "required": {
                "system_prompt": ("STRING", {
                    "multiline": True,
                    "default": "You are a helpful assistant."
                }),
                "user_message": ("STRING", {
                    "multiline": True,
                    "default": "Describe this image in detail"
                }),
                "model_id": ("STRING", {
                    "multiline": False,
                    "default": "TheBloke/Mistral-7B-Instruct-v0.2-GGUF"
                }),
                "server_address": ("STRING", {
                    "multiline": False,
                    "default": "http://127.0.0.1:1234"
                }),
                "temperature": ("FLOAT", {
                    "default": 0.7,
                    "min": 0.0,
                    "max": 1.0,
                    "step": 0.01
                }),
                "max_tokens": ("INT", {
                    "default": 1000,
                    "min": 1,
                    "max": 4096,
                    "step": 1
                }),
                "thinking_tokens": ("BOOLEAN", {
                    "default": True,
                    "label": "Include thinking tokens"
                }),
                "use_sdk": ("BOOLEAN", {
                    "default": True,
                    "label": "Use SDK (if available)"
                }),
            },
            "optional": {
                "image": ("IMAGE",),
                "debug": ("BOOLEAN", {
                    "default": False
                }),
            }
        }

    RETURN_TYPES = ("STRING", "STRING", "STRING")
    RETURN_NAMES = ("response", "stats", "available_models")
    FUNCTION = "get_response"
    CATEGORY = "LM Studio"

    def _clean_thinking_tokens(self, text: str) -> str:
        """Remove thinking tokens from text if needed"""
        return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()

    def _prepare_image(self, image: np.ndarray, debug: bool = False) -> Optional[str]:
        """Convert numpy array to temporary file for SDK"""
        try:
            pil_image = Image.fromarray(np.uint8(image[0] * 255))
            with tempfile.NamedTemporaryFile(suffix='.jpg', delete=False) as temp_file:
                temp_path = temp_file.name
                pil_image.save(temp_path, format="JPEG")
            return temp_path
        except Exception as e:
            if debug: print(f"Debug: Error preparing image: {str(e)}")
            return None

    def _format_stats(self, tokens_per_sec: float, input_tokens: int, output_tokens: int) -> str:
        return (
            f"Tokens per Second: {tokens_per_sec:.2f}\n"
            f"Input Tokens: {input_tokens}\n"
            f"Output Tokens: {output_tokens}"
        )

    def get_response(self, system_prompt: str, user_message: str, model_id: str, 
                    server_address: str, temperature: float, max_tokens: int,
                    thinking_tokens: bool, use_sdk: bool = True, 
                    image: Optional[np.ndarray] = None, debug: bool = False) -> Tuple[str, str, str]:
        
        available_models = self._get_available_models(server_address)

        if not thinking_tokens:
            user_message = self._clean_thinking_tokens(user_message)

        if debug:
            print(f"Debug: Model: {model_id} | SDK: {use_sdk} | Image: {image is not None}")

        if HAS_SDK and use_sdk:
            resp, stats = self._get_response_sdk(
                system_prompt, user_message, model_id, server_address,
                temperature, max_tokens, thinking_tokens, image, debug
            )
        else:
            resp, stats = self._get_response_api(
                system_prompt, user_message, model_id, server_address, 
                temperature, max_tokens, thinking_tokens, image, debug
            )

        return (resp, stats, available_models)

    def _get_response_sdk(self, system_prompt: str, user_message: str, model_id: str,
                         server_address: str, temperature: float, max_tokens: int, thinking_tokens: bool,
                         image: Optional[np.ndarray] = None, debug: bool = False) -> Tuple[str, str]:
        temp_path = None
        try:
            # Normalize host:port for SDK
            remote_host = re.sub(r'^https?://', '', server_address).split('/')[0]

            try:
                lms.configure_default_client(remote_host)
            except Exception as e:
                if "already created" not in str(e) and debug:
                    print(f"SDK Config Info: {e}")

            model = lms.llm(model_id)
            chat = lms.Chat(system_prompt)
            
            if image is not None:
                temp_path = self._prepare_image(image, debug)
                if temp_path:
                    image_handle = lms.prepare_image(temp_path)
                    chat.add_user_message(user_message, images=[image_handle])
                else:
                    chat.add_user_message(user_message)
            else:
                chat.add_user_message(user_message)
            
            result = model.respond(chat, config={"temperature": temperature, "maxTokens": max_tokens})
            
            output = result.content
            if not thinking_tokens:
                output = self._clean_thinking_tokens(output)
            
            stats_str = self._format_stats(
                getattr(result.stats, 'tokens_per_second', 0.0),
                getattr(result.stats, 'prompt_tokens_count', 0),
                getattr(result.stats, 'predicted_tokens_count', 0)
            )
            return (output, stats_str)
            
        except Exception as e:
            return (f"SDK Error: {str(e)}", self.default_stats)
        finally:
            if temp_path and os.path.exists(temp_path):
                os.unlink(temp_path)

    def _get_response_api(self, system_prompt: str, user_message: str, model_id: str,
                         server_address: str, temperature: float, max_tokens: int, thinking_tokens: bool,
                         image: Optional[np.ndarray] = None, debug: bool = False) -> Tuple[str, str]:
        import base64
        from io import BytesIO

        # Normalize URL for API
        url_base = server_address if "://" in server_address else f"http://{server_address}"
        url = f"{url_base.rstrip('/')}/v1/chat/completions"
        
        if image is not None:
            try:
                pil_img = Image.fromarray(np.uint8(image[0] * 255))
                buffered = BytesIO()
                pil_img.save(buffered, format="JPEG", quality=85)
                img_str = base64.b64encode(buffered.getvalue()).decode("utf-8")
                
                user_content = [
                    {"type": "text", "text": user_message},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{img_str}"}}
                ]
            except Exception as e:
                return (f"API Image Conversion Error: {str(e)}", self.default_stats)
        else:
            user_content = user_message

        payload = {
            "model": model_id,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content}
            ],
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": False
        }

        try:
            response = requests.post(url, json=payload, timeout=120)
            response.raise_for_status()
            result = response.json()

            output = result['choices'][0]['message']['content']
            if not thinking_tokens:
                output = self._clean_thinking_tokens(output)

            usage = result.get('usage', {})
            stats_str = self._format_stats(0.0, usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0))
            return (output, stats_str)
        except Exception as e:
            return (f"API Error: {str(e)}", self.default_stats)

    def _get_available_models(self, server_address: str) -> str:
        """Fetch models with per-server caching and robust URL handling"""
        now = time.time()
        
        # Normalize URL to use as a unique cache key
        url_base = server_address if "://" in server_address else f"http://{server_address}"
        url_base = url_base.rstrip('/')
        url = f"{url_base}/v1/models"
        
        # Check if we have a valid cache entry for THIS specific server
        if url_base in self._models_cache:
            cache_entry = self._models_cache[url_base]
            if now - cache_entry["last_fetch"] < self.CACHE_TTL:
                return cache_entry["data"]

        try:
            response = requests.get(url, timeout=3)
            if response.status_code == 200:
                models = response.json().get("data", [])
                result = "\n".join([m["id"] for m in models]) if models else "No models loaded."
                
                # Update cache for this specific URL
                self._models_cache[url_base] = {
                    "data": result,
                    "last_fetch": now
                }
                return result
            return "Server Error"
        except Exception:
            return "Connection failed"

NODE_CLASS_MAPPINGS = {"LMStudioNode": LMStudioNode}
NODE_DISPLAY_NAME_MAPPINGS = {"LMStudioNode": "LM Studio Chat Interface"}
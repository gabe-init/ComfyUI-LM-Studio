import requests
import json
import re
import os
import tempfile
import time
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
                    "default": "Explain quantum computing in simple terms"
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
                    "step": 0.01,
                    "display": "number"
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
        """Convert numpy array to temporary file and return path"""
        try:
            # Convert numpy array to PIL Image
            pil_image = Image.fromarray(np.uint8(image[0] * 255))
            
            # Create a temporary file
            with tempfile.NamedTemporaryFile(suffix='.jpg', delete=False) as temp_file:
                temp_path = temp_file.name
                pil_image.save(temp_path, format="JPEG")
            
            if debug:
                print(f"Debug: Saved image to temporary file: {temp_path}")
            
            return temp_path
        except Exception as e:
            if debug:
                print(f"Debug: Error preparing image: {str(e)}")
            return None

    def _format_stats(self, tokens_per_sec: float, input_tokens: int, output_tokens: int) -> str:
        """Format statistics output"""
        return (
            f"Tokens per Second: {tokens_per_sec:.2f}\n"
            f"Input Tokens: {input_tokens}\n"
            f"Output Tokens: {output_tokens}"
        )

    def get_response(self, system_prompt: str, user_message: str, model_id: str, 
                    server_address: str, temperature: float, max_tokens: int,
                    thinking_tokens: bool, use_sdk: bool = True, 
                    image: Optional[np.ndarray] = None, debug: bool = False) -> Tuple[str, str, str]:
        """Main entry point for getting LM Studio response"""
        
        # 1. Fetch available models for the new output pin
        available_models = self._get_available_models(server_address)

        # 2. RESTORED: Clean message content if thinking tokens disabled
        if not thinking_tokens:
            user_message = self._clean_thinking_tokens(user_message)

        # 3. RESTORED: Detailed Debug information
        if debug:
            print(f"Debug: Starting get_response method")
            print(f"Debug: Model: {model_id}")
            print(f"Debug: Server: {server_address}")
            print(f"Debug: Use SDK: {use_sdk}")
            print(f"Debug: Has image: {image is not None}")
            if image is not None:
                print(f"Debug: Image shape: {image.shape}")

        # 4. Route to appropriate method with all parameters passed
        if HAS_SDK and use_sdk:
            resp, stats = self._get_response_sdk(
                system_prompt, user_message, model_id, server_address,
                temperature, max_tokens, thinking_tokens, image, debug
            )
        else:
            # Note: We now pass 'image' and 'debug' to the API fallback too
            resp, stats = self._get_response_api(
                system_prompt, user_message, model_id, server_address, 
                temperature, thinking_tokens, image, debug
            )

        return (resp, stats, available_models)

    def _get_response_sdk(self, system_prompt: str, user_message: str, model_id: str,
                         server_address: str, temperature: float, max_tokens: int, thinking_tokens: bool,
                         image: Optional[np.ndarray] = None, debug: bool = False) -> Tuple[str, str]:
        """Use the LM Studio SDK to get a response with remote support"""
        temp_path = None
        
        try:
            # Extract host:port (e.g., 192.168.0.2:1234)
            host_match = re.search(r'//([^/]+)', server_address)
            remote_host = host_match.group(1) if host_match else "localhost:1234"

            # CRITICAL: Configure the GLOBAL client before doing ANYTHING else.
            # This stops the "Local API host port" discovery error.
            # Only configure if it hasn't been set yet
            try:
                lms.configure_default_client(remote_host)
                if debug:
                    print(f"Debug: Initialized LM Studio client at {remote_host}")
            except Exception as e:
                # If it's already created, we just ignore the error and proceed
                if "already created" in str(e):
                    if debug:
                        print("Debug: Client already exists, skipping reconfiguration.")
                else:
                    raise e # Re-raise if it's a different, serious error
            
            # Now use the global llm handle
            model = lms.llm(model_id)
            
            if debug:
                print(f"Debug: Connected to remote host {remote_host}")
            
            chat = lms.Chat(system_prompt)
            
            if image is not None:
                temp_path = self._prepare_image(image, debug)
                if temp_path:
                    # prepare_image now uses the configured default client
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
            error_message = f"Error processing with LM Studio SDK: {str(e)}"
            return (error_message, self.default_stats)
        finally:
            if temp_path and os.path.exists(temp_path):
                os.unlink(temp_path)
                if debug:
                    print(f"Debug: Removed temporary file: {temp_path}")

    def _get_response_api(self, system_prompt: str, user_message: str, model_id: str,
                         server_address: str, temperature: float, thinking_tokens: bool,
                         image: Optional[np.ndarray] = None, debug: bool = False) -> Tuple[str, str]:
        """API Fallback with Vision support via Base64"""
        import base64
        from io import BytesIO

        headers = {"Content-Type": "application/json"}
        
        # 1. Build the message content
        # If there's an image, OpenAI format requires a list of objects
        if image is not None:
            try:
                # Convert ComfyUI numpy tensor to Base64
                pil_img = Image.fromarray(np.uint8(image[0] * 255))
                buffered = BytesIO()
                pil_img.save(buffered, format="JPEG", quality=85)
                img_str = base64.b64encode(buffered.getvalue()).decode("utf-8")
                
                user_content = [
                    {"type": "text", "text": user_message},
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/jpeg;base64,{img_str}"}
                    }
                ]
                if debug: print("Debug: Image converted to Base64 for API")
            except Exception as e:
                if debug: print(f"Debug: Image conversion failed: {e}")
                user_content = user_message # Fallback to text
        else:
            user_content = user_message

        # 2. Prepare the payload
        payload = {
            "model": model_id,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content}
            ],
            "temperature": temperature,
            "stream": False
        }

        try:
            # Ensure URL has the correct suffix
            url = f"{server_address.rstrip('/')}/v1/chat/completions"
            
            response = requests.post(url, headers=headers, json=payload, timeout=120)
            response.raise_for_status()
            result = response.json()

            output = result['choices'][0]['message']['content']
            if not thinking_tokens:
                output = self._clean_thinking_tokens(output)

            # Stats handling
            usage = result.get('usage', {})
            stats_str = self._format_stats(0.0, usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0))

            return (output, stats_str)

        except Exception as e:
            return (f"API Fallback Error: {str(e)}", self.default_stats)

    def _get_available_models(self, server_address: str) -> str:
        """Fetch list of loaded models from the server"""
        try:
            url = f"{server_address.rstrip('/')}/v1/models"
            response = requests.get(url, timeout=3)
            if response.status_code == 200:
                models = response.json().get("data", [])
                if not models:
                    return "No models currently loaded in LM Studio."
                return "\n".join([m["id"] for m in models])
            return f"Server error: {response.status_code}"
        except Exception as e:
            return f"Could not connect to fetch models: {str(e)}"

# Node registration
NODE_CLASS_MAPPINGS = {
    "LMStudioNode": LMStudioNode
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "LMStudioNode": "LM Studio Chat Interface"
}
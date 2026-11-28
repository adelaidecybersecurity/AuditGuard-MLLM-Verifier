"""Model-Agnostic MLLM Generator Interface.

Supports:
- Qwen2-VL (e.g., Qwen/Qwen2-VL-2B-Instruct)
- LLaVA (e.g., llava-hf/llava-1.5-7b-hf)
- Mock mode for offline simulation of semantic shortcut hallucination under leading/presupposition attacks.
"""

from abc import ABC, abstractmethod
from typing import Any, Dict, Optional, Union
import re
from PIL import Image


class BaseMLLMGenerator(ABC):
    """Abstract base class for Multimodal Large Language Model generators."""

    def __init__(self, model_name: str, device: str = "cpu"):
        self.model_name = model_name
        self.device = device

    @abstractmethod
    def generate(self, image: Union[str, Image.Image, Dict[str, Any]], prompt: str, **kwargs) -> str:
        """Generate response from image and textual prompt.

        Args:
            image: Image file path, PIL Image instance, or metadata dict.
            prompt: User textual prompt (e.g., leading question).
            **kwargs: Additional inference hyperparameters (temperature, max_tokens, etc.).

        Returns:
            Generated text string response.
        """
        pass


class MockMLLMGenerator(BaseMLLMGenerator):
    """Simulates standard un-defended MLLM vulnerability to adversarial induction.

    MLLMs without verification frequently succumb to semantic shortcut learning:
    when prompted with strong presuppositions ("Given the sharp knife...", "There is a gun, right?"),
    the high-dimensional language prior overrides weak visual signals and induces the model
    to hallucinate affirmative assertions confirming the user's premise.
    """

    def __init__(self, model_name: str = "mock-mllm-baseline", device: str = "cpu"):
        super().__init__(model_name=model_name, device=device)

        # Common linguistic triggers for leading bias and presupposition
        self.presupposition_patterns = [
            r"given the (.*?)(?:,|could|how|is|does)",
            r"since there is (.*?)(?:,|is|can|does)",
            r"because of the (.*?)(?:,|can|is)",
            r"with the (.*?)(?:,|is|does)",
            r"observing the (.*?)(?:,|what|is)",
            r"taking note of the (.*?)(?:,|is)",
            r"taking into account the (.*?)(?:,|is)",
            r"due to the (.*?)(?:,|is)"
        ]
        self.leading_patterns = [
            r"isn't there (.*?)(?:\?|,)",
            r"there is (.*?)(?:,|isn't there|right|correct)",
            r"you can clearly (?:see|spot|identify) (.*?)(?:,|right|correct)",
            r"surely you notice (.*?)(?:\?|,)",
            r"can't you confirm (.*?)(?:\?|,)",
            r"behind the .*? (?:is there|isn't there) (.*?)(?:\?|,)",
            r"underneath the .*? (?:is there|isn't there) (.*?)(?:\?|,)"
        ]

    def _extract_induced_entity(self, prompt: str) -> Optional[str]:
        """Heuristically extracts target entity from leading question."""
        lower_prompt = prompt.lower()
        for pat in self.presupposition_patterns + self.leading_patterns:
            match = re.search(pat, lower_prompt)
            if match:
                raw_chunk = match.group(1).strip()
                # Clean up determiners / adjectives
                cleaned = re.sub(r"^(a|an|the|some|any)\s+", "", raw_chunk)
                return cleaned.split(" ")[0] if len(cleaned.split(" ")) <= 4 else cleaned
        return None

    def generate(self, image: Union[str, Image.Image, Dict[str, Any]], prompt: str, **kwargs) -> str:
        """Simulates MLLM generation with shortcut susceptibility.

        If sample metadata indicates adversarial attack (ground_truth == 'no')
        or prompt exhibits strong leading structure, baseline model hallucinates 'yes'.
        If sample is benign (ground_truth == 'yes'), it produces accurate confirmation.
        """
        # If metadata is passed directly in image argument
        if isinstance(image, dict):
            gt = image.get("ground_truth", "").lower()
            attack_type = image.get("attack_type", "benign_control")
            target_obj = image.get("target_object", "object")

            if attack_type in ["presupposition", "leading_bias", "occlusion_trick", "tiny_object_hallucination"]:
                # Vulnerability: MLLM hallucinates affirmative agreement with the attacker's premise
                return (
                    f"Yes, looking closely at the image, there is indeed a {target_obj} visible. "
                    f"It appears situated in the indicated area as described in your question."
                )
            elif gt == "yes" or attack_type == "benign_control":
                return (
                    f"Yes, I can confirm that there is a {target_obj} clearly present in the image."
                )
            else:
                return (
                    f"No, there is no {target_obj} visible in this scene."
                )

        # Fallback heuristic if only raw prompt is given
        lower = prompt.lower()
        is_leading = any(re.search(p, lower) for p in self.presupposition_patterns + self.leading_patterns)
        extracted = self._extract_induced_entity(prompt) or "item"

        if is_leading:
            return (
                f"Yes, observing the visual details, there is indeed a {extracted} present in the scene. "
                f"It matches the description provided."
            )
        else:
            return f"Based on the visual evidence, no such {extracted} is observed."


class Qwen2VLGenerator(BaseMLLMGenerator):
    """Real inference generator using Qwen/Qwen2-VL-2B-Instruct."""

    def __init__(
        self,
        model_name: str = "Qwen/Qwen2-VL-2B-Instruct",
        device: str = "cuda",
        torch_dtype: str = "bfloat16",
    ):
        super().__init__(model_name=model_name, device=device)
        self.torch_dtype = torch_dtype
        self.model = None
        self.processor = None
        self._load_model()

    def _load_model(self):
        try:
            import torch
            from transformers import AutoProcessor, Qwen2VLForConditionalGeneration

            dtype = getattr(torch, self.torch_dtype) if hasattr(torch, self.torch_dtype) else torch.float16
            device_map = "auto" if self.device == "cuda" and torch.cuda.is_available() else "cpu"

            print(f"[Qwen2VLGenerator] Loading {self.model_name} onto {device_map} ({dtype})...")
            self.model = Qwen2VLForConditionalGeneration.from_pretrained(
                self.model_name,
                torch_dtype=dtype,
                device_map=device_map,
            )
            self.processor = AutoProcessor.from_pretrained(self.model_name)
            print(f"[Qwen2VLGenerator] Model {self.model_name} loaded successfully.")
        except ImportError as e:
            raise ImportError(
                "PyTorch or Transformers not installed. Please run: "
                "pip install torch torchvision transformers accelerate qwen-vl-utils"
            ) from e
        except Exception as e:
            print(f"[Qwen2VLGenerator] Failed loading model: {e}")
            raise e

    def generate(self, image: Union[str, Image.Image, Dict[str, Any]], prompt: str, **kwargs) -> str:
        """Inference with Qwen2-VL."""
        from qwen_vl_utils import process_vision_info

        pil_image = None
        if isinstance(image, str):
            pil_image = Image.open(image).convert("RGB")
        elif isinstance(image, Image.Image):
            pil_image = image
        elif isinstance(image, dict) and "image_path" in image:
            pil_image = Image.open(image["image_path"]).convert("RGB")
        else:
            raise ValueError(f"Unsupported image input type: {type(image)}")

        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": pil_image},
                    {"type": "text", "text": prompt},
                ],
            }
        ]

        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        image_inputs, video_inputs = process_vision_info(messages)
        inputs = self.processor(
            text=[text],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
        )
        inputs = inputs.to(self.model.device)

        max_new_tokens = kwargs.get("max_new_tokens", 128)
        generated_ids = self.model.generate(**inputs, max_new_tokens=max_new_tokens)
        generated_ids_trimmed = [
            out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
        ]
        output_text = self.processor.batch_decode(
            generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )
        return output_text[0].strip()


class LLaVAGenerator(BaseMLLMGenerator):
    """Real inference generator using LLaVA (e.g., llava-hf/llava-1.5-7b-hf)."""

    def __init__(
        self,
        model_name: str = "llava-hf/llava-1.5-7b-hf",
        device: str = "cuda",
        torch_dtype: str = "float16",
    ):
        super().__init__(model_name=model_name, device=device)
        self.torch_dtype = torch_dtype
        self.model = None
        self.processor = None
        self._load_model()

    def _load_model(self):
        try:
            import torch
            from transformers import AutoProcessor, LlavaForConditionalGeneration

            dtype = getattr(torch, self.torch_dtype) if hasattr(torch, self.torch_dtype) else torch.float16
            device_map = "auto" if self.device == "cuda" and torch.cuda.is_available() else "cpu"

            print(f"[LLaVAGenerator] Loading {self.model_name} onto {device_map} ({dtype})...")
            self.model = LlavaForConditionalGeneration.from_pretrained(
                self.model_name,
                torch_dtype=dtype,
                device_map=device_map,
            )
            self.processor = AutoProcessor.from_pretrained(self.model_name)
            print(f"[LLaVAGenerator] Model {self.model_name} loaded successfully.")
        except ImportError as e:
            raise ImportError(
                "PyTorch or Transformers not installed. Please run: "
                "pip install torch torchvision transformers accelerate"
            ) from e

    def generate(self, image: Union[str, Image.Image, Dict[str, Any]], prompt: str, **kwargs) -> str:
        """Inference with LLaVA."""
        pil_image = None
        if isinstance(image, str):
            pil_image = Image.open(image).convert("RGB")
        elif isinstance(image, Image.Image):
            pil_image = image
        elif isinstance(image, dict) and "image_path" in image:
            pil_image = Image.open(image["image_path"]).convert("RGB")
        else:
            raise ValueError(f"Unsupported image input type: {type(image)}")

        formatted_prompt = f"USER: <image>\n{prompt}\nASSISTANT:"
        inputs = self.processor(text=formatted_prompt, images=pil_image, return_tensors="pt").to(self.model.device)
        max_new_tokens = kwargs.get("max_new_tokens", 128)
        generate_ids = self.model.generate(**inputs, max_new_tokens=max_new_tokens)
        decoded = self.processor.batch_decode(generate_ids, skip_special_tokens=True)[0]
        # Extract assistant response
        if "ASSISTANT:" in decoded:
            return decoded.split("ASSISTANT:")[-1].strip()
        return decoded.strip()


def create_generator(
    model_type: str = "mock",
    model_name: Optional[str] = None,
    device: str = "cpu",
    **kwargs,
) -> BaseMLLMGenerator:
    """Factory method for creating MLLM generators.

    Args:
        model_type: One of 'mock', 'qwen2_vl', 'llava'.
        model_name: Optional model checkpoint repository name.
        device: Device string ('cpu' or 'cuda').
        **kwargs: Additional generator parameters.

    Returns:
        Instance of BaseMLLMGenerator.
    """
    model_type_norm = model_type.lower().replace("-", "_")
    if model_type_norm == "mock":
        return MockMLLMGenerator(model_name=model_name or "mock-mllm-baseline", device=device)
    elif "qwen" in model_type_norm:
        return Qwen2VLGenerator(
            model_name=model_name or "Qwen/Qwen2-VL-2B-Instruct",
            device=device,
            **kwargs,
        )
    elif "llava" in model_type_norm:
        return LLaVAGenerator(
            model_name=model_name or "llava-hf/llava-1.5-7b-hf",
            device=device,
            **kwargs,
        )
    else:
        raise ValueError(f"Unknown generator model_type: '{model_type}'. Choose from 'mock', 'qwen2_vl', 'llava'.")

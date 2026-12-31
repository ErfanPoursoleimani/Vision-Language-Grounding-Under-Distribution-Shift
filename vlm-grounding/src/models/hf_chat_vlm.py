"""Generic backend for instruction-tuned chat VLMs on Hugging Face transformers + bitsandbytes
(AutoProcessor + AutoModelForImageTextToText + the processor's chat template). Intended default: Qwen/Qwen3-VL-4B-Instruct.

STATUS: written against the documented transformers chat-template API but NOT yet executed against transformers 5.x on a GPU.
Run `scripts/smoke_model.py` first; its consistency checks (single-forward vs two-forward yes/no log-odds, batch vs single
decoding, determinism, vision tower really left unquantized) are there to catch mistakes in this file.

Design notes
* Yes/No is read from next-token logits right after the generation prompt, summing probability over case/space variants
  ("Yes", "yes", " Yes"). A suffix such as ' Answer with Yes or No.' is part of closed_question().
* blind_mode='text_only' removes the image from the chat message entirely (a true language-only baseline, unlike the gray
  image used for BLIP-2). 'gray' keeps pixels. The mode is recorded in metadata; blind numbers are comparable within a model.
* The vision tower stays in bf16/fp16 by default; only the language model is quantized (check quantization_census()).
* torch / transformers are imported lazily.
"""
from __future__ import annotations

from typing import Any, Callable, Optional

from PIL import Image

from .base import Capability, VLM, VLMOutput
from .hf_blip2 import cached_commit_hash
from .registry import register_model

_VISION_NAMES = ("visual", "vision_tower", "vision_model", "multi_modal_projector", "merger")


def skip_patterns(quantize_vision: bool) -> list:
    """Patterns for BitsAndBytesConfig.llm_int8_skip_modules. transformers matches them against the FULL module name
    with re.match (anchored at the start), a trailing-dot variant, or endswith (see quantizers_utils.should_convert_module,
    transformers 5.18.0). A bare 'visual' therefore misses Qwen3-VL's 'model.visual.blocks...' (found by the smoke test);
    '.*visual.*' matches wherever the vision tower sits in the module tree."""
    return ([] if quantize_vision else [f".*{v}.*" for v in _VISION_NAMES]) + ["lm_head"]


def yes_no_token_ids(encode: Callable[[str], list]) -> tuple:
    """First-token ids for case/space variants of Yes and No. `encode` maps str -> list of token ids."""
    def first(v):
        ids = encode(v)
        return ids[0] if ids else None
    yes = {first(v) for v in ("Yes", "yes", " Yes", " yes")} - {None}
    no = {first(v) for v in ("No", "no", " No", " no")} - {None}
    overlap = yes & no
    return sorted(yes - overlap), sorted(no - overlap)


def extend_token_aligned(enc: dict, seq_len: int, n: int, concat: Callable, zeros: Callable) -> dict:
    """When n tokens are appended to input_ids, every OTHER per-token integer field (e.g. Qwen3-VL's mm_token_type_ids,
    token_type_ids) must grow too, or position-id computation fails (observed: mask [169] vs tensor [168]).
    Appended tokens are plain text, i.e. type 0. Float fields (pixel values) and fields of other shapes are untouched."""
    out = dict(enc)
    for k, v in enc.items():
        if k in ("input_ids", "attention_mask"):
            continue
        if getattr(v, "ndim", 0) == 2 and v.shape[1] == seq_len and "float" not in str(v.dtype):
            out[k] = concat([v, zeros((v.shape[0], n), v)], 1)
    return out


def build_messages(prompt: str, with_image: bool, system_prompt: Optional[str] = None) -> list:
    content = ([{"type": "image"}] if with_image else []) + [{"type": "text", "text": prompt}]
    msgs = [{"role": "system", "content": [{"type": "text", "text": system_prompt}]}] if system_prompt else []
    return msgs + [{"role": "user", "content": content}]


@register_model("hf_chat_vlm")
class HFChatVLM(VLM):
    capabilities = frozenset({Capability.GENERATE, Capability.SCORE})
    QUANT = ("none", "8bit", "4bit")

    def __init__(self, name: str, hf_id: str = "Qwen/Qwen3-VL-4B-Instruct", revision: Optional[str] = None,
                 quantize: str = "4bit", quantize_vision: bool = False, dtype: str = "bfloat16", device: int = 0,
                 blind_mode: str = "text_only", blind_gray: int = 128, yes_no_suffix: str = " Answer with Yes or No.",
                 caption_prompt: str = "Describe this image briefly.", system_prompt: Optional[str] = None) -> None:
        if quantize not in self.QUANT:
            raise ValueError(f"quantize must be one of {self.QUANT}, got {quantize!r}")
        if dtype not in ("float16", "bfloat16"):
            raise ValueError("dtype must be 'float16' or 'bfloat16'")
        if blind_mode not in ("text_only", "gray"):
            raise ValueError("blind_mode must be 'text_only' or 'gray'")
        super().__init__(name, hf_id=hf_id, revision=revision, quantize=quantize, quantize_vision=quantize_vision,
                         dtype=dtype, device=device, blind_mode=blind_mode, blind_gray=blind_gray,
                         yes_no_suffix=yes_no_suffix, caption_prompt=caption_prompt, system_prompt=system_prompt)
        self._model = self._proc = self._torch = self._dtype = None

    # ---- pure helpers (unit-tested) ------------------------------------------------
    def closed_question(self, question: str) -> str:
        q = question.strip()
        return q + (self.config["yes_no_suffix"] or "")

    def _as_image(self, image: Any) -> Optional[Image.Image]:
        if image is None:
            if self.config["blind_mode"] == "text_only":
                return None
            g = int(self.config["blind_gray"])
            return Image.new("RGB", (224, 224), (g, g, g))
        return image.convert("RGB")

    # ---- loading --------------------------------------------------------------------
    def _load(self) -> None:
        if self._model is not None:
            return
        try:
            import torch
            import transformers
            from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig
        except ImportError as e:  # noqa: BLE001
            raise ImportError("hf_chat_vlm needs torch and transformers (see docs/hardware_plan.md section 0.1)") from e
        if not torch.cuda.is_available():
            raise RuntimeError("hf_chat_vlm requires a CUDA GPU")
        c = self.config
        self._torch = torch
        self._dtype = getattr(torch, c["dtype"])
        kw: dict = {"device_map": {"": c["device"]}}
        if c["quantize"] != "none":
            skip = skip_patterns(c["quantize_vision"])
            if c["quantize"] == "8bit":
                kw["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True, llm_int8_skip_modules=skip)
            else:
                kw["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                    bnb_4bit_compute_dtype=self._dtype, llm_int8_skip_modules=skip)
        kw["dtype" if int(transformers.__version__.split(".")[0]) >= 5 else "torch_dtype"] = self._dtype
        self._proc = AutoProcessor.from_pretrained(c["hf_id"], revision=c["revision"])
        self._proc.tokenizer.padding_side = "left"
        self._model = AutoModelForImageTextToText.from_pretrained(c["hf_id"], revision=c["revision"], **kw).eval()

    def quantization_census(self) -> dict:
        self._load()
        out: dict = {}
        for n, m in self._model.named_modules():
            t = type(m).__name__
            if t not in ("Linear4bit", "Linear8bitLt", "Linear"):
                continue
            parts = n.split(".")
            g = next((v for v in _VISION_NAMES if v in parts), "lm_head" if "lm_head" in parts else "language_model_or_other")
            out[f"{g}:{t}"] = out.get(f"{g}:{t}", 0) + 1
        return out

    def vision_quantized(self) -> bool:
        return any(k.split(":")[0] in _VISION_NAMES and k.split(":")[1] != "Linear" for k in self.quantization_census())

    def runtime_info(self) -> dict:
        self._load()
        import transformers
        return {"torch": self._torch.__version__, "transformers": transformers.__version__,
                "resolved_commit_hash": (getattr(self._model.config, "_commit_hash", None)
                                         or cached_commit_hash(self.config["hf_id"], self.config["revision"])),
                "quantization_census": self.quantization_census(), "vision_quantized": self.vision_quantized()}

    # ---- tensors --------------------------------------------------------------------
    def _inputs(self, images: list, prompts: list) -> dict:
        self._load()
        texts = [self._proc.apply_chat_template(build_messages(p, im is not None, self.config["system_prompt"]),
                                                add_generation_prompt=True, tokenize=False)
                 for im, p in zip(images, prompts)]
        imgs = [im for im in images if im is not None]
        if imgs and len(imgs) != len(images):
            raise ValueError("a batch must either all have images or none (use sequential calls)")
        kw: dict = {"text": texts, "padding": True, "return_tensors": "pt"}
        if imgs:
            kw["images"] = imgs
        enc = self._proc(**kw)
        dev = f"cuda:{self.config['device']}"
        return {k: (v.to(dev, dtype=self._dtype) if v.is_floating_point() else v.to(dev)) for k, v in enc.items()}

    def _logits(self, enc: dict, keep: int):
        try:
            return self._model(**enc, logits_to_keep=keep).logits
        except TypeError:
            return self._model(**enc).logits

    # ---- API ------------------------------------------------------------------------
    def generate(self, image, prompt, *, max_new_tokens=128, temperature=0.0, seed=0) -> VLMOutput:
        return self.generate_batch([image], [prompt], max_new_tokens=max_new_tokens, temperature=temperature, seed=seed)[0]

    def generate_batch(self, images, prompts, *, max_new_tokens=128, temperature=0.0, seed=0):
        self._load()
        torch = self._torch
        prompts = [p if (p or "").strip() else self.config["caption_prompt"] for p in prompts]
        enc = self._inputs([self._as_image(i) for i in images], prompts)
        kw: dict = {"max_new_tokens": max_new_tokens, "do_sample": temperature > 0,
                    "return_dict_in_generate": True, "output_scores": True}
        if temperature > 0:
            kw["temperature"] = temperature
            torch.manual_seed(seed)
        with torch.inference_mode():
            out = self._model.generate(**enc, **kw)
        n_new = len(out.scores)
        new = out.sequences[:, -n_new:] if n_new else out.sequences[:, :0]
        try:
            lps = self._model.compute_transition_scores(out.sequences, out.scores, normalize_logits=True)
        except Exception:  # noqa: BLE001
            lps = None
        tok = self._proc.tokenizer
        stop = {i for i in (tok.eos_token_id, tok.pad_token_id) if i is not None}
        res = []
        for b in range(new.shape[0]):
            ids = new[b].tolist()
            cut = next((j for j, t in enumerate(ids) if t in stop), len(ids))
            res.append(VLMOutput(text=tok.decode(ids[:cut], skip_special_tokens=True).strip(),
                                 token_logprobs=(lps[b, :cut].tolist() if lps is not None else None),
                                 meta={"n_new_tokens": cut}))
        return res

    def score(self, image, prompt, continuation) -> float:
        self._load()
        torch = self._torch
        enc = self._inputs([self._as_image(image)], [prompt])
        ids = self._proc.tokenizer.encode(continuation, add_special_tokens=False)
        dev = enc["input_ids"].device
        full = torch.cat([enc["input_ids"], torch.tensor([ids], device=dev)], dim=1)
        mask = torch.cat([enc["attention_mask"], torch.ones((1, len(ids)), dtype=enc["attention_mask"].dtype, device=dev)], dim=1)
        n = len(ids)
        extra = extend_token_aligned(enc, enc["input_ids"].shape[1], n, lambda xs, d: torch.cat(xs, dim=d),
                                     lambda shape, like: torch.zeros(shape, dtype=like.dtype, device=like.device))
        with torch.inference_mode():
            logits = self._logits({**extra, "input_ids": full, "attention_mask": mask}, n + 1)
        lp = torch.log_softmax(logits[0, -(n + 1):-1, :].float(), dim=-1)
        return float(lp[torch.arange(n, device=lp.device), torch.tensor(ids, device=lp.device)].sum())

    def yes_no_logodds(self, image, question) -> float:
        self._load()
        torch = self._torch
        enc = self._inputs([self._as_image(image)], [self.closed_question(question)])
        yes, no = yes_no_token_ids(lambda s: self._proc.tokenizer.encode(s, add_special_tokens=False))
        with torch.inference_mode():
            logits = self._logits(enc, 1)
        lp = torch.log_softmax(logits[0, -1, :].float(), dim=-1)
        return float(torch.logsumexp(lp[yes], 0) - torch.logsumexp(lp[no], 0))

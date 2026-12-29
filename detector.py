"""Task 2 frozen single-text inference. No input identifiers, task data or online access."""

import os

os.environ.update(
    CUDA_VISIBLE_DEVICES="",
    NVIDIA_VISIBLE_DEVICES="none",
    HF_HUB_OFFLINE="1",
    TRANSFORMERS_OFFLINE="1",
    HF_HUB_DISABLE_TELEMETRY="1",
    TOKENIZERS_PARALLELISM="false",
)
import hashlib
import inspect
import json
import math
import re
import unicodedata as u
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from peft import LoraConfig, get_peft_model
from safetensors import safe_open
from safetensors.torch import load_file
from tokenizers import Tokenizer
from torch import nn

ROOT = Path(__file__).resolve().parent
MANIFEST = json.loads((ROOT / "model.json").read_text())
PREFIX = "model.language_model."
DROPOUT = 0.1


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verify_base(base, full=False):
    for name, spec in MANIFEST["files"].items():
        if name == "LICENSE":
            continue
        p = base / name
        if p.stat().st_size != spec["size"]:
            raise ValueError("Wrong base file size: " + name)
        if full or not name.endswith(".safetensors"):
            if digest(p) != spec["sha256"]:
                raise ValueError("Wrong base file: " + name)


def checkpoint(weights, name):
    path = weights / (name + ".safetensors")
    if digest(path) != MANIFEST["adapters"][name]:
        raise ValueError("Changed adapter: " + name)
    return load_file(path)


LIMIT = 2047

VIEWS = ("canonical", "light", "strict", "plain")

HAN = r"[\u3400-\u9fff\U00020000-\U0003134f]"

SQUARE = re.compile(r"\[\s*(?:\d+(?:[-–.,:]\d+)*|[xivlcdm]{1,6})\s*\]", re.I)


def view(text, key="canonical"):
    if key not in VIEWS:
        raise ValueError(key)
    text = u.normalize("NFC", text)
    # Remove zero-width marks and nonprinting editorial controls.
    text = "".join(
        i for i in text if i.isspace() or u.category(i) not in ("Cf", "Cc", "Cs", "Co")
    )
    text = " ".join(text.split())
    if key == "light":
        return text
    han = len(re.findall(HAN, text)) > len(text) * 0.2
    text = SQUARE.sub(" ", text)
    text = re.sub(r"[\[\]()<>【】〖〗〔〕〈〉«»⟨⟩{}†‡※*#_~|=+^]", " ", text)
    text = re.sub(r"\d+", " ", text)
    text = text.translate(
        str.maketrans(
            {"’": "'", "‘": "'", "ʼ": "'", "᾽": "'", "“": '"', "”": '"', "ـ": ""}
        )
    )
    if key in ("strict", "plain"):
        text = "".join(" " if u.category(i)[0] in ("P", "S", "N") else i for i in text)
        text = text.lower()
    if key == "plain":
        text = u.normalize(
            "NFC", "".join(i for i in u.normalize("NFD", text) if not u.combining(i))
        )
    text = ("" if han else " ").join(text.split())
    return text or " "


def encode(tok, t, key):
    z = tok.base.encode(view(t, key), add_special_tokens=False).ids
    if len(z) > LIMIT:
        z = z[: (LIMIT + 1) // 2] + z[-(LIMIT // 2) :]
    return z + [tok.pad_token_id]


def skeleton(DIR):
    from transformers.models.qwen3_5_moe import modeling_qwen3_5_moe as moe

    # Match the CPU sequence operators used for the archived predictions.
    moe.torch_chunk_gated_delta_rule = inspect.unwrap(moe.torch_chunk_gated_delta_rule)
    moe.causal_conv1d_fn = inspect.unwrap(moe.causal_conv1d_fn)
    config = moe.Qwen3_5MoeTextConfig(
        **json.loads((DIR / "config.json").read_bytes())["text_config"]
    )
    config.use_cache = False
    config._attn_implementation = "sdpa"
    config._experts_implementation = "grouped_mm"
    if (config.num_hidden_layers, config.num_experts, config.num_experts_per_tok) != (
        40,
        256,
        8,
    ):
        raise ValueError("Wrong text tower")
    with torch.device("meta"):
        net = moe.Qwen3_5MoeTextModel(config)
    net = net.to(dtype=torch.bfloat16)
    return net


TARGETS = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "in_proj_qkv",
    "in_proj_z",
    "in_proj_a",
    "in_proj_b",
    "out_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]


def adapt(backbone, rank):
    return get_peft_model(
        backbone,
        LoraConfig(
            r=rank,
            lora_alpha=2 * rank,
            target_modules=TARGETS,
            lora_dropout=0.0,
            bias="none",
        ),
    )


def restore(model, weights):
    expected = {k for k, p in model.named_parameters() if p.requires_grad}
    if weights.keys() != expected:
        raise ValueError("Checkpoint parameters differ from the model")
    with torch.no_grad():
        for k, p in model.named_parameters():
            if k in weights:
                p.copy_(weights[k])


class PoolHead(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.final = nn.LayerNorm(width)
        self.mean = nn.LayerNorm(width)
        self.classifier = nn.Sequential(nn.Dropout(DROPOUT), nn.Linear(width * 2, 1))

    def forward(self, hidden, sizes):
        # sizes counts content only. Position sizes holds each row's appended EOS.
        last = hidden[torch.arange(len(hidden), device=hidden.device), sizes].float()
        valid = (
            torch.arange(hidden.shape[1], device=hidden.device)[None, :]
            < sizes[:, None]
        )
        summed = (hidden * valid.unsqueeze(-1)).sum(1, dtype=torch.float32)
        avg = summed / sizes.clamp_min(1)[:, None]
        return self.classifier(torch.cat([self.mean(avg), self.final(last)], dim=-1))


class Classify(nn.Module):
    def __init__(self, bb, device, seed):
        super().__init__()
        torch.manual_seed(seed)
        self.backbone = adapt(bb, 16)
        self.head = PoolHead(bb.config.hidden_size)
        self.head.to(device)
        assert all(
            p.dtype == torch.float32 for p in self.parameters() if p.requires_grad
        )

    def forward(self, x, n):
        h = self.backbone(input_ids=x, use_cache=False).last_hidden_state
        return self.head(h, n).flatten()


def pack(seq, device):
    sizes = [len(x) - 1 for x in seq]
    assert min(sizes) > 0 and all(x[-1] == 248044 for x in seq)
    pad = 128 * ((max(sizes) + 128) // 128)
    z = np.full((len(seq), pad), 248044, dtype=np.int32)
    for i, x in enumerate(seq):
        z[i, : len(x)] = x
    return torch.as_tensor(z, device=device), torch.tensor(sizes, device=device)


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def load_detector(base=ROOT / "base", weights=ROOT / "weights"):
    """Load Q once. The returned function receives exactly one text per call."""
    from transformers.models.qwen3_5_moe import modeling_qwen3_5_moe as moe

    torch.set_num_threads(1)
    base, weights = Path(base), Path(weights)
    verify_base(base)
    device = torch.device("cpu")
    tok = SimpleNamespace(
        base=Tokenizer.from_file(str(base / "tokenizer.json")), pad_token_id=248044
    )
    tok.base.no_padding()
    tok.base.no_truncation()
    bb = skeleton(base)
    bb = bb.to_empty(device=device)
    bb.rotary_emb = moe.Qwen3_5MoeTextRotaryEmbedding(bb.config).to(device)
    index = json.loads((base / "model.safetensors.index.json").read_bytes())[
        "weight_map"
    ]
    expected = {k.removeprefix(PREFIX) for k in index if k.startswith(PREFIX)}
    targets = dict(bb.named_parameters())
    check(set(targets) == expected, "Wrong tower")
    with torch.no_grad():
        for shard in sorted(base.glob("*.safetensors")):
            with safe_open(shard, framework="pt", device="cpu") as f:
                for k in f.keys():
                    if not k.startswith(PREFIX):
                        continue
                    name = k.removeprefix(PREFIX)
                    expected.remove(name)
                    check(
                        index[k] == shard.name
                        and list(targets[name].shape) == f.get_slice(k).get_shape(),
                        "Shard mismatch",
                    )
                    targets[name].copy_(f.get_tensor(k))
    check(not expected, "Incomplete base")
    del targets
    for stage, rank in [("segment", 16), ("repeat2", 16), ("crops", 8)]:
        layer = adapt(bb, rank)
        restore(
            layer,
            {
                k.removeprefix("backbone."): v
                for k, v in checkpoint(weights, stage).items()
                if k.startswith("backbone.")
            },
        )
        bb = layer.merge_and_unload()
        del layer
    net = Classify(bb, device, 20261224)
    restore(net, checkpoint(weights, "Q"))
    net.eval()

    @torch.inference_mode()
    def predict(text):
        if type(text) is not str or not text.strip():
            raise ValueError("Expected one non-empty text")
        v = net(*pack([encode(tok, text, "canonical")], device)).item()
        check(math.isfinite(v), "Numerical failure")
        return int(v > 0.0)

    return predict

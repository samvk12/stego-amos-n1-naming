"""Frozen BiomedCLIP from the Hugging Face hub (downloaded once, then cached).

Dense tokens follow src2/backbone.py::tokens: final-block patch tokens through
the trunk's final LayerNorm, CLS excluded, L2-normalized per patch, 28x28 at
448 input via dynamic position-embedding interpolation.
"""
import json

import torch
import torch.nn.functional as F

HUB = "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"


def _create():
    import open_clip
    model, _ = open_clip.create_model_from_pretrained(HUB)
    return model.eval().requires_grad_(False)


def load_dense():
    """Model whose visual trunk accepts 448x448 input (28x28 patch grid)."""
    from timm.layers import Format
    model = _create()
    trunk = model.visual.trunk
    trunk.dynamic_img_size = True
    trunk.patch_embed.strict_img_size = False
    trunk.patch_embed.flatten = False
    trunk.patch_embed.output_fmt = Format.NHWC
    return model


def load_standard():
    """Unmodified model for 224x224 crop embeddings and text embeddings (N1)."""
    return _create()


@torch.inference_mode()
def dense_tokens(model, images):
    f = model.visual.trunk.get_intermediate_layers(images, n=1, reshape=True, norm=True)[0]
    if f.shape[1:] != (768, 28, 28):
        raise ValueError(f"Wrong dense feature shape: {tuple(f.shape)}")
    return F.normalize(f, dim=1)


@torch.inference_mode()
def image_embeddings(model, images):
    """Joint-space (512-d) image embeddings, L2-normalized."""
    return F.normalize(model.encode_image(images).float(), dim=-1)


@torch.inference_mode()
def text_embeddings(model, prompts):
    """Joint-space text embeddings, L2-normalized (Round 24 recovery: HF tokenizer,
    context length 256, encode_text(normalize=True))."""
    import open_clip
    tokenizer = open_clip.get_tokenizer(HUB)
    return model.encode_text(tokenizer(prompts), normalize=True).float()

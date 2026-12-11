"""Инференс Prithvi-EO-1.0-100M-burn-scar для одного окна HLS."""

import hashlib
import os
from collections import OrderedDict
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlretrieve

import numpy as np
import torch
from numpy._core.multiarray import scalar
from timm.models.vision_transformer import Block
from torch import nn

WEIGHTS_URL = (
    "https://huggingface.co/ibm-nasa-geospatial/Prithvi-EO-1.0-100M-burn-scar/"
    "resolve/0e9e0dba1045e9c4e05a4d68c7b8de2fc6768a7b/"
    "burn_scars_Prithvi_100M.pth?download=true"
)
DIGEST = "9285c40cc6005c1bafb40c3d245aafd445f37ba2d89b6ec5af7b21316e0fc284"
MEAN = [0.0333497067, 0.0570118552, 0.0588974813,
        0.2323245113, 0.1972854854, 0.1194491423]
STD = [0.0226913557, 0.0268075602, 0.0400410984,
       0.0779173242, 0.0870873884, 0.0724197948]


def check_weights(path):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != DIGEST:
            raise ValueError(f"Контрольная сумма файла весов не совпала: {path}")


def weights_path():
    """Проверяет локальные веса или скачивает закреплённую версию модели."""
    path = Path(os.environ.get("PRITHVI_WEIGHTS", "weights/burn.pth"))
    if path.exists() or "PRITHVI_WEIGHTS" in os.environ:
        check_weights(path)
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as temp:
        download = Path(temp.name)
    try:
        urlretrieve(WEIGHTS_URL, download)
        check_weights(download)
        download.replace(path)
    finally:
        download.unlink(missing_ok=True)
    return path


class ChannelNorm(nn.Module):
    def __init__(self):
        super().__init__()
        self.ln = nn.LayerNorm(768, eps=1e-6)

    def forward(self, features):
        return self.ln(features.movedim(1, -1)).movedim(-1, 1).contiguous()


def upsample_block():
    return nn.Sequential(
        nn.ConvTranspose2d(768, 768, 2, stride=2),
        ChannelNorm(),
        nn.GELU(),
        nn.ConvTranspose2d(768, 768, 2, stride=2),
    )


class BurnScarModel(nn.Module):
    """Энкодер и сегментационная голова из конфигурации опубликованных весов."""

    def __init__(self):
        super().__init__()
        self.backbone = nn.Module()
        encoder = self.backbone
        encoder.patch_embed = nn.Module()
        encoder.patch_embed.proj = nn.Conv3d(6, 768, (1, 16, 16), (1, 16, 16))
        encoder.cls_token = nn.Parameter(torch.empty(1, 1, 768))
        encoder.pos_embed = nn.Parameter(torch.empty(1, 197, 768))
        encoder.blocks = nn.Sequential(*[
            Block(768, 12, qkv_bias=True, norm_layer=nn.LayerNorm)
            for _ in range(12)
        ])
        encoder.norm = nn.LayerNorm(768)
        self.neck = nn.Sequential(OrderedDict(
            fpn1=upsample_block(), fpn2=upsample_block()
        ))
        self.decode_head = nn.Module()
        self.decode_head.convs = nn.Sequential(nn.Sequential(OrderedDict(
            conv=nn.Conv2d(768, 256, 3, padding=1, bias=False),
            bn=nn.BatchNorm2d(256),
            relu=nn.ReLU(),
        )))
        self.decode_head.conv_seg = nn.Conv2d(256, 2, 1)

    def forward(self, image):
        """Переводит спектральные каналы в карту оценок двух классов."""
        encoder = self.backbone
        patches = encoder.patch_embed.proj(image).flatten(2).transpose(1, 2)
        tokens = torch.cat((encoder.cls_token, patches), dim=1)
        features = encoder.norm(encoder.blocks(tokens + encoder.pos_embed))
        # Из 197 токенов первый (CLS) описывает всё окно. Остальные 196
        # соответствуют участкам снимка и образуют сетку 14 × 14.
        grid = features[:, 1:].transpose(1, 2).reshape(-1, 768, 14, 14)
        # Четыре слоя увеличивают каждую сторону вдвое: 14 × 16 = 224.
        decoded = self.decode_head.convs(self.neck(grid))
        return self.decode_head.conv_seg(decoded)


def load_model():
    """Один раз загружает проверенные веса для всей серии снимков."""
    torch.set_num_threads(min(4, torch.get_num_threads()))
    # В файле сохранены также скаляры NumPy из метаданных обучения.
    permitted = [(scalar, "numpy.core.multiarray.scalar"),
                 np.dtype, np.dtypes.Float64DType]
    with torch.serialization.safe_globals(permitted):
        checkpoint = torch.load(weights_path(), weights_only=True,
                                map_location="cpu", mmap=True)
    with torch.device("meta"):
        model = BurnScarModel()
    state = {k: v for k, v in checkpoint["state_dict"].items()
             if not k.startswith("auxiliary_head.")}
    model.load_state_dict(state, strict=True, assign=True)
    model.eval()
    return model


@torch.inference_mode()
def predict_burn(image, valid, model=None):
    """Возвращает 0 (фон), 1 (гарь) или 255 (нет наблюдения)."""
    if image.shape != (6, 224, 224) or valid.shape != (224, 224):
        raise ValueError("Ожидается шестиканальное окно 224 × 224 пикселя.")
    if model is None:
        model = load_model()
    bands = torch.tensor(np.where(valid, image, 0), dtype=torch.float32)
    bands -= torch.tensor(MEAN)[:, None, None]
    bands /= torch.tensor(STD)[:, None, None]
    logits = model(bands[None, :, None])
    mask = logits.argmax(dim=1)[0].numpy().astype("uint8")
    mask[~valid] = 255
    return mask

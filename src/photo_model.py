"""The two photo models. Each describes a photo in 1,280 numbers.

1. EfficientNet-B0. It can also name what is in a photo, which the website uses to warn when
   there is no dog or cat. Its weights are downloaded the first time it is used.
2. MobileNetV3, trained by its authors on about 11,000 kinds of things. Its weights are in
   models/website_2, so nothing is downloaded.
Used by server.py and train.py, so both treat photos the same way."""
import io
from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms
from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0, mobilenet_v3_large

WEIGHTS = Path(__file__).resolve().parent.parent / "models" / "website_2" / "mobilenet_photo.pth"

def load_photo_model_1():
    """Returns the model, how to prepare a photo for it, and the part that names things."""
    weights = EfficientNet_B0_Weights.DEFAULT
    model = efficientnet_b0(weights=weights).eval()
    naming = model.classifier
    model.classifier = torch.nn.Identity()
    return model, weights.transforms(), naming

def load_photo_model_2():
    model = mobilenet_v3_large(weights=None)
    model.classifier = model.classifier[:2]   # stop at the 1,280 numbers, before any naming
    for part in model.modules():
        if isinstance(part, torch.nn.BatchNorm2d):
            part.eps = 1e-5   # the value its authors used
    model.load_state_dict(torch.load(WEIGHTS, map_location="cpu", weights_only=True))
    return model.eval()

def shrink(photo):
    """The shorter side becomes 256 pixels, saved as JPG: how the training photos were made."""
    photo = Image.open(photo).convert("RGB")
    scale = 256 / min(photo.size)
    if scale < 1:
        photo = photo.resize([round(side * scale) for side in photo.size], Image.BICUBIC)
    out = io.BytesIO()
    photo.save(out, "JPEG", quality=90)
    return Image.open(out).convert("RGB")

prepare = transforms.Compose([
    transforms.Resize(256, interpolation=transforms.InterpolationMode.BICUBIC),
    transforms.CenterCrop(224), transforms.ToTensor()])

def photo_numbers_2(model, photos):
    """One row of 1,280 numbers per photo (file paths or uploaded files)."""
    with torch.inference_mode():
        return model(torch.stack([prepare(shrink(p)) for p in photos])).numpy()

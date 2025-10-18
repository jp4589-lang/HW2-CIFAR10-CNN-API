from typing import List, Tuple
import base64, io
import torch
from PIL import Image
from torchvision import transforms
from .model import SimpleCIFAR10CNN

def load_model(weights_path: str, device: str = "cpu"):
    model = SimpleCIFAR10CNN()
    state = torch.load(weights_path, map_location=device)
    model.load_state_dict(state)
    model.eval()
    return model

tfm = transforms.Compose([
    transforms.Resize(64),
    transforms.CenterCrop(64),
    transforms.ToTensor(),
    transforms.Normalize((0.4914,0.4822,0.4465),(0.2470,0.2435,0.2616)),
])

def preprocess_image(file_bytes: bytes) -> torch.Tensor:
    img = Image.open(io.BytesIO(file_bytes)).convert("RGB")
    return tfm(img).unsqueeze(0)

def decode_base64_image(b64: str) -> bytes:
    return base64.b64decode(b64)

@torch.no_grad()
def predict_topk(model, x: torch.Tensor, k: int = 3):
    logits = model(x)
    probs = torch.softmax(logits, dim=1)
    conf, idx = probs.topk(k, dim=1)
    return idx.squeeze(0).tolist(), conf.squeeze(0).tolist()

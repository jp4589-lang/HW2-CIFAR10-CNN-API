import argparse, json
from pathlib import Path
import torch, torch.nn as nn, torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from .model import SimpleCIFAR10CNN

CIFAR10_CLASSES = ["airplane","automobile","bird","cat","deer","dog","frog","horse","ship","truck"]

def get_device(name: str) -> torch.device:
    if name == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        elif torch.backends.mps.is_available():
            return torch.device("mps")
        else:
            return torch.device("cpu")
    return torch.device(name)

def make_dataloaders(batch_size: int):
    tfm = transforms.Compose([
        transforms.Resize(64),
        transforms.CenterCrop(64),
        transforms.ToTensor(),
        transforms.Normalize((0.4914,0.4822,0.4465),(0.2470,0.2435,0.2616)),
    ])
    train_ds = datasets.CIFAR10(root="data", train=True,  download=True, transform=tfm)
    test_ds  = datasets.CIFAR10(root="data", train=False, download=True, transform=tfm)
    return (DataLoader(train_ds, batch_size=batch_size, shuffle=True,  num_workers=2, pin_memory=True),
            DataLoader(test_ds,  batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True))

@torch.no_grad()
def evaluate(model, loader, device) -> float:
    model.eval()
    total = correct = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        pred = model(x).argmax(1)
        correct += (pred == y).sum().item()
        total   += y.size(0)
    return correct / total if total else 0.0

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--device", type=str, default="auto", choices=["auto","cpu","cuda","mps"])
    p.add_argument("--save-dir", type=str, default="models")
    args = p.parse_args()

    device = get_device(args.device)
    print(f"Using device: {device}")

    train_loader, test_loader = make_dataloaders(args.batch_size)
    model = SimpleCIFAR10CNN().to(device)
    optim_ = optim.Adam(model.parameters(), lr=args.lr)
    lossfn = nn.CrossEntropyLoss()

    for epoch in range(1, args.epochs+1):
        model.train()
        running = 0.0
        for i, (x, y) in enumerate(train_loader, 1):
            x, y = x.to(device), y.to(device)
            optim_.zero_grad(set_to_none=True)
            loss = lossfn(model(x), y)
            loss.backward()
            optim_.step()
            running += loss.item()
            if i % 100 == 0:
                print(f"[Epoch {epoch}/{args.epochs}] [Batch {i}/{len(train_loader)}] loss: {running/100:.4f}")
                running = 0.0
        acc = evaluate(model, test_loader, device)
        print(f"Epoch {epoch} validation accuracy: {acc:.4%}")

    savedir = Path(args.save_dir); savedir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), savedir/"cifar10_cnn.pt")
    (savedir/"labels.json").write_text(json.dumps(CIFAR10_CLASSES))
    print(f"Saved weights to {savedir/'cifar10_cnn.pt'}")

if __name__ == "__main__":
    main()

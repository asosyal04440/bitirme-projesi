"""Trains the handwriting locator: a small U-Net that labels every pixel of
the table band (768x160) as paper, print, score ink or total ink, and
exports it to ONNX for the app (tract) and for the experiment's reader.

usage: train.py <data dir> <out.onnx> [--epochs 25] [--batch 32]
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

CLASSES = 4  # paper, print, score ink, total ink
# Ink is a few percent of the band: weigh it up so it is not given away.
WEIGHTS = torch.tensor([0.4, 1.0, 4.0, 4.0])


class Bands(Dataset):
    def __init__(self, files: list[Path], augment: bool):
        self.files, self.augment = files, augment

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        image = cv2.cvtColor(cv2.imread(str(self.files[i])), cv2.COLOR_BGR2RGB)
        label = cv2.imread(str(self.files[i].with_suffix(".png")), cv2.IMREAD_GRAYSCALE)
        if self.augment and np.random.random() < 0.5:
            # Another ink colour: the hue is not what tells ink from print.
            hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
            hsv[..., 0] = (hsv[..., 0].astype(int) + np.random.randint(0, 180)) % 180
            image = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
        x = torch.from_numpy(image).permute(2, 0, 1).float() / 255
        return x, torch.from_numpy(label.astype(np.int64))


def block(cin, cout):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
    )


class Locator(nn.Module):
    """U-Net, 4 levels. The deepest level sees about 90 px around a pixel:
    enough to tell the score row from the total row by the lines and labels
    around it."""

    def __init__(self, widths=(16, 32, 48, 64, 96)):
        super().__init__()
        self.down = nn.ModuleList()
        cin = 3
        for w in widths:
            self.down.append(block(cin, w))
            cin = w
        self.up = nn.ModuleList()
        self.merge = nn.ModuleList()
        for w_skip, w in zip(reversed(widths[:-1]), reversed(widths[1:])):
            self.up.append(nn.ConvTranspose2d(w, w_skip, 2, stride=2))
            self.merge.append(block(2 * w_skip, w_skip))
        self.head = nn.Conv2d(widths[0], CLASSES, 1)

    def forward(self, x):
        skips = []
        for i, down in enumerate(self.down):
            x = down(x)
            if i < len(self.down) - 1:
                skips.append(x)
                x = F.max_pool2d(x, 2)
        for up, merge in zip(self.up, self.merge):
            x = up(x)
            x = merge(torch.cat([x, skips.pop()], dim=1))
        return self.head(x)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("data", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--batch", type=int, default=32)
    args = ap.parse_args(argv)
    files = sorted(args.data.glob("*.jpg"))
    val, train = files[:800], files[800:]
    device = "cuda"
    model = Locator().to(device)
    print(f"{sum(p.numel() for p in model.parameters()) / 1e6:.2f} M parameters, {len(train)} train / {len(val)} val")
    loader = DataLoader(Bands(train, True), args.batch, shuffle=True, num_workers=6, persistent_workers=True, drop_last=True)
    val_loader = DataLoader(Bands(val, False), args.batch, num_workers=4)
    opt = torch.optim.AdamW(model.parameters(), 2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=args.epochs * len(loader))
    weights = WEIGHTS.to(device)
    scaler = torch.amp.GradScaler()
    best = 0.0
    for epoch in range(args.epochs):
        model.train()
        start = time.time()
        for x, y in loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.float16):
                loss = F.cross_entropy(model(x), y, weight=weights)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
        model.eval()
        inter = torch.zeros(CLASSES)
        union = torch.zeros(CLASSES)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            for x, y in val_loader:
                pred = model(x.to(device)).argmax(1).cpu()
                for c in range(CLASSES):
                    inter[c] += ((pred == c) & (y == c)).sum()
                    union[c] += ((pred == c) | (y == c)).sum()
        iou = (inter / union.clamp(min=1)).tolist()
        ink = (iou[2] + iou[3]) / 2
        print(f"epoch {epoch + 1}: loss {loss.item():.3f} IoU paper {iou[0]:.3f} print {iou[1]:.3f} "
              f"score {iou[2]:.3f} total {iou[3]:.3f} ({time.time() - start:.0f}s)", flush=True)
        if ink > best:
            best = ink
            torch.save(model.state_dict(), args.out.with_suffix(".pt"))
    model.load_state_dict(torch.load(args.out.with_suffix(".pt")))
    model.eval().cpu()
    torch.onnx.export(model, torch.zeros(1, 3, 160, 768), str(args.out), input_names=["band"], output_names=["classes"],
                      opset_version=17, dynamo=False)
    print(f"best ink IoU {best:.3f} -> {args.out} ({args.out.stat().st_size / 1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

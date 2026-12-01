"""키 소리 → 키 분류 CNN 학습과 평가.

입력: segment.py가 만든 npz(X: 키 소리 파형, y: 키 번호).
특징: 로그 멜 스펙트로그램을 샘플마다 평균 0·표준편차 1로 맞춘다(녹음 크기 차이를 지운다).
평가: 같은 세트 안에서는 키마다 층화한 k겹 교차검증, 다른 세트로는 전부 학습 후 전부 시험.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio
from sklearn.model_selection import StratifiedKFold

SR = 32000
DEV = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")

mel = torchaudio.transforms.MelSpectrogram(sample_rate=SR, n_fft=1024, hop_length=128, n_mels=64)


def features(x):
    """파형 (N, L) → 표준화한 로그 멜 (N, 1, 64, T)."""
    m = torch.log(mel(torch.as_tensor(x)) + 1e-6)
    m = (m - m.mean(dim=(1, 2), keepdim=True)) / (m.std(dim=(1, 2), keepdim=True) + 1e-6)
    return m[:, None]


def augment(m):
    """학습 때만: 시간 이동, 시간·주파수 가리기(SpecAugment)."""
    n, _, f, t = m.shape
    shift = torch.randint(-3, 4, (1,)).item()
    m = torch.roll(m, shift, dims=3)
    for _ in range(2):
        f0 = torch.randint(0, f - 8, (1,)).item()
        t0 = torch.randint(0, t - 10, (1,)).item()
        m = m.clone()
        m[:, :, f0:f0 + torch.randint(0, 8, (1,)).item(), :] = 0
        m[:, :, :, t0:t0 + torch.randint(0, 10, (1,)).item()] = 0
    return m


class Net(nn.Module):
    def __init__(self, n_cls=36):
        super().__init__()
        ch = [1, 32, 64, 128, 128]
        blocks = []
        for a, b in zip(ch, ch[1:]):
            blocks += [nn.Conv2d(a, b, 3, padding=1), nn.BatchNorm2d(b), nn.ReLU(),
                       nn.Conv2d(b, b, 3, padding=1), nn.BatchNorm2d(b), nn.ReLU(), nn.MaxPool2d(2)]
        self.body = nn.Sequential(*blocks)
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(128, n_cls))

    def forward(self, x):
        h = self.body(x)
        return self.head(h.mean(dim=(2, 3)))


def fit(Xtr, ytr, epochs=120, seed=0):
    torch.manual_seed(seed)
    net = Net().to(DEV)
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=3e-3, total_steps=epochs * ((len(Xtr) + 63) // 64))
    Xtr, ytr = Xtr.to(DEV), torch.as_tensor(ytr).to(DEV)
    for _ in range(epochs):
        net.train()
        perm = torch.randperm(len(Xtr), device=DEV)
        for i in range(0, len(Xtr), 64):
            idx = perm[i:i + 64]
            loss = F.cross_entropy(net(augment(Xtr[idx])), ytr[idx], label_smoothing=0.1)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
    return net


@torch.no_grad()
def evaluate(net, X, y):
    net.eval()
    logits = torch.cat([net(X[i:i + 256].to(DEV)).cpu() for i in range(0, len(X), 256)])
    y = torch.as_tensor(y)
    top5 = logits.topk(5, dim=1).indices
    return {
        "top1": (top5[:, 0] == y).float().mean().item(),
        "top5": (top5 == y[:, None]).any(dim=1).float().mean().item(),
        "pred": top5[:, 0].tolist(),
    }


def load(p):
    d = np.load(p)
    return features(d["X"]), d["y"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("train", type=Path)
    ap.add_argument("--test", type=Path, help="없으면 train 세트 안에서 교차검증")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--save", type=Path, help="전체로 학습한 모델 저장 경로")
    ap.add_argument("--out", type=Path, help="결과 JSON")
    a = ap.parse_args()

    t0 = time.time()
    X, y = load(a.train)
    res = {"train": str(a.train), "device": DEV, "epochs": a.epochs}
    if a.test is None:
        folds = []
        for k, (tr, te) in enumerate(StratifiedKFold(a.folds, shuffle=True, random_state=0).split(np.zeros(len(y)), y)):
            net = fit(X[tr], y[tr], a.epochs, seed=k)
            r = evaluate(net, X[te], y[te])
            folds.append({"top1": r["top1"], "top5": r["top5"]})
            print(f"fold {k}: top1 {r['top1']:.3f} top5 {r['top5']:.3f}  ({time.time() - t0:.0f}s)", flush=True)
        res["mode"] = f"{a.folds}-fold CV"
        res["folds"] = folds
        res["top1"] = float(np.mean([f["top1"] for f in folds]))
        res["top5"] = float(np.mean([f["top5"] for f in folds]))
    else:
        Xt, yt = load(a.test)
        net = fit(X, y, a.epochs)
        r = evaluate(net, Xt, yt)
        res.update({"mode": "train→test", "test": str(a.test), "top1": r["top1"], "top5": r["top5"]})
        if a.save:
            torch.save(net.state_dict(), a.save)
    res["seconds"] = round(time.time() - t0, 1)
    print(json.dumps({k: v for k, v in res.items() if k != "folds"}, ensure_ascii=False))
    if a.out:
        a.out.write_text(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

import argparse
import json
import math
import os
import random
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import torch
import torch.nn as nn
import torch.nn.functional as F


# ----------------------------
# Utilities
# ----------------------------

def DetectDataIndex(gamesJsonlPath: Path) -> int | None:
    """
    If path looks like data/TrainingData_7/games.jsonl, return 7.
    Otherwise None.
    """
    parts = list(gamesJsonlPath.resolve().parts)
    for p in parts:
        if p.startswith("TrainingData_"):
            try:
                return int(p.split("_", 1)[1])
            except Exception:
                return None
    return None


def SetSeed(seed: int):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def PrintLabelStats(jsonlPath: Path, maxLines: int = 200000):
    """
    Quick dataset sanity: prints mean y and rough distribution.
    bins: <0.1, <0.4, <0.6, <0.9, >=0.9
    """
    bins = [0, 0, 0, 0, 0]
    n = 0
    s = 0.0
    with jsonlPath.open("r", encoding="utf-8") as f:
        for line in f:
            if n >= maxLines:
                break
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            y = float(obj["y"])
            s += y
            n += 1
            if y < 0.1:
                bins[0] += 1
            elif y < 0.4:
                bins[1] += 1
            elif y < 0.6:
                bins[2] += 1
            elif y < 0.9:
                bins[3] += 1
            else:
                bins[4] += 1

    if n:
        print(f"Label stats (first {n}): mean={s/n:.3f} bins={bins}")


# ----------------------------
# SFEN -> tensor encoder
# ----------------------------

# We avoid importing python-shogi here to keep training dependency-light.
# Instead we parse the SFEN board string ourselves for a simple value net.

# Piece planes: 14 per side (including promoted pieces), then hand planes, then side-to-move.
pieceTypes = ["P", "L", "N", "S", "G", "B", "R", "K", "+P", "+L", "+N", "+S", "+B", "+R"]
pieceToIndex = {p: i for i, p in enumerate(pieceTypes)}

handTypes = ["P", "L", "N", "S", "G", "B", "R"]
handToIndex = {p: i for i, p in enumerate(handTypes)}

# reasonable caps for normalization
handCaps = {"P": 18, "L": 4, "N": 4, "S": 4, "G": 4, "B": 2, "R": 2}


def ParseHand(handStr: str) -> dict[str, int]:
    """
    SFEN hand string examples:
      "-" (none)
      "P2p" (black has P, white has 2 pawns)
      "2Rb3p" etc.
    In SFEN:
      Uppercase = black, lowercase = white.
      Digits are counts (can be multiple digits).
    """
    if handStr == "-" or not handStr:
        return {}

    out: dict[str, int] = {}
    i = 0
    while i < len(handStr):
        # parse optional count
        j = i
        while j < len(handStr) and handStr[j].isdigit():
            j += 1
        count = int(handStr[i:j]) if j > i else 1
        if j >= len(handStr):
            break
        piece = handStr[j]
        i = j + 1
        out[piece] = out.get(piece, 0) + count
    return out


def SfenToTensor(sfen: str) -> torch.Tensor:
    """
    Returns float tensor [C, 9, 9] with:
      - 28 piece planes (14 black + 14 white)
      - 14 hand planes (7 black + 7 white) filled with normalized counts
      - 1 side-to-move plane (all 1 if black to move else 0)
    Total C = 43
    """
    parts = sfen.split()
    if len(parts) == 4:
        boardPart, turnPart, handPart, _moveNo = parts
    elif len(parts) == 3:
        boardPart, turnPart, handPart = parts
    else:
        raise ValueError(f"Bad SFEN (expected 3 or 4 fields): {sfen!r}")

    cPieces = 28
    cHand = 14
    cTurn = 1
    C = cPieces + cHand + cTurn

    x = torch.zeros((C, 9, 9), dtype=torch.float32)

    # --- board pieces
    ranks = boardPart.split("/")
    if len(ranks) != 9:
        raise ValueError(f"Bad SFEN board: {boardPart}")

    for r, rank in enumerate(ranks):
        fileIdx = 0
        i = 0
        while i < len(rank):
            ch = rank[i]
            if ch.isdigit():
                fileIdx += int(ch)
                i += 1
                continue

            # promoted piece like "+P"
            if ch == "+":
                if i + 1 >= len(rank):
                    raise ValueError(f"Bad promoted piece in rank: {rank}")
                pieceCode = "+" + rank[i + 1]
                i += 2
            else:
                pieceCode = ch
                i += 1

            if fileIdx >= 9:
                raise ValueError(f"Rank overflow in SFEN rank: {rank}")

            isBlack = pieceCode.isupper() or (pieceCode.startswith("+") and pieceCode[1].isupper())
            # normalize piece symbol to our keys (use uppercase for lookup)
            key = pieceCode.upper() if not pieceCode.startswith("+") else ("+" + pieceCode[1].upper())

            if key not in pieceToIndex:
                # ignore unknown (shouldn't happen)
                fileIdx += 1
                continue

            plane = pieceToIndex[key] + (0 if isBlack else 14)
            x[plane, r, fileIdx] = 1.0
            fileIdx += 1

    # --- hands
    hands = ParseHand(handPart)
    for sym, cnt in hands.items():
        isBlack = sym.isupper()
        key = sym.upper()
        if key not in handToIndex:
            continue
        cap = handCaps.get(key, 4)
        val = min(cnt, cap) / float(cap)
        plane = handToIndex[key] + (0 if isBlack else 7)
        x[cPieces + plane, :, :] = val  # fill entire plane with normalized count

    # --- side to move
    blackToMove = 1.0 if turnPart.lower() == "b" else 0.0
    x[cPieces + cHand, :, :] = blackToMove

    return x


# ----------------------------
# Dataset / Loader
# ----------------------------

@dataclass
class Sample:
    sfen: str
    y: float


def IterJsonl(path: Path) -> Iterable[Sample]:
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            yield Sample(sfen=obj["sfen"], y=float(obj["y"]))


class JsonlValueDataset(torch.utils.data.Dataset):
    def __init__(self, jsonlPath: Path, maxSamples: int | None = None):
        self.jsonlPath = jsonlPath
        self.offsets: list[int] = []

        # build line offsets for random access without loading everything into RAM
        with jsonlPath.open("rb") as f:
            pos = 0
            n = 0
            while True:
                line = f.readline()
                if not line:
                    break
                self.offsets.append(pos)
                pos = f.tell()
                n += 1
                if maxSamples is not None and n >= maxSamples:
                    break

    def __len__(self):
        return len(self.offsets)

    def __getitem__(self, idx):
        off = self.offsets[idx]
        with self.jsonlPath.open("rb") as f:
            f.seek(off)
            line = f.readline().decode("utf-8").strip()
        obj = json.loads(line)
        x = SfenToTensor(obj["sfen"])        # [C,9,9]
        y = torch.tensor([float(obj["y"])], dtype=torch.float32)  # [1]
        return x, y


# ----------------------------
# Model
# ----------------------------

class ValueNet(nn.Module):
    def __init__(self, inPlanes: int = 43):
        super().__init__()
        self.conv1 = nn.Conv2d(inPlanes, 64, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(64, 64, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(64, 64, kernel_size=3, padding=1)
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 9 * 9, 128),
            nn.ReLU(),
            nn.Linear(128, 1),
        )

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = F.relu(self.conv3(x))
        x = self.head(x)
        # output in [0,1] as win-prob
        return torch.sigmoid(x)


# ----------------------------
# Train
# ----------------------------

def SaveCheckpoint(model: nn.Module, outPath: Path, extra: dict):
    outPath.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "state_dict": model.state_dict(),
        "extra": extra,
    }
    torch.save(payload, outPath)


def main():
    ap = argparse.ArgumentParser(description="Train a Shogi value network from games.jsonl (SFEN + outcome label).")
    ap.add_argument("--data", required=True, help="Path to games.jsonl (e.g. data/TrainingData_7/games.jsonl)")
    ap.add_argument("--models-dir", default="models", help="Directory to save .pth files (default: models/)")
    ap.add_argument("--cpu", action="store_true", help="Force CPU even if CUDA is available")

    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=123)

    ap.add_argument("--max-samples", type=int, default=None, help="Limit dataset size (debug)")
    ap.add_argument("--val-split", type=float, default=0.05, help="Validation split (default 0.05)")
    ap.add_argument("--log-every", type=int, default=200, help="Steps between logs (default 200)")
    args = ap.parse_args()

    SetSeed(args.seed)

    dataPath = Path(args.data)
    if not dataPath.exists():
        raise SystemExit(f"Data file not found: {dataPath}")

    PrintLabelStats(dataPath)

    dataIdx = DetectDataIndex(dataPath)
    modelsDir = Path(args.models_dir)

    # Decide device (GPU default)
    device = torch.device("cpu" if args.cpu else ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"Device: {device}")

    # Dataset
    ds = JsonlValueDataset(dataPath, maxSamples=args.max_samples)
    n = len(ds)
    if n < 100:
        raise SystemExit(f"Dataset too small ({n} samples).")

    # Train/val split
    nVal = max(1, int(n * args.val_split))
    nTrain = n - nVal
    trainDs, valDs = torch.utils.data.random_split(ds, [nTrain, nVal])

    trainLoader = torch.utils.data.DataLoader(
        trainDs,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
    )
    valLoader = torch.utils.data.DataLoader(
        valDs,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
    )

    # Model
    model = ValueNet(inPlanes=43).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    lossFn = nn.BCELoss()

    # Output naming
    if dataIdx is None:
        modelName = "NNModel_Data_Unknown.pth"
    else:
        modelName = f"NNModel_Data_{dataIdx}.pth"

    outPath = modelsDir / modelName
    outMetaPath = modelsDir / (modelName + ".meta.json")

    # Best + latest (we make "latest" == best so Tier 4 always uses best)
    bestPath = modelsDir / "NNModel_Best.pth"
    latestPath = modelsDir / "NNModel_Latest.pth"

    print(f"Will save to: {outPath}")
    print(f"Best model path: {bestPath}")
    print(f"Latest (best) path: {latestPath}")

    globalStep = 0
    startTime = time.time()

    history = {
        "data": str(dataPath),
        "data_index": dataIdx,
        "device": str(device),
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "seed": args.seed,
        "n_total": n,
        "n_train": nTrain,
        "n_val": nVal,
        "train": [],
        "val": [],
    }

    bestVal = float("inf")

    for epoch in range(1, args.epochs + 1):
        model.train()
        running = 0.0

        for xb, yb in trainLoader:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)

            pred = model(xb)
            loss = lossFn(pred, yb)

            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

            running += loss.item()
            globalStep += 1

            if globalStep % args.log_every == 0:
                avg = running / args.log_every
                running = 0.0
                elapsed = time.time() - startTime
                print(f"epoch {epoch} step {globalStep} train_loss {avg:.4f} elapsed {elapsed/60:.1f}m")
                history["train"].append({"epoch": epoch, "step": globalStep, "loss": avg, "elapsed_sec": elapsed})

        # Validation
        model.eval()
        valLoss = 0.0
        with torch.no_grad():
            for xb, yb in valLoader:
                xb = xb.to(device, non_blocking=True)
                yb = yb.to(device, non_blocking=True)
                pred = model(xb)
                valLoss += lossFn(pred, yb).item()

        valLoss /= max(1, len(valLoader))
        elapsed = time.time() - startTime
        print(f"epoch {epoch} val_loss {valLoss:.4f} elapsed {elapsed/60:.1f}m")
        history["val"].append({"epoch": epoch, "val_loss": valLoss, "elapsed_sec": elapsed})

        # Save per-epoch checkpoint (for reproducibility)
        extra = {
            "epoch": epoch,
            "global_step": globalStep,
            "val_loss": valLoss,
            "data": str(dataPath),
            "data_index": dataIdx,
        }
        SaveCheckpoint(model, outPath, extra)

        # Save best + update latest (latest == best)
        if valLoss < bestVal:
            bestVal = valLoss
            SaveCheckpoint(model, bestPath, extra | {"best_val_loss": bestVal})
            try:
                shutil.copyfile(bestPath, latestPath)
            except Exception:
                pass

        # Also write meta/log
        modelsDir.mkdir(parents=True, exist_ok=True)
        outMetaPath.write_text(json.dumps(history, indent=2), encoding="utf-8")

    print("Done.")
    print(f"Model (last epoch): {outPath}")
    print(f"Meta            : {outMetaPath}")
    print(f"Best val_loss    : {bestVal:.4f}")
    print(f"Best model       : {bestPath}")
    print(f"Latest (best)    : {latestPath}")


if __name__ == "__main__":
    main()
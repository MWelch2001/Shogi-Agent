import argparse
import json
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F


# ----------------------------
# Encoder (same logic as Train.py)
# ----------------------------

pieceTypes = ["P", "L", "N", "S", "G", "B", "R", "K", "+P", "+L", "+N", "+S", "+B", "+R"]
pieceToIndex = {p: i for i, p in enumerate(pieceTypes)}

handTypes = ["P", "L", "N", "S", "G", "B", "R"]
handToIndex = {p: i for i, p in enumerate(handTypes)}

handCaps = {"P": 18, "L": 4, "N": 4, "S": 4, "G": 4, "B": 2, "R": 2}


def ParseHand(handStr: str) -> dict[str, int]:
    if handStr == "-" or not handStr:
        return {}

    handCounts: dict[str, int] = {}
    i = 0
    while i < len(handStr):
        j = i
        while j < len(handStr) and handStr[j].isdigit():
            j += 1

        count = int(handStr[i:j]) if j > i else 1
        if j >= len(handStr):
            break

        pieceSym = handStr[j]
        i = j + 1
        handCounts[pieceSym] = handCounts.get(pieceSym, 0) + count

    return handCounts


def SfenToTensor(sfenStr: str) -> torch.Tensor:
    parts = sfenStr.split()
    if len(parts) == 4:
        boardPart, turnPart, handPart, _moveNo = parts
    elif len(parts) == 3:
        boardPart, turnPart, handPart = parts
    else:
        raise ValueError(f"Bad SFEN (expected 3 or 4 fields): {sfenStr!r}")

    cPieces = 28
    cHand = 14
    cTurn = 1
    cTotal = cPieces + cHand + cTurn

    x = torch.zeros((cTotal, 9, 9), dtype=torch.float32)

    ranks = boardPart.split("/")
    if len(ranks) != 9:
        raise ValueError(f"Bad SFEN board: {boardPart}")

    for r, rank in enumerate(ranks):
        fileIndex = 0
        i = 0
        while i < len(rank):
            ch = rank[i]

            if ch.isdigit():
                fileIndex += int(ch)
                i += 1
                continue

            if ch == "+":
                if i + 1 >= len(rank):
                    raise ValueError(f"Bad promoted piece in rank: {rank}")
                pieceCode = "+" + rank[i + 1]
                i += 2
            else:
                pieceCode = ch
                i += 1

            if fileIndex >= 9:
                raise ValueError(f"Rank overflow in SFEN rank: {rank}")

            isBlack = pieceCode.isupper() or (pieceCode.startswith("+") and pieceCode[1].isupper())
            key = pieceCode.upper() if not pieceCode.startswith("+") else ("+" + pieceCode[1].upper())

            if key in pieceToIndex:
                plane = pieceToIndex[key] + (0 if isBlack else 14)
                x[plane, r, fileIndex] = 1.0

            fileIndex += 1

    handCounts = ParseHand(handPart)
    for sym, cnt in handCounts.items():
        isBlack = sym.isupper()
        key = sym.upper()
        if key not in handToIndex:
            continue

        cap = handCaps.get(key, 4)
        val = min(cnt, cap) / float(cap)
        plane = handToIndex[key] + (0 if isBlack else 7)
        x[cPieces + plane, :, :] = val

    blackToMove = 1.0 if turnPart.lower() == "b" else 0.0
    x[cPieces + cHand, :, :] = blackToMove

    return x


# ----------------------------
# Model (same as Train.py)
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
        return torch.sigmoid(x)


class ValueModel:
    """
    Integration wrapper:
      - Loads checkpoint once
      - Predict(sfenStr) -> float in [0,1]
    GPU default; use forceCpu=True to override.
    """
    def __init__(self, modelPath: str = "models/NNModel_Latest.pth", forceCpu: bool = False):
        self.device = torch.device("cpu" if forceCpu else ("cuda" if torch.cuda.is_available() else "cpu"))
        self.modelPath = Path(modelPath)
        if not self.modelPath.exists():
            raise FileNotFoundError(f"Model not found: {self.modelPath}")

        checkpoint = torch.load(self.modelPath, map_location=self.device)
        self.model = ValueNet(inPlanes=43).to(self.device)
        self.model.load_state_dict(checkpoint["state_dict"])
        self.model.eval()

    @torch.no_grad()
    def Predict(self, sfenStr: str) -> float:
        x = SfenToTensor(sfenStr).unsqueeze(0).to(self.device)
        return float(self.model(x).item())


def main():
    ap = argparse.ArgumentParser(description="NN integration helper: load value model and evaluate SFEN.")
    ap.add_argument("--model", default="models/NNModel_Latest.pth")
    ap.add_argument("--cpu", action="store_true")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--sfen")
    g.add_argument("--jsonl")
    args = ap.parse_args()

    if args.sfen:
        sfenStr = args.sfen.strip()
    else:
        with open(args.jsonl, "r", encoding="utf-8") as f:
            obj = json.loads(f.readline())
        sfenStr = obj["sfen"]

    valueModel = ValueModel(modelPath=args.model, forceCpu=args.cpu)
    print(valueModel.Predict(sfenStr))


if __name__ == "__main__":
    main()
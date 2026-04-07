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

def detect_data_index(games_jsonl_path: Path) -> int | None:
    """
    If path looks like data/TrainingData_7/games.jsonl, return 7.
    Otherwise None.
    """
    parts = list(games_jsonl_path.resolve().parts)
    for p in parts:
        if p.startswith("TrainingData_"):
            try:
                return int(p.split("_", 1)[1])
            except Exception:
                return None
    return None


def set_seed(seed: int):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def print_label_stats(jsonl_path: Path, max_lines: int = 200000):
    """
    Quick dataset sanity: prints mean y and rough distribution.
    bins: <0.1, <0.4, <0.6, <0.9, >=0.9
    """
    bins = [0, 0, 0, 0, 0]
    n = 0
    s = 0.0
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            if n >= max_lines:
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
PIECE_TYPES = ["P", "L", "N", "S", "G", "B", "R", "K", "+P", "+L", "+N", "+S", "+B", "+R"]
PIECE_TO_INDEX = {p: i for i, p in enumerate(PIECE_TYPES)}

HAND_TYPES = ["P", "L", "N", "S", "G", "B", "R"]
HAND_TO_INDEX = {p: i for i, p in enumerate(HAND_TYPES)}

# reasonable caps for normalization
HAND_CAPS = {"P": 18, "L": 4, "N": 4, "S": 4, "G": 4, "B": 2, "R": 2}


def parse_hand(hand_str: str) -> dict[str, int]:
    """
    SFEN hand string examples:
      "-" (none)
      "P2p" (black has P, white has 2 pawns)
      "2Rb3p" etc.
    In SFEN:
      Uppercase = black, lowercase = white.
      Digits are counts (can be multiple digits).
    """
    if hand_str == "-" or not hand_str:
        return {}

    out: dict[str, int] = {}
    i = 0
    while i < len(hand_str):
        # parse optional count
        j = i
        while j < len(hand_str) and hand_str[j].isdigit():
            j += 1
        count = int(hand_str[i:j]) if j > i else 1
        if j >= len(hand_str):
            break
        piece = hand_str[j]
        i = j + 1
        out[piece] = out.get(piece, 0) + count
    return out


def sfen_to_tensor(sfen: str) -> torch.Tensor:
    """
    Returns float tensor [C, 9, 9] with:
      - 28 piece planes (14 black + 14 white)
      - 14 hand planes (7 black + 7 white) filled with normalized counts
      - 1 side-to-move plane (all 1 if black to move else 0)
    Total C = 43
    """
    parts = sfen.split()
    if len(parts) == 4:
        board_part, turn_part, hand_part, _move_no = parts
    elif len(parts) == 3:
        board_part, turn_part, hand_part = parts
    else:
        raise ValueError(f"Bad SFEN (expected 3 or 4 fields): {sfen!r}")

    C_PIECES = 28
    C_HAND = 14
    C_TURN = 1
    C = C_PIECES + C_HAND + C_TURN

    x = torch.zeros((C, 9, 9), dtype=torch.float32)

    # --- board pieces
    ranks = board_part.split("/")
    if len(ranks) != 9:
        raise ValueError(f"Bad SFEN board: {board_part}")

    for r, rank in enumerate(ranks):
        file_idx = 0
        i = 0
        while i < len(rank):
            ch = rank[i]
            if ch.isdigit():
                file_idx += int(ch)
                i += 1
                continue

            # promoted piece like "+P"
            if ch == "+":
                if i + 1 >= len(rank):
                    raise ValueError(f"Bad promoted piece in rank: {rank}")
                piece_code = "+" + rank[i + 1]
                i += 2
            else:
                piece_code = ch
                i += 1

            if file_idx >= 9:
                raise ValueError(f"Rank overflow in SFEN rank: {rank}")

            is_black = piece_code.isupper() or (piece_code.startswith("+") and piece_code[1].isupper())
            # normalize piece symbol to our keys (use uppercase for lookup)
            key = piece_code.upper() if not piece_code.startswith("+") else ("+" + piece_code[1].upper())

            if key not in PIECE_TO_INDEX:
                # ignore unknown (shouldn't happen)
                file_idx += 1
                continue

            plane = PIECE_TO_INDEX[key] + (0 if is_black else 14)
            x[plane, r, file_idx] = 1.0
            file_idx += 1

    # --- hands
    hands = parse_hand(hand_part)
    for sym, cnt in hands.items():
        is_black = sym.isupper()
        key = sym.upper()
        if key not in HAND_TO_INDEX:
            continue
        cap = HAND_CAPS.get(key, 4)
        val = min(cnt, cap) / float(cap)
        plane = HAND_TO_INDEX[key] + (0 if is_black else 7)
        x[C_PIECES + plane, :, :] = val  # fill entire plane with normalized count

    # --- side to move
    black_to_move = 1.0 if turn_part.lower() == "b" else 0.0
    x[C_PIECES + C_HAND, :, :] = black_to_move

    return x


# ----------------------------
# Dataset / Loader
# ----------------------------

@dataclass
class Sample:
    sfen: str
    y: float


def iter_jsonl(path: Path) -> Iterable[Sample]:
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            yield Sample(sfen=obj["sfen"], y=float(obj["y"]))


class JsonlValueDataset(torch.utils.data.Dataset):
    def __init__(self, jsonl_path: Path, max_samples: int | None = None):
        self.jsonl_path = jsonl_path
        self.offsets: list[int] = []

        # build line offsets for random access without loading everything into RAM
        with jsonl_path.open("rb") as f:
            pos = 0
            n = 0
            while True:
                line = f.readline()
                if not line:
                    break
                self.offsets.append(pos)
                pos = f.tell()
                n += 1
                if max_samples is not None and n >= max_samples:
                    break

    def __len__(self):
        return len(self.offsets)

    def __getitem__(self, idx):
        off = self.offsets[idx]
        with self.jsonl_path.open("rb") as f:
            f.seek(off)
            line = f.readline().decode("utf-8").strip()
        obj = json.loads(line)
        x = sfen_to_tensor(obj["sfen"])        # [C,9,9]
        y = torch.tensor([float(obj["y"])], dtype=torch.float32)  # [1]
        return x, y


# ----------------------------
# Model
# ----------------------------

class ValueNet(nn.Module):
    def __init__(self, in_planes: int = 43):
        super().__init__()
        self.conv1 = nn.Conv2d(in_planes, 64, kernel_size=3, padding=1)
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

def save_checkpoint(model: nn.Module, out_path: Path, extra: dict):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "state_dict": model.state_dict(),
        "extra": extra,
    }
    torch.save(payload, out_path)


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

    set_seed(args.seed)

    data_path = Path(args.data)
    if not data_path.exists():
        raise SystemExit(f"Data file not found: {data_path}")

    print_label_stats(data_path)

    data_idx = detect_data_index(data_path)
    models_dir = Path(args.models_dir)

    # Decide device (GPU default)
    device = torch.device("cpu" if args.cpu else ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"Device: {device}")

    # Dataset
    ds = JsonlValueDataset(data_path, max_samples=args.max_samples)
    n = len(ds)
    if n < 100:
        raise SystemExit(f"Dataset too small ({n} samples).")

    # Train/val split
    n_val = max(1, int(n * args.val_split))
    n_train = n - n_val
    train_ds, val_ds = torch.utils.data.random_split(ds, [n_train, n_val])

    train_loader = torch.utils.data.DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
    )
    val_loader = torch.utils.data.DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
    )

    # Model
    model = ValueNet(in_planes=43).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    loss_fn = nn.BCELoss()

    # Output naming
    if data_idx is None:
        model_name = "NNModel_Data_Unknown.pth"
    else:
        model_name = f"NNModel_Data_{data_idx}.pth"

    out_path = models_dir / model_name
    out_meta_path = models_dir / (model_name + ".meta.json")

    # Best + latest (we make "latest" == best so Tier 4 always uses best)
    best_path = models_dir / "NNModel_Best.pth"
    latest_path = models_dir / "NNModel_Latest.pth"

    print(f"Will save to: {out_path}")
    print(f"Best model path: {best_path}")
    print(f"Latest (best) path: {latest_path}")

    global_step = 0
    start_time = time.time()

    history = {
        "data": str(data_path),
        "data_index": data_idx,
        "device": str(device),
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "seed": args.seed,
        "n_total": n,
        "n_train": n_train,
        "n_val": n_val,
        "train": [],
        "val": [],
    }

    best_val = float("inf")

    for epoch in range(1, args.epochs + 1):
        model.train()
        running = 0.0

        for xb, yb in train_loader:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)

            pred = model(xb)
            loss = loss_fn(pred, yb)

            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

            running += loss.item()
            global_step += 1

            if global_step % args.log_every == 0:
                avg = running / args.log_every
                running = 0.0
                elapsed = time.time() - start_time
                print(f"epoch {epoch} step {global_step} train_loss {avg:.4f} elapsed {elapsed/60:.1f}m")
                history["train"].append({"epoch": epoch, "step": global_step, "loss": avg, "elapsed_sec": elapsed})

        # Validation
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb = xb.to(device, non_blocking=True)
                yb = yb.to(device, non_blocking=True)
                pred = model(xb)
                val_loss += loss_fn(pred, yb).item()

        val_loss /= max(1, len(val_loader))
        elapsed = time.time() - start_time
        print(f"epoch {epoch} val_loss {val_loss:.4f} elapsed {elapsed/60:.1f}m")
        history["val"].append({"epoch": epoch, "val_loss": val_loss, "elapsed_sec": elapsed})

        # Save per-epoch checkpoint (for reproducibility)
        extra = {
            "epoch": epoch,
            "global_step": global_step,
            "val_loss": val_loss,
            "data": str(data_path),
            "data_index": data_idx,
        }
        save_checkpoint(model, out_path, extra)

        # Save best + update latest (latest == best)
        if val_loss < best_val:
            best_val = val_loss
            save_checkpoint(model, best_path, extra | {"best_val_loss": best_val})
            try:
                shutil.copyfile(best_path, latest_path)
            except Exception:
                pass

        # Also write meta/log
        models_dir.mkdir(parents=True, exist_ok=True)
        out_meta_path.write_text(json.dumps(history, indent=2), encoding="utf-8")

    print("Done.")
    print(f"Model (last epoch): {out_path}")
    print(f"Meta            : {out_meta_path}")
    print(f"Best val_loss    : {best_val:.4f}")
    print(f"Best model       : {best_path}")
    print(f"Latest (best)    : {latest_path}")


if __name__ == "__main__":
    main()
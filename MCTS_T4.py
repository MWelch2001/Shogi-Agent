"""
MCTS_T4.py — Tier 4: MCTS with Neural Network evaluation
--------------------------------------------------------
Tier 4 upgrade:
- Uses a trained NN value function at leaf nodes.
- Caches NN evaluations on each expanded node (T4Node) so NN inference
  happens once per expanded node, not once per MCTS iteration.

The NN predicts win probability for the *side to move*.
So when we want "value for rootTurn" but board.turn != rootTurn, we invert:
value(rootTurn) = 1 - value(side-to-move).
"""

from __future__ import annotations

import math
from pathlib import Path
from platform import node

import shogi
import torch
import torch.nn as nn
import torch.nn.functional as F

from MCTS_Base import MCTSAgentBase, MCTSNode, config, pieceValues, CAPTURE_BONUS_WEIGHT


# ----------------------------
# NN Encoder (same as Train.py)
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
# Material helpers (match Benchmark.py semantics)
# ----------------------------

def MaterialScore(board: shogi.Board, color: bool) -> int:
    score = 0
    for sq in range(81):
        p = board.piece_at(sq)
        if p and p.color == color:
            score += pieceValues.get(p.piece_type, 0)
    for pt, cnt in board.pieces_in_hand[color].items():
        score += pieceValues.get(pt, 0) * cnt
    return score


def MaterialDiff(board: shogi.Board, rootTurn: bool) -> int:
    other = shogi.WHITE if rootTurn == shogi.BLACK else shogi.BLACK
    return MaterialScore(board, rootTurn) - MaterialScore(board, other)


def SquashMatTo01(matDiff: int, scale: float = 200.0) -> float:
    return 1.0 / (1.0 + math.exp(-matDiff / scale))


# ----------------------------
# NN Model (same as Train.py)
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


_valueModel: ValueNet | None = None
_valueDevice: torch.device | None = None

_evalCache: dict[str, float] = {}
_evalCacheMax = 200000


def GetDevice() -> torch.device:
    forceCpu = bool(config.get("force_cpu_nn", False))
    if forceCpu:
        return torch.device("cpu")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def GetValueModel() -> tuple[ValueNet, torch.device]:
    global _valueModel, _valueDevice
    if _valueModel is not None and _valueDevice is not None:
        return _valueModel, _valueDevice

    modelPath = Path("models") / "NNModel_Latest.pth"
    if not modelPath.exists():
        raise FileNotFoundError(f"NN checkpoint not found: {modelPath}")

    device = GetDevice()

    # Optional one-time debug print
    if bool(config.get("t4_print_device", False)):
        print("T4 NN device:", device)

    checkpoint = torch.load(modelPath, map_location=device)
    model = ValueNet(inPlanes=43).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()

    _valueModel = model
    _valueDevice = device
    return _valueModel, _valueDevice


@torch.inference_mode()
def PredictSideToMoveValue(board: shogi.Board) -> float:
    model, device = GetValueModel()
    sfenStr = board.sfen()

    cached = _evalCache.get(sfenStr)
    if cached is not None:
        return cached

    x = SfenToTensor(sfenStr).unsqueeze(0).to(device)  # [1,43,9,9]
    v = float(model(x).item())  # already sigmoid

    if len(_evalCache) < _evalCacheMax:
        _evalCache[sfenStr] = v

    return v


# ----------------------------
# Tier 4 Node + Agent
# ----------------------------

class T4Node(MCTSNode):
    def __init__(self, board, parent=None, move=None):
        super().__init__(board, parent=parent, move=move)
        self.nnValueSideToMove = PredictSideToMoveValue(board)


class T4Agent(MCTSAgentBase):
    def Evaluate(self, board, currentColor=None):
        if currentColor is None:
            currentColor = board.turn
        vSideToMove = PredictSideToMoveValue(board)
        return vSideToMove if board.turn == currentColor else (1.0 - vSideToMove)

    def Rollout(self, board, rootTurn=None):
        # Fallback (Tier 4 primarily uses cached node values in MctsSearch below)
        if rootTurn is None:
            rootTurn = board.turn

        rolloutDepth = int(config.get("t4_rollout_depth", 0))
        movesMade = []

        for _ in range(rolloutDepth):
            if board.is_game_over():
                break
            move = self._HeuristicMove(board)
            if not move:
                break
            board.push(move)
            movesMade.append(move)

        if board.is_game_over():
            value = 0.0 if board.turn == rootTurn else 1.0
        else:
            value = self.Evaluate(board, currentColor=rootTurn)

        for _ in movesMade:
            board.pop()

        return value

    def MctsSearch(self, board, iterations=None):
        rootTurn = board.turn
        moveNumberBefore = board.move_number

        if iterations is None:
            iterations = config["iterations"]

        root = T4Node(board)

        for _ in range(iterations):
            node = root
            depth = 0

            # Selection
            while node.IsFullyExpanded() and not node.IsTerminal(board):
                node = node.BestChild()
                board.push(node.move)
                depth += 1

            # Expansion (manual, because we want T4Node not MCTSNode)
            if not node.IsTerminal(board) and not node.IsFullyExpanded():
                move = node.untriedMoves.pop()
                board.push(move)
                child = T4Node(board, parent=node, move=move)
                node.children.append(child)
                node = child
                depth += 1

            # Leaf evaluation
            if board.is_fourfold_repetition():
                result = 0.3
            elif board.is_game_over():
                # After a mating move is pushed, board.turn becomes the mated side.
                result = 0.0 if board.turn == rootTurn else 1.0
            else:
                vSideToMove = node.nnValueSideToMove
                vRoot = vSideToMove if board.turn == rootTurn else (1.0 - vSideToMove)

                alpha = float(config.get("t4_value_alpha", 0.85))
                matScale = float(config.get("t4_mat_scale", 200.0))

                mat = MaterialDiff(board, rootTurn)
                mat01 = SquashMatTo01(mat, scale=matScale)

                result = alpha * vRoot + (1.0 - alpha) * mat01

            # Backprop
            node.Backpropagate(result, rootTurn, rootTurn)

            # Undo moves back to root
            for _ in range(depth):
                board.pop()

        if root.children:
            def ScoreChild(c):
                target = board.piece_at(c.move.to_square)
                bonus = pieceValues.get(target.piece_type, 0) * CAPTURE_BONUS_WEIGHT if target else 0.0
                return c.visits + bonus

            assert board.move_number == moveNumberBefore, \
                f"Board dirty: was {moveNumberBefore}, now {board.move_number}"
            return max(root.children, key=ScoreChild).move, root

        return None, root


Agent = T4Agent()
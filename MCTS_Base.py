"""
MCTS_Base.py
-------------
Abstract base class for all MCTS agent tiers.
Each tier subclasses MCTSAgentBase and overrides Evaluate and/or Rollout.
Analogous to a C# interface — subclasses that don't implement abstract
methods will throw a TypeError at instantiation.
"""
_BP_DEBUG = {"n": 0}

from platform import node
from unittest import result
from unittest import result

import shogi
import random
import math
import json
from abc import ABC, abstractmethod

with open("config.json") as f:
    config = json.load(f)

pieceValues = {
    shogi.PAWN: 1,         shogi.LANCE: 3,          shogi.KNIGHT: 3,
    shogi.SILVER: 5,       shogi.GOLD: 6,            shogi.BISHOP: 8,
    shogi.ROOK: 10,        shogi.PROM_PAWN: 7,       shogi.PROM_LANCE: 7,
    shogi.PROM_KNIGHT: 7,  shogi.PROM_SILVER: 7,
    shogi.PROM_BISHOP: 12, shogi.PROM_ROOK: 13,      shogi.KING: 1000,
}

UCT_EXPLORATION = 1.41
CAPTURE_BONUS_WEIGHT = 0.1


class MCTSNode:
    def __init__(self, board, parent=None, move=None):
        self.parent = parent
        self.move = move
        self.children = []
        self.wins = 0
        self.visits = 0

        def MovePriority(m):
            target = board.piece_at(m.to_square)
            return pieceValues.get(target.piece_type, 0) if target else 0

        allMoves = list(board.legal_moves)
        if len(allMoves) > 20:
            captures = [m for m in allMoves if board.piece_at(m.to_square)]
            nonCaptures = [m for m in allMoves if not board.piece_at(m.to_square)]
            sampled = captures + random.sample(nonCaptures, max(0, 20 - len(captures)))
            self.untriedMoves = sorted(sampled, key=MovePriority)
        else:
            self.untriedMoves = sorted(allMoves, key=MovePriority)
    
    def Backpropagate(self, result, rootTurn, currentTurn):
        self.visits += 1
        self.wins += result if currentTurn == rootTurn else 1 - result

        # TEMP DEBUG: print first 20 backprop steps total
        if _BP_DEBUG["n"] < 20:
            print(f"[BP] n={_BP_DEBUG['n']:02d} currentTurn={'B' if currentTurn==shogi.BLACK else 'W'} "
                f"rootTurn={'B' if rootTurn==shogi.BLACK else 'W'} result={result:.3f}")
            _BP_DEBUG["n"] += 1

        if self.parent:
            self.parent.Backpropagate(result, rootTurn, currentTurn)

    def IsFullyExpanded(self):
        return len(self.untriedMoves) == 0

    def IsTerminal(self, board):
        return board.is_game_over()

    def UctScore(self, exploration=UCT_EXPLORATION):
        if self.visits == 0:
            return float('inf')
        exploitation = self.wins / self.visits
        explorationTerm = exploration * math.sqrt(math.log(self.parent.visits) / self.visits)
        return exploitation + explorationTerm

    def BestChild(self):
        return max(self.children, key=lambda c: c.UctScore())

    def Expand(self, board):
        move = self.untriedMoves.pop()
        board.push(move)
        child = MCTSNode(board, parent=self, move=move)
        self.children.append(child)
        return child

class MCTSAgentBase(ABC):
    """
    Abstract base class for MCTS agents.
    Subclasses must implement Rollout and Evaluate.
    MctsSearch is shared across all tiers — only the
    evaluation and rollout logic changes per tier.
    """

    @abstractmethod
    def Rollout(self, board, rootTurn=None):
        """
        Simulate from the given board state and return a score.
        Return value should be in range [0, 1]:
          1   = current player wins
          0   = current player loses
          0.5 = draw or uncertain
        """
        pass

    @abstractmethod
    def Evaluate(self, board):
        """
        Static evaluation of a board state.
        Used at rollout end for non-terminal positions.
        Return value should be normalised to [0, 1].
        """
        pass

    def _HeuristicMove(self, board):
        moves = list(board.legal_moves)
        if not moves:
            return None
        captures, weights = [], []
        for move in moves:
            target = board.piece_at(move.to_square)
            if target is not None:
                captures.append(move)
                weights.append(pieceValues.get(target.piece_type, 1))
        if captures:
            return random.choices(captures, weights=weights, k=1)[0]
        return random.choice(moves)
    
    def MctsSearch(self, board, iterations=None):
        rootTurn = board.turn
        moveNumberBefore = board.move_number
        if iterations is None:
            iterations = config["iterations"]
        root = MCTSNode(board)

        for _ in range(iterations):
            node = root
            depth = 0

            # Selection
            while node.IsFullyExpanded() and not node.IsTerminal(board):
                node = node.BestChild()
                board.push(node.move)
                depth += 1

            # Expansion
            if not node.IsTerminal(board) and not node.IsFullyExpanded():
                node = node.Expand(board)
                depth += 1

            # Rollout
            if board.is_fourfold_repetition():
                result = 0.3
            else:
                result = self.Rollout(board, rootTurn)

            # Backpropagation
            node.Backpropagate(result, rootTurn, rootTurn)

            # Undo all moves back to root
            for _ in range(depth):
                board.pop()

        if root.children:
            def ScoreChild(c):
                target = board.piece_at(c.move.to_square)
                bonus = pieceValues.get(target.piece_type, 0) * CAPTURE_BONUS_WEIGHT if target else 0
                return c.visits + bonus
            assert board.move_number == moveNumberBefore, f"Board dirty: was {moveNumberBefore}, now {board.move_number}"
            return max(root.children, key=ScoreChild).move, root
        return None, root

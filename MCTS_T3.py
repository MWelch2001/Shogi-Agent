"""
MCTS_T3.py — Tier 3 representative
-------------------------------------
Tier 3: search improvements over Tier 2.
- Rollout  : capture-biased, weighted by piece value (inherited)
- Evaluate : material score + positional gradient bonus (inherited from T2)
- Expansion: captures first via sorted untriedMoves (inherited)
- Selection: dynamic UCT — exploration constant decays with tree depth,
             broad exploration near root, exploitation deeper in tree
- Rollout depth: per-iteration deepening — depth starts at minRolloutDepth
                 and increases each iteration up to config rollout_depth,
                 analogous to iterative deepening in classical game tree search
"""

import shogi
import math
import random
from MCTS_Base import MCTSAgentBase, MCTSNode, pieceValues, config

MIN_ROLLOUT_DEPTH = 2
UCT_BASE = 1.41
UCT_DECAY = 0.5  # higher = faster decay with depth


class T3Node(MCTSNode):
    def UctScore(self, exploration=UCT_BASE, depth=0):
        if self.visits == 0:
            return float('inf')
        dynamicC = exploration / (1.0 + depth * UCT_DECAY)
        exploitation = self.wins / self.visits
        explorationTerm = dynamicC * math.sqrt(math.log(self.parent.visits) / self.visits)
        return exploitation + explorationTerm

    def BestChild(self, depth=0):
        return max(self.children, key=lambda c: c.UctScore(depth=depth))


class T3Agent(MCTSAgentBase):

    # ------------------------------------------------------------------ #
    #  Positional bonus — identical to T2, gradient tunable via config    #
    # ------------------------------------------------------------------ #
    def _PositionalBonus(self, piece, square, color):
        gradient = config.get("positional_gradient", 0)
        if piece.piece_type == shogi.KING:
            return 0
        row = square // 9
        if color == shogi.BLACK:
            depth = max(0, 6 - row) / 6
        else:
            depth = max(0, row - 2) / 6
        return pieceValues.get(piece.piece_type, 0) * depth * gradient

    def Evaluate(self, board, currentColor=None):
        if currentColor is None:
            currentColor = board.turn
        opponentColor = shogi.WHITE if currentColor == shogi.BLACK else shogi.BLACK
        currentScore = 0
        opponentScore = 0
        for sq in range(81):
            piece = board.piece_at(sq)
            if piece:
                baseValue = pieceValues.get(piece.piece_type, 0)
                positionalBonus = self._PositionalBonus(piece, sq, piece.color)
                total = baseValue + positionalBonus
                if piece.color == currentColor:
                    currentScore += total
                else:
                    opponentScore += total
        for pt, cnt in board.pieces_in_hand[currentColor].items():
            currentScore += pieceValues.get(pt, 0) * cnt
        for pt, cnt in board.pieces_in_hand[opponentColor].items():
            opponentScore += pieceValues.get(pt, 0) * cnt
        total = currentScore + opponentScore
        if total == 0:
            return 0.5
        return currentScore / total

    def Rollout(self, board, rootTurn=None, rolloutDepth=None):
        if rootTurn is None:
            rootTurn = board.turn
        if rolloutDepth is None:
            rolloutDepth = config["rollout_depth"]
        moveCount = 0
        movesMade = []
        while not board.is_game_over() and moveCount < rolloutDepth:
            move = self._HeuristicMove(board)
            if not move:
                break
            board.push(move)
            movesMade.append(move)
            moveCount += 1
        if board.is_game_over():
            result = 1 if board.turn != rootTurn else 0
        else:
            result = self.Evaluate(board, board.turn)
        for _ in movesMade:
            board.pop()
        return result

    def MctsSearch(self, board, iterations=None):
        rootTurn = board.turn
        moveNumberBefore = board.move_number
        if iterations is None:
            iterations = config["iterations"]
        maxRolloutDepth = config["rollout_depth"]

        root = T3Node(board)

        for i in range(iterations):
            # Per-iteration deepening: depth grows from MIN to max across iterations
            currentRolloutDepth = MIN_ROLLOUT_DEPTH + int(
                (maxRolloutDepth - MIN_ROLLOUT_DEPTH) * (i / max(iterations - 1, 1))
            )

            node = root
            depth = 0

            # Selection — passes tree depth for dynamic UCT
            while node.IsFullyExpanded() and not node.IsTerminal(board):
                node = node.BestChild(depth=depth)
                board.push(node.move)
                depth += 1

            # Expansion
            if not node.IsTerminal(board) and not node.IsFullyExpanded():
                move = node.untriedMoves.pop()
                board.push(move)
                child = T3Node(board, parent=node, move=move)
                node.children.append(child)
                node = child
                depth += 1

            # Rollout
            if board.is_fourfold_repetition():
                result = 0.3
            else:
                result = self.Rollout(board, board.turn, rolloutDepth=currentRolloutDepth)

            # Backprop
            node.Backpropagate(result, rootTurn, rootTurn)

            for _ in range(depth):
                board.pop()

        if root.children:
            def ScoreChild(c):
                target = board.piece_at(c.move.to_square)
                bonus = pieceValues.get(target.piece_type, 0) * 0.1 if target else 0
                return c.visits + bonus

            assert board.move_number == moveNumberBefore, \
                f"Board dirty: was {moveNumberBefore}, now {board.move_number}"
            return max(root.children, key=ScoreChild).move, root

        return None, root


Agent = T3Agent()
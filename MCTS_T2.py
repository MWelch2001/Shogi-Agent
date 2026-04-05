"""
MCTS_T2.py — Tier 2 representative
-------------------------------------
Tier 2: evaluation function improvements.
- Rollout  : capture-biased, weighted by piece value (inherited from T1)
- Evaluate : material score + positional gradient bonus
- Expansion: captures first via sorted untriedMoves (inherited)
- Selection: visit count + small capture bonus (inherited)

Positional gradient rewards pieces deep in enemy territory.
Kings are excluded from positional bonus.
Gradient strength is tunable via config.json "positional_gradient".
"""
import shogi
from MCTS_Base import MCTSAgentBase, pieceValues, config

GRADIENT = config.get("positional_gradient", 0.5)

EXCLUDED_FROM_GRADIENT = {shogi.KING}


class T2Agent(MCTSAgentBase):

    def _PositionalBonus(self, piece, square, color):
        if piece.piece_type in EXCLUDED_FROM_GRADIENT:
            return 0
        row = square // 9
        if color == shogi.BLACK:
            # Black attacks toward row 0, enemy territory is rows 0-2
            depth = max(0, 6 - row) / 6
        else:
            # White attacks toward row 8, enemy territory is rows 6-8
            depth = max(0, row - 2) / 6
        baseValue = pieceValues.get(piece.piece_type, 0)
        return baseValue * depth * GRADIENT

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

    def Rollout(self, board):
        simBoard = shogi.Board(board.sfen())
        moveCount = 0
        seenPositions = {}
        while not simBoard.is_game_over() and moveCount < config["rollout_depth"]:
            sfen = simBoard.sfen()
            seenPositions[sfen] = seenPositions.get(sfen, 0) + 1
            if seenPositions[sfen] >= 3:
                return 0.3
            move = self._HeuristicMove(simBoard)
            if not move:
                break
            simBoard.push(move)
            moveCount += 1
        if simBoard.is_game_over():
            return 1 if simBoard.turn == board.turn else 0
        return self.Evaluate(simBoard, board.turn)


Agent = T2Agent()
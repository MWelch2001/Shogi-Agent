"""
MCTS_T1.py — Tier 1 representative
-------------------------------------
Tier 1: rollout policy improvements.
- Rollout  : capture-biased, weighted by piece value
- Evaluate : binary win/loss, 0.5 for non-terminal
- Expansion: captures first via sorted untriedMoves
- Selection: visit count + small capture bonus
"""
import shogi
import random
from MCTS_Base import MCTSAgentBase, pieceValues, config


class T1Agent(MCTSAgentBase):  

    def Evaluate(self, board, currentColor=None):
        return 0.5

    def Rollout(self, board, rootTurn=None):
        if rootTurn is None:
            rootTurn = board.turn
        moveCount = 0
        movesMade = []
        while not board.is_game_over() and moveCount < config["rollout_depth"]:
            move = self._HeuristicMove(board)
            if not move:
                break
            board.push(move)
            movesMade.append(move)
            moveCount += 1
        if board.is_game_over():
            result = 1 if board.turn != rootTurn else 0
        else:
            result = self.Evaluate(board, rootTurn)
        for _ in movesMade:
            board.pop()
        return result


Agent = T1Agent()
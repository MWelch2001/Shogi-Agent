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

    def Evaluate(self, board):
        return 0.5

    def Rollout(self, board):
        simBoard = shogi.Board(board.sfen())
        moveCount = 0
        while not simBoard.is_game_over() and moveCount < config["rollout_depth"]:
            move = self._HeuristicMove(simBoard)
            if not move:
                break
            simBoard.push(move)
            moveCount += 1
        if simBoard.is_game_over():
            return 1 if simBoard.turn == board.turn else 0
        return self.Evaluate(simBoard)


Agent = T1Agent()
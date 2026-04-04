import shogi
import random
import math

# --- Piece Values ---
PIECE_VALUES = {
    shogi.PAWN: 1,
    shogi.LANCE: 3,
    shogi.KNIGHT: 3,
    shogi.SILVER: 5,
    shogi.GOLD: 6,
    shogi.BISHOP: 8,
    shogi.ROOK: 10,
    shogi.PROM_PAWN: 7,
    shogi.PROM_LANCE: 7,
    shogi.PROM_KNIGHT: 7,
    shogi.PROM_SILVER: 7,
    shogi.PROM_BISHOP: 12,
    shogi.PROM_ROOK: 13,
    shogi.KING: 1000,
}


def heuristic_move(board):
    """
    Pick a move using a capture-biased heuristic.
    If any captures are available, weight them by the value of the piece being captured.
    Otherwise fall back to a random legal move.
    """
    moves = list(board.legal_moves)
    if not moves:
        return None

    captures = []
    capture_weights = []

    for move in moves:
        target = board.piece_at(move.to_square)
        if target is not None:
            value = PIECE_VALUES.get(target.piece_type, 1)
            captures.append(move)
            capture_weights.append(value)

    if captures:
        return random.choices(captures, weights=capture_weights, k=1)[0]

    return random.choice(moves)


class MCTSNode:
    def __init__(self, board, parent=None, move=None):
        self.board = shogi.Board(board.sfen())
        self.parent = parent
        self.move = move
        self.children = []
        self.wins = 0
        self.visits = 0

        # Sort moves so captures are at the end — .pop() hits them first
        def move_priority(m):
            target = board.piece_at(m.to_square)
            return PIECE_VALUES.get(target.piece_type, 0) if target else 0

        self.untried_moves = sorted(board.legal_moves, key=move_priority)

    def is_fully_expanded(self):
        return len(self.untried_moves) == 0

    def is_terminal(self):
        return self.board.is_game_over()

    def uct_score(self, exploration=1.41):
        if self.visits == 0:
            return float('inf')
        exploitation = self.wins / self.visits
        exploration_term = exploration * math.sqrt(math.log(self.parent.visits) / self.visits)
        return exploitation + exploration_term

    def best_child(self):
        return max(self.children, key=lambda c: c.uct_score())

    def expand(self):
        move = self.untried_moves.pop()  # pops highest-value capture first
        new_board = shogi.Board(self.board.sfen())
        new_board.push(move)
        child = MCTSNode(new_board, parent=self, move=move)
        self.children.append(child)
        return child

    def rollout(self):
        """
        Simulate from this position using capture-biased heuristic moves.
        """
        board = shogi.Board(self.board.sfen())
        move_count = 0
        max_moves = 15

        while not board.is_game_over() and move_count < max_moves:
            move = heuristic_move(board)
            if not move:
                break
            board.push(move)
            move_count += 1

        if board.is_game_over():
            return 1 if board.turn == self.board.turn else 0
        return 0.5

    def backpropagate(self, result):
        self.visits += 1
        self.wins += result
        if self.parent:
            self.parent.backpropagate(1 - result)


def mcts_search(board, iterations=20):
    root = MCTSNode(board)

    for _ in range(iterations):
        node = root

        # Selection
        while node.is_fully_expanded() and not node.is_terminal():
            node = node.best_child()

        # Expansion
        if not node.is_terminal() and not node.is_fully_expanded():
            node = node.expand()

        # Simulation
        result = node.rollout()

        # Backpropagation
        node.backpropagate(result)

    if root.children:
        # Blend visit count with a small capture bonus at final selection
        def score_child(c):
            capture_bonus = 0
            target = board.piece_at(c.move.to_square)
            if target:
                capture_bonus = PIECE_VALUES.get(target.piece_type, 0) * 0.1
            return c.visits + capture_bonus

        best = max(root.children, key=score_child)
        return best.move, root

    return None, root
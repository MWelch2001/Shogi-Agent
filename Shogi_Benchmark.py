"""
Benchmark.py
-------------
Runs head-to-head matchups between registered MCTS agent variants.

HOW TO ADD A NEW VARIANT:
  1. Create your new Shogi_MCTS_vN.py file
  2. Import its mcts_search at the top of this file
  3. Add a new entry to the AGENTS dict at the bottom following the same pattern
  4. Add it to MATCHUPS as either black or white agent

Material scoring is used to decide draw games — whoever holds more piece
value at the move limit is awarded the win. This avoids all-draw results
at short move limits while keeping game runtime reasonable.
"""

import shogi
import random
import time
from datetime import datetime

# --- Import agent variants ---
from Shogi_MCTS import mcts_search as mcts_v1
#from Shogi_MCTS_v2 import mcts_search as mcts_v2
#from Shogi_MCTS_v3 import mcts_search as mcts_v3

RESULTS_FILE = "benchmark_results.txt"
MAX_MOVES = 200
ITERATIONS = 20

# --- Piece values (used for material tiebreaker) ---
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


# =============================================================
# AGENT REGISTRY
# To add a new variant: define a function that takes a board
# and returns a move, then add it to AGENTS below.
# =============================================================

def random_agent(board):
    moves = list(board.legal_moves)
    return random.choice(moves) if moves else None

def agent_v1(board):
    move, _ = mcts_v1(board, iterations=ITERATIONS)
    return move

def agent_v2(board):
    move, _ = mcts_v2(board, iterations=ITERATIONS)
    return move

def agent_v3(board):
    move, _ = mcts_v3(board, iterations=ITERATIONS)
    return move

# Add new agents here — key is the display name used in results
AGENTS = {
    "Random":              random_agent,
    "MCTS v1 (pure random)":   agent_v1,
    "MCTS v2 (heuristic rollout)": agent_v2,
    "MCTS v3 (full heuristic)":    agent_v3,
}

# =============================================================
# MATCHUPS
# Each tuple is (black_agent_name, white_agent_name).
# Names must match keys in AGENTS above.
# =============================================================

MATCHUPS = [
    ("MCTS v1 (pure random)",       "Random"),
    ("MCTS v2 (heuristic rollout)", "Random"),
    ("MCTS v3 (full heuristic)",    "Random"),
    ("MCTS v3 (full heuristic)",    "MCTS v1 (pure random)"),
    ("MCTS v3 (full heuristic)",    "MCTS v2 (heuristic rollout)"),
]


# --- Material scoring ---

def material_score(board, color):
    """Sum the piece values on the board and in hand for a given color."""
    score = 0
    for sq in range(81):
        piece = board.piece_at(sq)
        if piece and piece.color == color:
            score += PIECE_VALUES.get(piece.piece_type, 0)
    for piece_type, count in board.pieces_in_hand[color].items():
        score += PIECE_VALUES.get(piece_type, 0) * count
    return score


# --- Game runner ---

def run_game(black_agent, white_agent):
    """
    Play one game. Returns:
      result  — 'black', 'white', or 'draw' (draw only if material is exactly equal)
      moves   — number of moves played
      mat_diff — material score of black minus white at game end (positive = black ahead)
      method  — 'checkmate' or 'material'
    """
    board = shogi.Board()
    move_count = 0

    while not board.is_game_over() and move_count < MAX_MOVES:
        move = black_agent(board) if board.turn == shogi.BLACK else white_agent(board)
        if move is None:
            break
        board.push(move)
        move_count += 1

    if board.is_game_over():
        result = 'black' if board.turn == shogi.WHITE else 'white'
        method = 'checkmate'
    else:
        # Material tiebreaker
        black_mat = material_score(board, shogi.BLACK)
        white_mat = material_score(board, shogi.WHITE)
        mat_diff = black_mat - white_mat
        if mat_diff > 0:
            result = 'black'
        elif mat_diff < 0:
            result = 'white'
        else:
            result = 'draw'
        method = 'material'

    black_mat = material_score(board, shogi.BLACK)
    white_mat = material_score(board, shogi.WHITE)
    mat_diff = black_mat - white_mat

    return result, move_count, mat_diff, method


# --- Benchmark runner ---

def run_benchmark(black_name, white_name, num_games, f):
    black_agent = AGENTS[black_name]
    white_agent = AGENTS[white_name]

    wins = losses = draws = 0
    total_time = total_moves = total_mat_diff = 0
    checkmates = 0
    game_logs = []

    print(f"\n{'='*55}")
    print(f"  {black_name} (B) vs {white_name} (W)")
    print(f"  {num_games} games, max {MAX_MOVES} moves, {ITERATIONS} iterations")
    print(f"{'='*55}")

    for i in range(num_games):
        start = time.time()
        result, moves, mat_diff, method = run_game(black_agent, white_agent)
        elapsed = time.time() - start

        total_time += elapsed
        total_moves += moves
        total_mat_diff += mat_diff
        if method == 'checkmate':
            checkmates += 1

        if result == 'black':
            wins += 1
            outcome = 'WIN'
        elif result == 'white':
            losses += 1
            outcome = 'LOSS'
        else:
            draws += 1
            outcome = 'DRAW'

        mat_str = f"+{mat_diff}" if mat_diff > 0 else str(mat_diff)
        print(f"  Game {i+1:>2}: {outcome:<5}  {moves:>3} moves  mat:{mat_str:>5}  ({elapsed:.1f}s)  [{method}]")
        game_logs.append((outcome, moves, mat_diff, elapsed, method))

    win_rate = (wins / num_games) * 100
    avg_time = total_time / num_games
    avg_moves = total_moves / num_games
    avg_mat = total_mat_diff / num_games

    print(f"\n  {wins}W / {losses}L / {draws}D  |  Win rate: {win_rate:.1f}%")
    print(f"  Avg moves: {avg_moves:.1f}  Avg mat advantage: {avg_mat:+.1f}  Checkmates: {checkmates}")

    # Write to file
    f.write(f"\n  {black_name} (Black) vs {white_name} (White)\n")
    f.write("-" * 60 + "\n")
    f.write(f"  {'Game':<6} {'Result':<7} {'Moves':<7} {'Material':<11} {'Time':>6}  Method\n")
    f.write(f"  {'-'*52}\n")
    for i, (outcome, moves, mat_diff, elapsed, method) in enumerate(game_logs, 1):
        mat_str = f"+{mat_diff}" if mat_diff > 0 else str(mat_diff)
        f.write(f"  {i:<6} {outcome:<7} {moves:<7} {mat_str:<11} {elapsed:>5.1f}s  {method}\n")
    f.write(f"\n  Summary: {wins}W / {losses}L / {draws}D  |  Win rate: {win_rate:.1f}%\n")
    f.write(f"  Avg moves: {avg_moves:.1f}  Avg material advantage: {avg_mat:+.1f}  Checkmates: {checkmates}\n")

    return {
        'black': black_name,
        'white': white_name,
        'games': num_games,
        'wins': wins,
        'losses': losses,
        'draws': draws,
        'win_rate': win_rate,
        'avg_moves': avg_moves,
        'avg_mat': avg_mat,
        'avg_time': avg_time,
        'checkmates': checkmates,
    }


# --- File helpers ---

def write_header(f, num_games):
    f.write("=" * 60 + "\n")
    f.write("  SHOGI MCTS BENCHMARK RESULTS\n")
    f.write(f"  Run date  : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    f.write(f"  Games     : {num_games} per matchup\n")
    f.write(f"  Max moves : {MAX_MOVES} per game\n")
    f.write(f"  Iterations: {ITERATIONS} per move\n")
    f.write(f"  Tiebreaker: material score\n")
    f.write("=" * 60 + "\n")


def write_summary(f, results):
    f.write("\n" + "=" * 60 + "\n")
    f.write("  SUMMARY\n")
    f.write("=" * 60 + "\n")
    header = f"  {'Black agent':<30} {'vs White agent':<30} {'W':>3} {'L':>3} {'D':>3} {'Win%':>6} {'AvgMat':>8} {'AvgMoves':>9}"
    f.write(header + "\n")
    f.write(f"  {'-'*90}\n")
    for r in results:
        f.write(
            f"  {r['black']:<30} {'vs '+r['white']:<30} "
            f"{r['wins']:>3} {r['losses']:>3} {r['draws']:>3} "
            f"{r['win_rate']:>5.1f}% {r['avg_mat']:>+8.1f} {r['avg_moves']:>9.1f}\n"
        )
    f.write("=" * 60 + "\n")


# --- Main ---

if __name__ == "__main__":
    NUM_GAMES = 20  # change to 50 for final benchmark

    all_results = []

    with open(RESULTS_FILE, "w") as f:
        write_header(f, NUM_GAMES)

        for black_name, white_name in MATCHUPS:
            result = run_benchmark(black_name, white_name, NUM_GAMES, f)
            all_results.append(result)

        write_summary(f, all_results)

    # Print summary to terminal
    print(f"\n{'='*55}")
    print("  SUMMARY")
    print(f"{'='*55}")
    print(f"  {'Matchup':<45} {'Win%':>6} {'AvgMat':>8}")
    print(f"  {'-'*60}")
    for r in all_results:
        matchup = f"{r['black']} vs {r['white']}"
        print(f"  {matchup:<45} {r['win_rate']:>5.1f}% {r['avg_mat']:>+8.1f}")
    print(f"\n  Full results saved to {RESULTS_FILE}")
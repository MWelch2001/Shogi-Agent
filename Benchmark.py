"""
Benchmark.py
-------------
Runs head-to-head matchups between registered agent tiers.
All settings are read from config.json — edit that file to change
iterations, max_moves, rollout_depth, num_games, and matchups.

HOW TO ADD A NEW TIER:
  1. Create MCTS_TN.py
  2. Import its Agent below
  3. Add a wrapper function and register it in agents
  4. Add matchups to config.json
"""

import shogi
import random
import time
import json
import os
from datetime import datetime

with open("config.json") as f:
    config = json.load(f)

defaultIterations = config["iterations"]
maxMoves          = config["max_moves"]
numGames          = config["num_games"]
matchupConfigs    = config["matchups"]

from MCTS_Base import pieceValues
from MCTS_T1 import Agent as AgentT1
from MCTS_T2 import Agent as AgentT2
from MCTS_T3 import Agent as AgentT3
# from MCTS_T4 import Agent as AgentT4


# =============================================================
# AGENT REGISTRY
# Add new tiers here following the same pattern.
# Key must match the name used in config.json matchups.
# iters is passed per-matchup from config so each matchup
# can use a different iteration count.
# =============================================================

def Tier1Agent(board, iters):
    move, _ = AgentT1.MctsSearch(board, iterations=iters)
    return move

def Tier2Agent(board, iters):
    move, _ = AgentT2.MctsSearch(board, iterations=iters)
    return move

def RandomAgent(board, iters):
    moves = list(board.legal_moves)
    return random.choice(moves) if moves else None

def Tier3Agent(board, iters):
    move, _ = AgentT3.MctsSearch(board, iterations=iters)
    return move

# def Tier4Agent(board, iters):
#     move, _ = AgentT4.MctsSearch(board, iterations=iters)
#     return move

agents = {
    "Random": RandomAgent,
    "Tier 1": Tier1Agent,
    "Tier 2": Tier2Agent,
    "Tier 3": Tier3Agent,
    # "Tier 4": Tier4Agent,
}


def MaterialScore(board, color):
    score = 0
    for sq in range(81):
        piece = board.piece_at(sq)
        if piece and piece.color == color:
            score += pieceValues.get(piece.piece_type, 0)
    for pt, cnt in board.pieces_in_hand[color].items():
        score += pieceValues.get(pt, 0) * cnt
    return score


def RunGame(blackAgent, whiteAgent, blackIters, whiteIters):
    board = shogi.Board()
    moveCount = 0
    blackMoveTime = 0
    blackMoveCount = 0
    whiteMoveTime = 0
    whiteMoveCount = 0

    while not board.is_game_over() and moveCount < maxMoves:
        moveStart = time.time()
        if board.turn == shogi.BLACK:
            move = blackAgent(board, blackIters)
            blackMoveTime += time.time() - moveStart
            blackMoveCount += 1
        else:
            move = whiteAgent(board, whiteIters)
            whiteMoveTime += time.time() - moveStart
            whiteMoveCount += 1
        if move is None:
            break
        board.push(move)
        moveCount += 1
        print(f"  Move {moveCount}", flush=True)

    if board.is_game_over():
        if board.is_fourfold_repetition():
            result = 'draw'
            method = 'repetition'
        else:
            result = 'black' if board.turn == shogi.WHITE else 'white'
            method = 'checkmate'
    else:
        blackMat = MaterialScore(board, shogi.BLACK)
        whiteMat = MaterialScore(board, shogi.WHITE)
        diff = blackMat - whiteMat
        result = 'black' if diff > 0 else ('white' if diff < 0 else 'draw')
        method = 'material'

    matDiff = MaterialScore(board, shogi.BLACK) - MaterialScore(board, shogi.WHITE)
    avgBlackMoveTime = blackMoveTime / blackMoveCount if blackMoveCount else 0
    avgWhiteMoveTime = whiteMoveTime / whiteMoveCount if whiteMoveCount else 0
    return result, moveCount, matDiff, method, avgBlackMoveTime, avgWhiteMoveTime


def RunMatchup(blackAgent, whiteAgent, blackIters, whiteIters):
    wins = losses = draws = checkmates = repetitions = 0
    totalTime = totalMoves = totalMat = 0
    totalBlackMoveTime = totalWhiteMoveTime = 0
    logs = []

    for i in range(numGames):
        start = time.time()
        result, moveCount, matDiff, method, avgBMT, avgWMT = RunGame(blackAgent, whiteAgent, blackIters, whiteIters)
        elapsed = time.time() - start

        totalTime          += elapsed
        totalMoves         += moveCount
        totalMat           += matDiff
        totalBlackMoveTime += avgBMT
        totalWhiteMoveTime += avgWMT

        if method == 'checkmate':
            checkmates += 1
        elif method == 'repetition':
            repetitions += 1

        outcome = 'WIN' if result == 'black' else ('LOSS' if result == 'white' else 'DRAW')
        if outcome == 'WIN':    wins += 1
        elif outcome == 'LOSS': losses += 1
        else:                   draws += 1

        logs.append((outcome, moveCount, matDiff, elapsed, method, avgBMT, avgWMT))

    return {
        'wins': wins, 'losses': losses, 'draws': draws,
        'winRate': (wins / numGames) * 100,
        'avgMoves': totalMoves / numGames,
        'avgMat': totalMat / numGames,
        'avgTime': totalTime / numGames,
        'checkmates': checkmates,
        'repetitions': repetitions,
        'avgBlackMoveTime': totalBlackMoveTime / numGames,
        'avgWhiteMoveTime': totalWhiteMoveTime / numGames,
        'logs': logs,
    }


def LogMatchup(blackName, whiteName, iters, stats, f):
    header = f"{blackName} (B) vs {whiteName} (W)  [iterations={iters}]"
    print(f"\n{'='*60}")
    print(f"  {header}")
    print(f"  {numGames} games | maxMoves={maxMoves}")
    print(f"{'='*60}")

    for i, (outcome, moveCount, matDiff, elapsed, method, bmt, wmt) in enumerate(stats['logs'], 1):
        matStr = f"+{matDiff}" if matDiff > 0 else str(matDiff)
        print(f"  Game {i:>2}: {outcome:<5}  {moveCount:>3} moves  mat:{matStr:>5}  ({elapsed:.1f}s)  bmt:{bmt:.2f}s  wmt:{wmt:.2f}s  [{method}]")

    print(f"\n  {stats['wins']}W / {stats['losses']}L / {stats['draws']}D  |  Win rate: {stats['winRate']:.1f}%")
    print(f"  Avg moves: {stats['avgMoves']:.1f}  Avg mat: {stats['avgMat']:+.1f}  Checkmates: {stats['checkmates']}  Repetitions: {stats['repetitions']}")
    print(f"  Avg move time - Black: {stats['avgBlackMoveTime']:.2f}s  White: {stats['avgWhiteMoveTime']:.2f}s")

    f.write(f"\n  {blackName} (Black) vs {whiteName} (White)  [iterations={iters}]\n")
    f.write("-" * 60 + "\n")
    f.write(f"  {'Game':<6} {'Result':<7} {'Moves':<7} {'Material':<11} {'Time':>6}  {'BMT':>6}  {'WMT':>6}  Method\n")
    f.write(f"  {'-'*60}\n")
    for i, (outcome, moveCount, matDiff, elapsed, method, bmt, wmt) in enumerate(stats['logs'], 1):
        matStr = f"+{matDiff}" if matDiff > 0 else str(matDiff)
        f.write(f"  {i:<6} {outcome:<7} {moveCount:<7} {matStr:<11} {elapsed:>5.1f}s  {bmt:>5.2f}s  {wmt:>5.2f}s  {method}\n")
    f.write(f"\n  {stats['wins']}W / {stats['losses']}L / {stats['draws']}D  |  Win rate: {stats['winRate']:.1f}%\n")
    f.write(f"  Avg moves: {stats['avgMoves']:.1f}  Avg mat: {stats['avgMat']:+.1f}  Checkmates: {stats['checkmates']}  Repetitions: {stats['repetitions']}\n")
    f.write(f"  Avg move time - Black: {stats['avgBlackMoveTime']:.2f}s  White: {stats['avgWhiteMoveTime']:.2f}s\n")


def WriteHeader(f):
    f.write("=" * 60 + "\n")
    f.write("  SHOGI MCTS BENCHMARK RESULTS\n")
    f.write(f"  Run date     : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    f.write(f"  Games        : {numGames} per matchup\n")
    f.write(f"  Max moves    : {maxMoves}\n")
    f.write(f"  Default iters: {defaultIterations}\n")
    f.write(f"  Rollout depth: {config['rollout_depth']}\n")
    f.write(f"  Tiebreaker   : material score\n")
    f.write("=" * 60 + "\n")


def WriteSummary(f, results):
    f.write("\n" + "=" * 60 + "\n")
    f.write("  SUMMARY\n")
    f.write("=" * 60 + "\n")
    f.write(f"  {'Matchup':<35} {'Iters':>5} {'W':>3} {'L':>3} {'D':>3} {'Win%':>6} {'AvgMat':>8} {'AvgMoves':>9} {'AvgBMT':>8} {'AvgWMT':>8}\n")
    f.write(f"  {'-'*95}\n")
    for r in results:
        matchup = f"{r['black']} vs {r['white']}"
        f.write(
            f"  {matchup:<35} {r['iters']:>5} {r['wins']:>3} {r['losses']:>3} {r['draws']:>3} "
            f"{r['winRate']:>5.1f}% {r['avgMat']:>+8.1f} {r['avgMoves']:>9.1f} "
            f"{r['avgBlackMoveTime']:>7.2f}s {r['avgWhiteMoveTime']:>7.2f}s\n"
        )
    f.write("=" * 60 + "\n")


if __name__ == "__main__":
    timestamp = datetime.now().strftime('%Y-%m-%d_%H-%M-%S')
    resultsFile = f"c:\\Users\\User\\Desktop\\Diss\\Benchmark Outputs\\benchmark_{timestamp}.txt"

    allResults = []

    with open(resultsFile, "w", encoding="utf-8") as f:
        WriteHeader(f)
        for matchup in matchupConfigs:
            blackName = matchup["black"]
            whiteName = matchup["white"]
            blackIters = matchup.get("black_iterations", matchup.get("iterations", defaultIterations))
            whiteIters = matchup.get("white_iterations", matchup.get("iterations", defaultIterations))

            if blackName not in agents or whiteName not in agents:
                print(f"  WARNING: skipping '{blackName} vs {whiteName}' — agent not registered")
                continue

            stats = RunMatchup(agents[blackName], agents[whiteName], blackIters, whiteIters)
            LogMatchup(blackName, whiteName, f"B:{blackIters}/W:{whiteIters}", stats, f)
            allResults.append({'black': blackName, 'white': whiteName, 'iters': f"B:{blackIters}/W:{whiteIters}", **stats})

        WriteSummary(f, allResults)

    print(f"\n{'='*60}")
    print("  SUMMARY")
    print(f"{'='*60}")
    print(f"  {'Matchup':<35} {'Iters':>5} {'Win%':>6} {'AvgMat':>8}")
    print(f"  {'-'*55}")
    for r in allResults:
        matchup = f"{r['black']} vs {r['white']}"
        print(f"  {matchup:<35} {r['iters']:>5} {r['winRate']:>5.1f}% {r['avgMat']:>+8.1f}")
    print(f"\n  Results saved to {resultsFile}")
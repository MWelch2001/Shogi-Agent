import shogi
import random
import pygame
import sys
import threading
import json
from MCTS_T4 import Agent as AgentT4

with open("config.json") as f:
    config = json.load(f)

iterations = config["iterations"]

SQUARE_SIZE   = 80
BOARD_SIZE    = 9
WINDOW_WIDTH  = SQUARE_SIZE * BOARD_SIZE + 300
WINDOW_HEIGHT = SQUARE_SIZE * BOARD_SIZE + 100
FPS           = 60

boardColour   = (210, 180, 140)
lineColour    = (0, 0, 0)
whiteColour   = (255, 255, 255)
blackColour   = (0, 0, 0)
panelColour   = (180, 140, 100)
blackPromoted = (180, 0, 0)
whitePromoted = (0, 150, 255)

pieceNames = {
    shogi.PAWN: 'P',       shogi.LANCE: 'L',        shogi.KNIGHT: 'N',
    shogi.SILVER: 'S',     shogi.GOLD: 'G',          shogi.BISHOP: 'B',
    shogi.ROOK: 'R',       shogi.KING: 'K',
    shogi.PROM_PAWN: '+P', shogi.PROM_LANCE: '+L',   shogi.PROM_KNIGHT: '+N',
    shogi.PROM_SILVER: '+S', shogi.PROM_BISHOP: '+B', shogi.PROM_ROOK: '+R',
}

promotedTypes = {
    shogi.PROM_PAWN, shogi.PROM_LANCE, shogi.PROM_KNIGHT,
    shogi.PROM_SILVER, shogi.PROM_BISHOP, shogi.PROM_ROOK
}


def DrawBoard(screen, font, smallFont, board, lastMove=None, status=""):
    screen.fill(panelColour)

    for row in range(BOARD_SIZE):
        for col in range(BOARD_SIZE):
            x = col * SQUARE_SIZE
            y = row * SQUARE_SIZE + 50
            rect = pygame.Rect(x, y, SQUARE_SIZE, SQUARE_SIZE)
            pygame.draw.rect(screen, boardColour, rect)
            pygame.draw.rect(screen, lineColour, rect, 1)

    if lastMove:
        toSq  = lastMove.to_square
        toCol = 8 - (toSq % 9)
        toRow = toSq // 9
        highlight = pygame.Surface((SQUARE_SIZE, SQUARE_SIZE), pygame.SRCALPHA)
        highlight.fill((255, 255, 0, 100))
        screen.blit(highlight, (toCol * SQUARE_SIZE, toRow * SQUARE_SIZE + 50))

    for sq in range(81):
        piece = board.piece_at(sq)
        if piece:
            col = 8 - (sq % 9)
            row = sq // 9
            x = col * SQUARE_SIZE + SQUARE_SIZE // 2
            y = row * SQUARE_SIZE + SQUARE_SIZE // 2 + 50
            name = pieceNames.get(piece.piece_type, '?')
            isPromoted = piece.piece_type in promotedTypes

            if piece.color == shogi.BLACK:
                colour = blackPromoted if isPromoted else blackColour
                textSurf = font.render(name, True, colour)
                screen.blit(textSurf, textSurf.get_rect(center=(x, y)))
            else:
                colour = whitePromoted if isPromoted else whiteColour
                textSurf = font.render(name, True, colour)
                rotated = pygame.transform.rotate(textSurf, 180)
                screen.blit(rotated, rotated.get_rect(center=(x, y)))

    panelX = BOARD_SIZE * SQUARE_SIZE + 10
    pygame.draw.rect(screen, boardColour, (panelX, 50, 280, BOARD_SIZE * SQUARE_SIZE))

    whiteCap = board.pieces_in_hand[shogi.WHITE]
    yOffset = 80
    screen.blit(smallFont.render("Random (White) hand:", True, blackColour), (panelX + 5, yOffset))
    yOffset += 20
    capText = "  ".join([f"{pieceNames.get(pt,'?')}x{cnt}" for pt, cnt in whiteCap.items() if cnt > 0])
    screen.blit(smallFont.render(capText or "empty", True, blackColour), (panelX + 5, yOffset))

    blackCap = board.pieces_in_hand[shogi.BLACK]
    yOffset = 380
    screen.blit(smallFont.render("MCTS (Black) hand:", True, blackColour), (panelX + 5, yOffset))
    yOffset += 20
    capText = "  ".join([f"{pieceNames.get(pt,'?')}x{cnt}" for pt, cnt in blackCap.items() if cnt > 0])
    screen.blit(smallFont.render(capText or "empty", True, blackColour), (panelX + 5, yOffset))

    yOffset = 480
    screen.blit(smallFont.render(f"Iterations : {iterations}", True, blackColour), (panelX + 5, yOffset))
    yOffset += 18
    screen.blit(smallFont.render(f"Rollout dep: {config['rollout_depth']}", True, blackColour), (panelX + 5, yOffset))
    yOffset += 18
    screen.blit(smallFont.render(f"Max moves  : {config['max_moves']}", True, blackColour), (panelX + 5, yOffset))

    screen.blit(smallFont.render(status, True, whiteColour), (10, 10))
    pygame.display.flip()


def Main():
    pygame.init()
    screen    = pygame.display.set_mode((WINDOW_WIDTH, WINDOW_HEIGHT))
    pygame.display.set_caption("Shogi MCTS Agent")
    clock     = pygame.time.Clock()
    font      = pygame.font.SysFont("Arial", 22, bold=True)
    smallFont = pygame.font.SysFont("Arial", 16)

    board       = shogi.Board()
    moveCount   = 0
    lastMove    = None
    gameOver    = False
    status      = "Starting..."
    aiThinking  = False
    pendingMove = [None]

    def RunMcts():
        boardCopy = shogi.Board(board.sfen())  
        move, _ = AgentT4.MctsSearch(boardCopy, iterations=iterations)
        pendingMove[0] = move

    DrawBoard(screen, font, smallFont, board, lastMove, status)

    while True:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                sys.exit()

        if not gameOver and moveCount < config["max_moves"]:
            if board.turn == shogi.BLACK:
                if not aiThinking:
                    aiThinking     = True
                    pendingMove[0] = None
                    status = f"Move {moveCount + 1}: MCTS thinking...  (iter={iterations})"
                    threading.Thread(target=RunMcts).start()
                elif pendingMove[0] is not None:
                    move = pendingMove[0]
                    if move:
                        board.push(move)
                        lastMove  = move
                        moveCount += 1
                    aiThinking = False
            else:
                moves = list(board.legal_moves)
                move  = random.choice(moves) if moves else None
                if move:
                    board.push(move)
                    lastMove  = move
                    moveCount += 1
                status = f"Move {moveCount}: Random moved"

            if board.is_game_over():
                winner = "MCTS (Black)" if board.turn == shogi.WHITE else "Random (White)"
                status = f"Game Over - {winner} wins in {moveCount} moves"
                gameOver = True

            if moveCount >= config["max_moves"] and not gameOver:
                status   = f"Move limit reached ({config['max_moves']})"
                gameOver = True

        DrawBoard(screen, font, smallFont, board, lastMove, status)
        clock.tick(FPS)


if __name__ == "__main__":
    Main()

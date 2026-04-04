import shogi
import random
import pygame
import sys
import threading
from Shogi_MCTS import mcts_search

# --- Constants ---
SQUARE_SIZE = 80
BOARD_SIZE = 9
WINDOW_WIDTH = SQUARE_SIZE * BOARD_SIZE + 300
WINDOW_HEIGHT = SQUARE_SIZE * BOARD_SIZE + 100
FPS = 60

# Colours
BOARD_COLOUR = (210, 180, 140)
LINE_COLOUR = (0, 0, 0)
WHITE_COLOUR = (255, 255, 255)
BLACK_COLOUR = (0, 0, 0)
PANEL_COLOUR = (180, 140, 100)
BLACK_PROMOTED_COLOUR = (180, 0, 0)    # red for black promoted pieces
WHITE_PROMOTED_COLOUR = (0, 150, 255)  # blue for white promoted pieces

PIECE_NAMES = {
    shogi.PAWN: 'P', shogi.LANCE: 'L', shogi.KNIGHT: 'N',
    shogi.SILVER: 'S', shogi.GOLD: 'G', shogi.BISHOP: 'B',
    shogi.ROOK: 'R', shogi.KING: 'K',
    shogi.PROM_PAWN: '+P', shogi.PROM_LANCE: '+L', shogi.PROM_KNIGHT: '+N',
    shogi.PROM_SILVER: '+S', shogi.PROM_BISHOP: '+B', shogi.PROM_ROOK: '+R',
}


def draw_board(screen, font, small_font, board, last_move=None, status=""):
    screen.fill(PANEL_COLOUR)

    for row in range(BOARD_SIZE):
        for col in range(BOARD_SIZE):
            x = col * SQUARE_SIZE
            y = row * SQUARE_SIZE + 50
            rect = pygame.Rect(x, y, SQUARE_SIZE, SQUARE_SIZE)
            pygame.draw.rect(screen, BOARD_COLOUR, rect)
            pygame.draw.rect(screen, LINE_COLOUR, rect, 1)

    if last_move:
        to_sq = last_move.to_square
        to_col = 8 - (to_sq % 9)
        to_row = to_sq // 9
        highlight = pygame.Surface((SQUARE_SIZE, SQUARE_SIZE), pygame.SRCALPHA)
        highlight.fill((255, 255, 0, 100))
        screen.blit(highlight, (to_col * SQUARE_SIZE, to_row * SQUARE_SIZE + 50))

    for sq in range(81):
        piece = board.piece_at(sq)
        if piece:
            col = 8 - (sq % 9)
            row = sq // 9
            x = col * SQUARE_SIZE + SQUARE_SIZE // 2
            y = row * SQUARE_SIZE + SQUARE_SIZE // 2 + 50

            name = PIECE_NAMES.get(piece.piece_type, '?')
            is_promoted = piece.piece_type in [
                shogi.PROM_PAWN, shogi.PROM_LANCE, shogi.PROM_KNIGHT,
                shogi.PROM_SILVER, shogi.PROM_BISHOP, shogi.PROM_ROOK
            ]
            if piece.color == shogi.BLACK:
                colour = BLACK_PROMOTED_COLOUR if is_promoted else BLACK_COLOUR
            else:
                colour = WHITE_PROMOTED_COLOUR if is_promoted else (255, 255, 255)

            if piece.color == shogi.WHITE:
                text_surf = font.render(name, True, colour)
                rotated = pygame.transform.rotate(text_surf, 180)
                screen.blit(rotated, rotated.get_rect(center=(x, y)))
            else:
                text_surf = font.render(name, True, colour)
                screen.blit(text_surf, text_surf.get_rect(center=(x, y)))

    panel_x = BOARD_SIZE * SQUARE_SIZE + 10
    pygame.draw.rect(screen, BOARD_COLOUR, (panel_x, 50, 280, BOARD_SIZE * SQUARE_SIZE))

    black_cap = board.pieces_in_hand[shogi.BLACK]
    y_offset = 400
    screen.blit(small_font.render("MCTS (Black) hand:", True, BLACK_COLOUR), (panel_x + 5, y_offset))
    y_offset += 20
    cap_text = "  ".join([f"{PIECE_NAMES.get(pt,'?')}x{cnt}" for pt, cnt in black_cap.items() if cnt > 0])
    screen.blit(small_font.render(cap_text or "empty", True, BLACK_COLOUR), (panel_x + 5, y_offset))

    white_cap = board.pieces_in_hand[shogi.WHITE]
    y_offset = 100
    screen.blit(small_font.render("Random (White) hand:", True, BLACK_COLOUR), (panel_x + 5, y_offset))
    y_offset += 20
    cap_text = "  ".join([f"{PIECE_NAMES.get(pt,'?')}x{cnt}" for pt, cnt in white_cap.items() if cnt > 0])
    screen.blit(small_font.render(cap_text or "empty", True, BLACK_COLOUR), (panel_x + 5, y_offset))

    status_surf = small_font.render(status, True, WHITE_COLOUR)
    screen.blit(status_surf, (10, 10))

    pygame.display.flip()


def main():
    pygame.init()
    screen = pygame.display.set_mode((WINDOW_WIDTH, WINDOW_HEIGHT))
    pygame.display.set_caption("Shogi MCTS Agent")
    clock = pygame.time.Clock()
    font = pygame.font.SysFont("Arial", 22, bold=True)
    small_font = pygame.font.SysFont("Arial", 16)

    board = shogi.Board()
    move_count = 0
    last_move = None
    game_over = False
    status = "Starting..."

    # Threading state
    ai_thinking = False
    pending_move = [None]  # use list so thread can write to it

    def run_mcts():
        move, _ = mcts_search(board, iterations=50)
        pending_move[0] = move

    draw_board(screen, font, small_font, board, last_move, status)

    while True:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                sys.exit()

        if not game_over and move_count < 300:

            if board.turn == shogi.BLACK:
                if not ai_thinking:
                    # Start MCTS in background thread
                    ai_thinking = True
                    pending_move[0] = None
                    status = f"Move {move_count + 1}: MCTS thinking..."
                    t = threading.Thread(target=run_mcts)
                    t.start()

                elif pending_move[0] is not None:
                    # MCTS finished, apply move
                    move = pending_move[0]
                    if move:
                        board.push(move)
                        last_move = move
                        move_count += 1
                    ai_thinking = False

            else:
                # Random move - instant
                moves = list(board.legal_moves)
                move = random.choice(moves) if moves else None
                if move:
                    board.push(move)
                    last_move = move
                    move_count += 1
                status = f"Move {move_count}: Random moved"

            if board.is_game_over():
                winner = "MCTS (Black)" if board.turn == shogi.WHITE else "Random (White)"
                status = f"Game Over! Winner: {winner} in {move_count} moves"
                game_over = True

            if move_count >= 300 and not game_over:
                status = "Move limit reached"
                game_over = True

        draw_board(screen, font, small_font, board, last_move, status)
        clock.tick(FPS)


if __name__ == "__main__":
    main()
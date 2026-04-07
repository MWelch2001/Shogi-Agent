import argparse
import csv
import json
import re
from pathlib import Path

import shogi


# --- Move parsing ------------------------------------------------------------
# Kaggle tokens you showed are like:
#   P7g-7f, P2fx2e, B3cx7g+, P'3e, +R4a-3b
#
# Notes:
# - Leading '+' means "the moving piece is promoted" (e.g. +R). USI does NOT need that.
# - Trailing '+' means "this move promotes" and MUST be preserved in USI.

_USI_MOVE_RE = re.compile(
    r"^(?P<piece>[PLNSGBRK])?"
    r"(?P<from>[1-9][a-i])?"
    r"(?P<sep>[-x])?"
    r"(?P<to>[1-9][a-i])"
    r"(?P<prom>\+)?$"
)

_COMMENT_BLOCK_RE = re.compile(r"\{.*?\}", re.DOTALL)

# Token-level filter: keep only move-shaped tokens after light cleanup.
# Accept optional leading '+' (promoted piece indicator) and optional trailing '+' (promote on move).
_MOVE_LIKE_RE = re.compile(
    r"^(?:"
    r"\+?[PLNSGBRK][1-9][a-i][-x][1-9][a-i]\+?"   # normal moves/captures with piece letter
    r"|"
    r"\+?[PLNSGBRK]'[1-9][a-i]"                   # drops e.g. P'3e (optional leading '+', though uncommon)
    r")$"
)


def sanitize_moves(moves_str: str) -> list[str]:
    """
    Remove {...} comments / noise and keep only tokens that look like Kaggle move tokens.
    """
    if not moves_str:
        return []

    # Remove {...} comment blocks (may contain spaces/newlines)
    s = _COMMENT_BLOCK_RE.sub(" ", moves_str)

    # Normalize odd separators sometimes used in annotations
    s = s.replace("~", " ").replace("\u00a0", " ")

    raw_tokens = s.split()
    return [t.strip() for t in raw_tokens if _MOVE_LIKE_RE.match(t.strip())]


def kaggle_to_usi(tok: str) -> str:
    """
    Convert Kaggle token to USI string understood by python-shogi.

    Conversions:
      P7g-7f   -> 7g7f
      P2fx2e   -> 2f2e
      B3cx7g+  -> 3c7g+
      P'3e     -> P*3e
      +R4a-3b  -> 4a3b        (leading '+' ignored; it's just "piece is promoted")
    """
    tok = tok.strip()

    # Leading '+' means moving piece is promoted (e.g. +R). USI doesn't encode that.
    if tok.startswith("+"):
        tok = tok[1:]

    # Drops: P'3e -> P*3e (USI uses *)
    if "'" in tok:
        piece, to_sq = tok.split("'", 1)
        piece = piece.strip()
        to_sq = to_sq.strip()
        if not piece or not to_sq:
            raise ValueError(f"Bad drop token: {tok!r}")
        return f"{piece}*{to_sq}"

    m = _USI_MOVE_RE.match(tok)
    if not m:
        raise ValueError(f"Unrecognized move token: {tok!r}")

    frm = m.group("from")
    to = m.group("to")
    prom = m.group("prom") or ""

    if not frm:
        raise ValueError(f"Move missing from-square (not a drop?): {tok!r}")

    return f"{frm}{to}{prom}"


# --- Results ----------------------------------------------------------------

def parse_result(result_str: str) -> float:
    """
    Return outcome for BLACK:
      1.0 = black won
      0.0 = black lost
      0.5 = draw/unknown
    """
    s = (result_str or "").strip()
    if s == "1-0":
        return 1.0
    if s == "0-1":
        return 0.0
    if s in {"1/2-1/2", "0.5-0.5", "½-½", "draw", "DRAW"}:
        return 0.5
    return 0.5


# --- Output folder incrementer ----------------------------------------------

def next_training_dir(base_dir: Path) -> Path:
    base_dir.mkdir(parents=True, exist_ok=True)

    existing = []
    for p in base_dir.iterdir():
        if p.is_dir() and p.name.startswith("TrainingData_"):
            try:
                existing.append(int(p.name.split("_", 1)[1]))
            except Exception:
                pass

    nxt = (max(existing) + 1) if existing else 1
    out_dir = base_dir / f"TrainingData_{nxt}"
    out_dir.mkdir(parents=True, exist_ok=False)
    return out_dir


# --- Conversion -------------------------------------------------------------

def convert_csv(
    csv_path: Path,
    out_dir: Path,
    stride: int = 1,
    max_games: int | None = None,
    max_bad_tokens_per_game: int = 5,
):
    """
    Writes jsonl: one line per position.
    Each record:
      {
        "sfen": "...",
        "ply": int,
        "y": float,   # outcome from side-to-move perspective (1 win, 0 loss, 0.5 draw)
        "source": "kaggle_shogi_games",
        "game_id": "...",
      }
    """
    out_path = out_dir / "games.jsonl"
    meta_path = out_dir / "meta.json"

    rows_seen = 0
    games_converted = 0
    positions_written = 0

    rows_empty_moves = 0
    rows_no_valid_tokens = 0
    rows_discarded_too_many_bad_tokens = 0
    total_bad_tokens_skipped_during_replay = 0

    with csv_path.open("r", encoding="utf-8", newline="") as f_in, out_path.open("w", encoding="utf-8") as f_out:
        reader = csv.DictReader(f_in)
        if not reader.fieldnames:
            raise ValueError("CSV appears to have no header row.")

        required_cols = {"game_id", "moves", "result"}
        missing = required_cols - set(reader.fieldnames)
        if missing:
            raise ValueError(f"CSV missing required columns: {sorted(missing)}. Found: {reader.fieldnames}")

        for row in reader:
            rows_seen += 1
            if max_games is not None and games_converted >= max_games:
                break

            game_id = (row.get("game_id") or "").strip()
            moves_str = (row.get("moves") or "").strip()
            result_str = (row.get("result") or "").strip()

            if not moves_str:
                rows_empty_moves += 1
                continue

            tokens = sanitize_moves(moves_str)
            if not tokens:
                rows_no_valid_tokens += 1
                continue

            outcome_black = parse_result(result_str)

            board = shogi.Board()
            bad_tokens = 0
            wrote_any = False

            for ply_idx, tok in enumerate(tokens):
                # write position BEFORE making the move
                if ply_idx % stride == 0:
                    if outcome_black == 0.5:
                        y = 0.5
                    else:
                        y = outcome_black if board.turn == shogi.BLACK else (1.0 - outcome_black)

                    rec = {
                        "sfen": board.sfen(),
                        "ply": ply_idx,
                        "y": float(y),
                        "source": "kaggle_shogi_games",
                        "game_id": game_id,
                    }
                    f_out.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    positions_written += 1
                    wrote_any = True

                try:
                    usi = kaggle_to_usi(tok)
                    board.push_usi(usi)
                except Exception:
                    bad_tokens += 1
                    total_bad_tokens_skipped_during_replay += 1
                    if bad_tokens > max_bad_tokens_per_game:
                        break
                    # else: tolerate and keep going (we still get useful early-game positions)

            if not wrote_any or bad_tokens > max_bad_tokens_per_game:
                rows_discarded_too_many_bad_tokens += 1
                continue

            games_converted += 1

    meta = {
        "input_csv": str(csv_path),
        "output_jsonl": str(out_path),
        "rows_seen": rows_seen,
        "games_converted": games_converted,
        "positions_written": positions_written,
        "rows_empty_moves": rows_empty_moves,
        "rows_no_valid_move_tokens_after_sanitize": rows_no_valid_tokens,
        "rows_discarded_too_many_bad_tokens": rows_discarded_too_many_bad_tokens,
        "total_bad_tokens_skipped_during_replay": total_bad_tokens_skipped_during_replay,
        "stride": stride,
        "max_games": max_games,
        "max_bad_tokens_per_game": max_bad_tokens_per_game,
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    return out_path, meta_path


def main():
    ap = argparse.ArgumentParser(description="Convert shogi_games.csv (Kaggle) to jsonl training positions.")
    ap.add_argument("--csv", default="shogi_games.csv", help="Path to Kaggle CSV (default: shogi_games.csv)")
    ap.add_argument("--out-base", default="data", help="Base output directory (default: data/)")
    ap.add_argument("--stride", type=int, default=1, help="Write every N plies (default: 1 = every ply)")
    ap.add_argument("--max-games", type=int, default=None, help="Limit number of games converted (for quick tests)")
    ap.add_argument("--max-bad-tokens", type=int, default=5, help="Max bad tokens tolerated per game (default: 5)")
    args = ap.parse_args()

    csv_path = Path(args.csv)
    if not csv_path.exists():
        raise SystemExit(f"CSV not found: {csv_path}")

    out_dir = next_training_dir(Path(args.out_base))

    out_path, meta_path = convert_csv(
        csv_path=csv_path,
        out_dir=out_dir,
        stride=max(1, args.stride),
        max_games=args.max_games,
        max_bad_tokens_per_game=max(0, args.max_bad_tokens),
    )

    print(f"OK: wrote {out_path}")
    print(f"Meta: {meta_path}")
    print(f"Folder: {out_dir}")


if __name__ == "__main__":
    main()
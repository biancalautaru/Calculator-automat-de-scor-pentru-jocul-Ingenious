import cv2 as cv

import config
from game import FIXED_CELLS, detect_new_move, move_score, score_key, update_score
from scoreboard import recognize_scoreboard_images
from templates import load_templates
from vision import recognize_board_image

def save_move_result(path, move, points):
    lines = [f"{position} {color}" for position, color in sorted(move)]
    score_text = " ".join(f"{points[color]}{color}" for color in config.COLORS if points.get(color, 0) > 0)
    lines.append(score_text or "-")
    path.write_text("\n".join(lines) + "\n", encoding = "utf-8")

def build_scoreboard_index(scoreboards):
    index = {}
    for image_id, scores in scoreboards.items():
        key = score_key(scores)
        if key in index:
            print(f"Punctaje recunoscute duplicate: {key}")
            index[key] = None
        else:
            index[key] = image_id
    return {key: image_id for key, image_id in index.items() if image_id is not None}

def process_game(game, templates, scoreboard_index):
    input_dir = config.INPUT_DIR / "table-joc"
    output_dir = config.OUTPUT_DIR
    mapping_path = output_dir / f"{game}_mapare_table_scor.txt"

    # eliminam rezultatele vechi ale jocului procesat
    mapping_path.unlink(missing_ok = True)
    for turn in range(1, config.TURNS_PER_GAME + 1):
        (output_dir / f"{game}_{turn:02d}.txt").unlink(missing_ok = True)

    state = FIXED_CELLS.copy()
    state_turn = 0
    scores = {
        1: {color: 0 for color in config.COLORS},
        2: {color: 0 for color in config.COLORS}
    }

    mapping = [f"{game}_{turn:02d}.jpg -" for turn in range(1, config.TURNS_PER_GAME + 1)]
    saved_moves = 0

    print(f"\nJocul {game}")

    for turn in range(1, config.TURNS_PER_GAME + 1):
        name = f"{game}_{turn:02d}"
        image_path = input_dir / f"{name}.jpg"
        player = 1 if turn % 2 == 1 else 2

        print(f"Tabla de joc: {image_path.name}")

        # recunoastem starea completa a tablei
        try:
            current_state = recognize_board_image(image_path, templates)
            expected_cells = len(FIXED_CELLS) + 2 * turn
            if len(current_state) != expected_cells:
                raise ValueError(f"Au fost recunoscute {len(current_state)} celule ocupate in loc de {expected_cells}")
        except (ValueError, cv.error) as error:
            print(f"{name}: Imagine omisa | {error}")
            scores[player] = None
            continue

        # identificam mutarea doar intre doua stari consecutive
        if state_turn != turn - 1:
            print(f"{name}: Mutare omisa. starea anterioara lipseste")
            scores[player] = None
            state = current_state
            state_turn = turn
            continue

        try:
            move = detect_new_move(state, current_state)
            points = move_score(state, move)
        except ValueError as error:
            print(f"{name}: Mutare omisa | {error}")
            scores[player] = None
            state = current_state
            state_turn = turn
            continue

        state = current_state
        state_turn = turn

        # un scor cumulativ pierdut ramane necunoscut
        if scores[player] is not None:
            scores[player] = update_score(scores[player], points)

        # salvam mutarea independent de asocierea tablei de scor
        result_path = output_dir / f"{name}.txt"
        save_move_result(result_path, move, points)
        saved_moves += 1

        if scores[player] is None:
            print(f"{name}: Rezultat salvat. Scorul cumulativ al jucatorului {player} este necunoscut")
            continue

        # identificam fotografia corespunzatoare scorului cumulativ
        key = score_key(scores[player])
        scoreboard_id = scoreboard_index.get(key)

        if scoreboard_id is None:
            print(f"{name}: Rezultat salvat. Tabla de scor negasita pentru {key}")
            continue

        mapping[turn - 1] = f"{name}.jpg {scoreboard_id}.jpg"
        print(f"{name}: scor cumulativ {key} | tabla de scor {scoreboard_id}")

    mapping_text = "\n".join(mapping)
    mapping_path.write_text(mapping_text + "\n" if mapping_text else "", encoding = "utf-8")

    matched_scoreboards = sum(line.split()[1] != "-" for line in mapping)
    print(f"Jocul {game}: {saved_moves}/{config.TURNS_PER_GAME} rezultate salvate, {matched_scoreboards}/{config.TURNS_PER_GAME} asocieri")

def main():
    config.OUTPUT_DIR.mkdir(parents = True, exist_ok = True)

    templates = load_templates(config.MODEL_PATH)

    scoreboard_dir = config.INPUT_DIR / "table-scor"
    try:
        scoreboards = recognize_scoreboard_images(scoreboard_dir)
    except (ValueError, cv.error) as error:
        print(f"Tablele de scor nu pot fi procesate: {error}")
        scoreboards = {}

    scoreboard_index = build_scoreboard_index(scoreboards)
    print(f"\nTablele de scor cu punctaje unice: {len(scoreboard_index)}")
    for game in range(1, config.GAME_COUNT + 1):
        process_game(game, templates, scoreboard_index)

    print(f"\nRezultatele au fost salvate in {config.OUTPUT_DIR}")

if __name__ == '__main__':
    main()
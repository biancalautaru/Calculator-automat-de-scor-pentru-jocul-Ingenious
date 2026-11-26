from pathlib import Path
import re

import config
from vision import recognize_board_image
from game import FIXED_CELLS, move_score, apply_move, detect_new_move, update_score, score_key
from templates import load_templates
from scoreboard import recognize_scoreboard_images

DATA_DIR = config.TRAINING_DIR / "table-joc"

def read_ground_truth(path):
    lines = [line.strip() for line in path.read_text().splitlines() if line.strip()]
    if len(lines) < 3:
        raise ValueError(f"Fisier ground truth invalid: {path}")

    # extragem pozitiile si culorile segmentelor
    move = []
    for line in lines[: 2]:
        position, color = line.split()
        move.append((int(position), color))

    # extragem scorul
    score_text = lines[2]
    scores = {}
    for points, color in re.findall(r"(\d+)\s*([RGOBYP])", score_text):
        points = int(points)
        if points > 0:
            scores[color] = scores.get(color, 0) + points

    return move, scores

def read_scoreboard_mapping(game):
    path = DATA_DIR / f"{game}_mapare_table_scor.txt"
    mapping = {}
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        game_image, score_image = line.split()
        mapping[Path(game_image).stem] = Path(score_image).stem
    return mapping

def build_scoreboard_index():
    scoreboards = recognize_scoreboard_images()
    index = {score_key(scores): image_id for image_id, scores in scoreboards.items()}
    if len(index) != len(scoreboards):
        raise ValueError("Au fost recunoscute punctaje duplicate")
    return index

def find_scoreboard_id(scores, index):
    return index.get(score_key(scores))

def validate_training(scoreboard_index):
    templates = load_templates(config.MODEL_PATH)

    total = 0
    correct_gt_scores = 0
    correct_states = 0
    correct_positions = 0
    correct_pieces = 0
    correct_scores = 0
    correct_scoreboards = 0

    for game in range(1, config.TRAINING_GAME_COUNT + 1):
        print(f"Jocul {game}")
        mapping = read_scoreboard_mapping(game)
        scores = {
            1: {color: 0 for color in config.COLORS},
            2: {color: 0 for color in config.COLORS}
        }

        # starea reala, construita din ground truth
        gt_state = FIXED_CELLS.copy()

        # starea recunoscuta, construita din imagini
        visual_state = FIXED_CELLS.copy()

        for turn in range(1, config.TURNS_PER_GAME + 1):
            name = f"{game}_{turn:02d}"
            # print(f"Se proceseaza imaginea tablei {name} ...")
            img_path = DATA_DIR / f"{name}.jpg"
            gt_path = DATA_DIR / f"{name}.txt"

            gt_move, gt_score = read_ground_truth(gt_path)
            total += 1

            # test 1: scorul folosind mutarea corecta
            computed_gt_score = move_score(gt_state, gt_move)
            if computed_gt_score == gt_score:
                correct_gt_scores += 1
            else:
                print(f"{name}: eroare la calculul scorului: {computed_gt_score} != {gt_score}")

            # construim starea reala dupa mutarea curenta
            new_gt_state = apply_move(gt_state, gt_move)

            # test 2: recunoasterea imaginii
            current_visual_state = recognize_board_image(img_path, templates)
            if current_visual_state == new_gt_state:
                correct_states += 1

            # test 3: detectarea mutarii si calculul scorului
            try:
                ok = True

                predicted_move = detect_new_move(visual_state, current_visual_state)
                predicted_pos = {p for p, _ in predicted_move}
                gt_pos = {p for p, _ in gt_move}
                if predicted_pos == gt_pos:
                    correct_positions += 1
                else:
                    ok = False

                if dict(predicted_move) == dict(gt_move):
                    correct_pieces += 1
                else:
                    ok = False

                predicted_score = move_score(visual_state, predicted_move)
                if predicted_score == gt_score:
                    correct_scores += 1
                else:
                    ok = False

                if not ok:
                    print(f"{name}: detectat = {predicted_move}, asteptat = {gt_move}, scor calculat = {predicted_score}, scor asteptat = {gt_score}")

                # actualizam scorul jucatorului curent
                player = 1 if turn % 2 == 1 else 2
                scores[player] = update_score(scores[player], predicted_score)

                # identificam fotografia tablei de scor
                score_vector = score_key(scores[player])
                scoreboard_id = find_scoreboard_id(scores[player], scoreboard_index)

                # comparam cu ground truth
                expected_id = mapping[name]
                if scoreboard_id == expected_id:
                    correct_scoreboards += 1
                    status = "OK"
                else:
                    status = "GRESIT"

                print(f"{name} | Jucatorul {player} | Scor: {score_vector} | Detectat: {scoreboard_id} | Asteptat: {expected_id} | {status}")

            except ValueError as error:
                print(f"{name}: {error}")

            # actualizam starile
            gt_state = new_gt_state
            visual_state = current_visual_state

    print(f"\nImagini procesate: {total}")
    print(f"Scor corect din GT: {correct_gt_scores}/{total}")
    print(f"Stari complete corecte: {correct_states}/{total}")
    print(f"Pozitii corecte: {correct_positions}/{total}")
    print(f"Piese corecte: {correct_pieces}/{total}")
    print(f"Scoruri corecte vizual: {correct_scores}/{total}")
    print(f"Table de scor corecte: {correct_scoreboards}/{total}")

if __name__ == '__main__':
    scoreboard_index = build_scoreboard_index()
    validate_training(scoreboard_index)
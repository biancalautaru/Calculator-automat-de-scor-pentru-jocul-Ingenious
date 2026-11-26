import cv2 as cv
import numpy as np
import matplotlib.pyplot as plt

import config
from vision import is_occupied, classify_symbol, extract_board_cells, recognize_board_state
from game import CELL_ROWS
from templates import load_templates
from scoreboard import preprocess_scoreboard, find_vertical_lines, find_scoreboard_corners, warp_scoreboard, extract_scoreboard, align_scoreboard, get_score_grid, extract_score_cells, marker_strengths

def show_patch_debug(image_path, i, j):
    image = cv.imread(str(image_path))
    if image is None:
        raise FileNotFoundError(image_path)

    _, _, cells, mask = extract_board_cells(image)
    patch = cells[i][j]
    masked = cv.bitwise_and(patch, patch, mask = mask)

    cv.imshow("Patch original", cv.resize(patch, (280, 280)))
    cv.imshow("Patch cu masca", cv.resize(masked, (280, 280)))

    cv.waitKey(0)
    cv.destroyAllWindows()

def show_color_debug(image_path, i, j, s_min, v_min):
    image = cv.imread(str(image_path))

    _, _, cells, mask = extract_board_cells(image)
    patch = cells[i][j]

    hsv = cv.cvtColor(patch, cv.COLOR_BGR2HSV)
    valid = ((mask > 0) & (hsv[:, :, 1] > s_min) & (hsv[:, :, 2] > v_min))

    selected = np.zeros_like(patch)
    selected[valid] = patch[valid]

    cv.imshow("Patch original", cv.resize(patch, (280, 280)))
    cv.imshow("Pixeli selectati", cv.resize(selected, (280, 280)))

    cv.waitKey(0)
    cv.destroyAllWindows()

def print_classification_debug(image_path, templates):
    image = cv.imread(str(image_path))

    _, _, cells, mask = extract_board_cells(image)

    results = []
    for i, row in enumerate(cells):
        for j, patch in enumerate(row):
            position = CELL_ROWS[i][j]
            if not is_occupied(patch, mask):
                continue

            symbol, distance, margin = classify_symbol(patch, mask, templates)
            results.append((position, symbol, distance, margin))

    results.sort(key = lambda x : x[3] if x[3] is not None else -1)
    for position, symbol, distance, margin in results:
        if distance is None:
            print(f"Celula {position:2d} | necunoscut")
            continue

        print(f"Celula {position:2d} | {symbol} | distanta = {distance:.3f} | margin = {margin:.3f}")

    return results

def print_board_debug(image_path, templates):
    image = cv.imread(str(image_path))

    board, centers, cells, mask = extract_board_cells(image)
    state = recognize_board_state(cells, mask, templates)

    grid_image = board.copy()
    for row in centers:
        for x, y in row:
            cv.circle(grid_image, (x, y), 3, (0, 0, 255), -1)

    classified_image = board.copy()

    symbol_colors = {
        config.RED: (0, 0, 255),
        config.GREEN: (0, 255, 0),
        config.ORANGE: (0, 165, 255),
        config.BLUE: (255, 0, 0),
        config.YELLOW: (0, 255, 255),
        config.PURPLE: (255, 0, 255)
    }

    for i, row in enumerate(CELL_ROWS):
        for j, position in enumerate(row):
            if position not in state:
                continue
            symbol = state[position]
            x, y = centers[i][j]
            color = symbol_colors[symbol]
            cv.circle(classified_image, (x, y), 5, color, -1)
            cv.circle(classified_image, (x, y), 5, (0, 0, 0), 2)

    images = [image, grid_image, classified_image]
    titles = ["Imagine originala", "Centrele hexagoanelor", "Simboluri recunoscute"]
    fig, axes = plt.subplots(1, 3, figsize = (16, 7))
    for ax, img, title in zip(axes, images, titles):
        ax.imshow(cv.cvtColor(img, cv.COLOR_BGR2RGB))
        ax.set_title(title)
        ax.axis("off")

    plt.tight_layout()
    plt.show()

    return state

def scoreboard_debug(image):
    _, _, edges = preprocess_scoreboard(image)
    vertical_lines = find_vertical_lines(edges)
    box = find_scoreboard_corners(vertical_lines)
    result = image.copy()

    # desenam liniile detectate
    for x1, y1, x2, y2 in vertical_lines:
        cv.line(result, (x1, y1), (x2, y2), (0, 255, 0), 2)

    # desenam dreptunghiul estimat
    cv.polylines(result, [box.astype(np.int32)], True, (0, 0, 255), 4)

    warped = warp_scoreboard(image, box)

    cv.imshow("Edges", cv.resize(edges, None, fx=0.25, fy=0.25))
    cv.imshow("Linii detectate", cv.resize(result, None, fx=0.25, fy=0.25))
    cv.imshow("Tabla rectificata", warped)

    cv.waitKey(0)
    cv.destroyAllWindows()

    return warped

def score_grid_debug(board, x_left, y_top, x_right, y_bottom):
    result = board.copy()
    dx = (x_right - x_left) / 6
    dy = (y_bottom - y_top) / 19

    for i in range(7):
        x = round(x_left + i * dx)
        cv.line(result, (x, y_top), (x, y_bottom), (0, 255, 2), 2)

    for i in range(20):
        y = round(y_top + i * dy)
        cv.line(result, (x_left, y), (x_right, y), (0, 0, 255), 2)

    cv.imshow("Grila calculata", result)
    cv.waitKey(0)
    cv.destroyAllWindows()

def scoreboard_alignment_debug(image_path, reference_path):
    image = cv.imread(str(image_path))
    reference_image = cv.imread(str(reference_path))
    if image is None or reference_image is None:
        raise FileNotFoundError

    reference = extract_scoreboard(reference_image)
    board = extract_scoreboard(image)
    aligned = align_scoreboard(board, reference)

    xs, ys = get_score_grid(config.SCORE_GRID_BOUNDS)
    result = aligned.copy()
    for x in xs:
        cv.line(result, (x, ys[0]), (x, ys[-1]), (0, 255, 0), 2)
    for y in ys:
        cv.line(result, (xs[0], y), (xs[-1], y), (0, 0, 255), 2)

    # cv.imshow("Referinta", reference)
    # cv.imshow("Inainte de aliniere", board)
    cv.imshow("Dupa aliniere", result)

    cv.waitKey(0)
    cv.destroyAllWindows()

def scoreboard_markers_debug(image_path, reference_path):
    image = cv.imread(str(image_path))
    reference_image = cv.imread(str(reference_path))
    if image is None or reference_image is None:
        raise FileNotFoundError

    reference = extract_scoreboard(reference_image)
    board = extract_scoreboard(image)
    aligned = align_scoreboard(board, reference)
    cells = extract_score_cells(aligned)
    xs, ys = get_score_grid(config.SCORE_GRID_BOUNDS)
    result = aligned.copy()

    results = []
    for j, color in enumerate(config.COLORS):
        strengths = marker_strengths(cells, j, color)
        order = np.argsort(strengths)[::-1]
        best_row, second_row = order[:2]

        best = float(strengths[best_row])
        second = float(strengths[second_row])
        margin = best - second

        results.append((color, best, second, margin))
        cv.rectangle(result, (xs[j], ys[best_row]), (xs[j + 1], ys[best_row + 1]), (0, 255, 0), 2)

    results.sort(key = lambda x : x[3])
    for color, best, second, margin in results:
        print(f"{color} | best = {best:.2f} | second = {second:.2f} | margin = {margin:.2f}")
    print()

    cv.imshow("Markeri detectati", result)
    cv.waitKey(0)
    cv.destroyAllWindows()

if __name__ == "__main__":
    templates = load_templates(config.MODEL_PATH)

    # show_patch_debug("imagini_auxiliare/tabla_joc_1.jpg", 0, 0)

    # show_color_debug("imagini_auxiliare/piese_1.jpg", 2, 4, s_min = 55, v_min = 100)

    # print_classification_debug("antrenare/table-joc/1_20.jpg", templates)

    # print_board_debug("imagini_auxiliare/piese_1.jpg", templates)
    # print_board_debug("imagini_auxiliare/piese_2.jpg", templates)

    # image = cv.imread("imagini_auxiliare/tabla_scor_1.jpg")
    # board = scoreboard_debug(image)
    # x, y, w, h = cv.selectROI("Selecteaza doar grila", board)
    # cv.destroyWindow("Selecteaza doar grila")
    # score_grid_debug(board, x, y, x + w, y + h)
    # print("Coordonate grila:", x, y, x + w, y + h)

    # for i in range(1, 21):
    #     scoreboard_alignment_debug(f"antrenare/table-scor/00{i:02d}.jpg", "imagini_auxiliare/tabla_scor_1.jpg")

    # scoreboard_markers_debug("antrenare/table-scor/0149.jpg", "imagini_auxiliare/tabla_scor_1.jpg")
    # scoreboard_markers_debug("antrenare/table-scor/0047.jpg", "imagini_auxiliare/tabla_scor_1.jpg")
    # scoreboard_markers_debug("antrenare/table-scor/0066.jpg", "imagini_auxiliare/tabla_scor_1.jpg")
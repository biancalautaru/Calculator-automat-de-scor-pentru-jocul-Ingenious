import cv2 as cv
import numpy as np

import config
from game import CELL_ROWS, FIXED_CELLS

# extragerea si rectificarea tablei de joc
def extract_game_board(image, dim = config.BOARD_SIZE):
    b, _, r = cv.split(image)

    # evidentiem tabla prin diferenta dintre canalele B si R
    diff = b.astype(np.int16) - r.astype(np.int16)
    mask = np.uint8(diff > 5) * 255

    # umplem golurile mici si eliminam zgomotul
    kernel_close = np.ones((11, 11), np.uint8)
    mask = cv.morphologyEx(mask, cv.MORPH_CLOSE, kernel_close)
    kernel_open = np.ones((5, 5), np.uint8)
    mask = cv.morphologyEx(mask, cv.MORPH_OPEN, kernel_open)

    contours, _ = cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
    if not contours:
        raise ValueError("Conturul tablei de joc nu a fost gasit")

    # selectam cel mai mare contur si aproximam tabla printr-un poligon
    contour = max(contours, key = cv.contourArea)
    perimeter = cv.arcLength(contour, closed = True)
    approx = cv.approxPolyDP(contour, 0.02 * perimeter, closed = True)
    if len(approx) != 4:
        raise ValueError(f"Conturul tablei de joc are {len(approx)} colturi in loc de 4")

    # ordonam colturile
    points = approx.reshape(4, 2).astype(np.float32)
    sums = points.sum(axis = 1)
    differences = np.diff(points, axis = 1).ravel()
    top_left = points[np.argmin(sums)]
    top_right = points[np.argmin(differences)]
    bottom_right = points[np.argmax(sums)]
    bottom_left = points[np.argmax(differences)]

    # corectam perspectiva
    src = np.array([top_left, top_right, bottom_right, bottom_left], dtype = np.float32)
    dest = np.array([[0, 0], [dim - 1, 0], [dim - 1, dim - 1], [0, dim - 1]], dtype = np.float32)
    transform = cv.getPerspectiveTransform(src, dest)
    result = cv.warpPerspective(image, transform, (dim, dim))

    return result

# calculul centrelor hexagoanelor din zona de joc
def find_hexagon_centers(x_start = config.X_START, y_start = config.Y_START, dx = config.DX, dy = config.DY):
    centers = []
    for i in range(15):
        cell_count = 8 + min(i, 14 - i)
        y = y_start + i * dy

        row = []
        for j in range(cell_count):
            x = x_start + (j - (cell_count - 1) / 2) * dx
            row.append((round(x), round(y)))
        centers.append(row)

    # eliminam cele doua inele exterioare
    return [row[2 : -2] for row in centers[2 : -2]]

# extragerea patch-urilor si construirea mastii hexagonale
def extract_hexagon_cells(board, centers, size = config.PATCH_SIZE, radius = config.HEX_RADIUS):
    half = size // 2
    mask = np.zeros((size, size), dtype = np.uint8)

    angles = np.deg2rad(np.arange(6) * 60 - 90)
    points = []
    for angle in angles:
        px = half + radius * np.cos(angle)
        py = half + radius * np.sin(angle)
        points.append([round(px), round(py)])
    points = np.array(points, dtype = np.int32)
    cv.fillPoly(mask, [points], 255)

    h, w = board.shape[: 2]
    cells = []
    for row in centers:
        cell_row = []
        for x, y in row:
            if not (half <= x <= w - half and half <= y <= h - half):
                raise ValueError(f"Patch-ul celulei cu centrul {(x, y)} depaseste tabla")
            cell_row.append(board[y - half : y + half, x - half : x + half].copy())
        cells.append(cell_row)

    return cells, mask

# detectarea ocuparii pe baza pixelilor intunecati
def is_occupied(patch, mask):
    hsv = cv.cvtColor(patch, cv.COLOR_BGR2HSV)
    brightness = hsv[:, :, 2][mask > 0]
    dark_ratio = np.mean(brightness < config.BRIGHTNESS_THRESHOLD)
    return dark_ratio > config.OCCUPANCY_THRESHOLD

# construirea histogramei normalizate a canalului H
def extract_color_features(patch, mask, s_min = config.S_MIN, v_min = config.V_MIN, bins = config.BINS, min_pixels = config.MIN_PIXELS):
    hsv = cv.cvtColor(patch, cv.COLOR_BGR2HSV)

    # pastram pixelii din hexagon care sunt suficient de saturati si luminosi
    valid = ((mask > 0) & (hsv[:, :, 1] > s_min) & (hsv[:, :, 2] > v_min))
    if np.count_nonzero(valid) < min_pixels:
        return None

    hist, _ = np.histogram(hsv[:, :, 0][valid], bins = bins, range = (0, 180))
    hist = hist.astype(np.float32)
    hist = hist / hist.sum()

    return hist

# clasificarea prin compararea cu template-urile
def classify_symbol(patch, mask, templates):
    features = extract_color_features(patch, mask)
    if features is None:
        return config.UNKNOWN, None, None

    distances = {}
    for symbol, histograms in templates.items():
        # calculam distanta fata de fiecare template
        symbol_distances = []
        for template in histograms:
            symbol_distances.append(np.linalg.norm(np.sqrt(features) - np.sqrt(template)))
        if symbol_distances:
            distances[symbol] = min(symbol_distances)

    # selectam simbolul cu distanta cea mai mica
    sorted_distances = sorted(distances.items(), key = lambda x : x[1])
    best_symbol, best_distance = sorted_distances[0]
    second_distance = sorted_distances[1][1]
    margin = second_distance - best_distance

    return best_symbol, best_distance, margin

# recunoasterea simbolurilor din celulele ocupate
def recognize_board_state(cells, mask, templates):
    state = FIXED_CELLS.copy()
    for i, row in enumerate(cells):
        for j, patch in enumerate(row):
            position = CELL_ROWS[i][j]

            if position < 0:
                continue
            if not is_occupied(patch, mask):
                continue

            symbol, _, _ = classify_symbol(patch, mask, templates)
            if symbol not in config.COLORS:
                raise ValueError(f"Simbolul din celula {position} nu este recunoscut")

            state[position] = symbol
    return state

# extragerea tablei, centrelor si patch-urilor
def extract_board_cells(image):
    board = extract_game_board(image)
    centers = find_hexagon_centers()
    cells, mask = extract_hexagon_cells(board, centers)
    return board, centers, cells, mask

# recunoasterea starii tablei dintr-un fisier imagine
def recognize_board_image(image_path, templates):
    image = cv.imread(str(image_path))
    if image is None:
        raise ValueError(f"Imaginea nu poate fi citita: {image_path}")

    _, _, cells, mask = extract_board_cells(image)
    return recognize_board_state(cells, mask, templates)
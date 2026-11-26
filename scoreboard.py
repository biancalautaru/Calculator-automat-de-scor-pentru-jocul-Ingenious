from pathlib import Path
import cv2 as cv
import numpy as np

import config

# pregatirea imaginii pentru detectarea liniilor
def preprocess_scoreboard(image):
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
    blurred = cv.GaussianBlur(gray, (7, 7), 0)
    edges = cv.Canny(blurred, *config.SCORE_CANNY)
    return gray, blurred, edges

# detectarea segmentelor aproape verticale
def find_vertical_lines(edges):
    lines = cv.HoughLinesP(edges, rho = 1, theta = np.pi / 180, threshold = config.SCORE_HOUGH_THRESHOLD, minLineLength = int(edges.shape[0] * config.SCORE_MIN_LINE_RATIO), maxLineGap = int(edges.shape[0] * config.SCORE_MAX_GAP_RATIO))
    if lines is None:
        raise ValueError("Nu s-au detectat linii pe tabla de scor")

    vertical_lines = []
    for x1, y1, x2, y2 in lines.reshape(-1, 4):
        dx = abs(x2 - x1)
        dy = abs(y2 - y1)
        if dy > 0 and dx < 0.1 * dy:
            vertical_lines.append((x1, y1, x2, y2))
    if len(vertical_lines) < 2:
        raise ValueError("Nu s-au detectat suficiente linii verticale")

    return vertical_lines

# estimarea dreptunghiului care incadreaza tabla de scor
def find_scoreboard_corners(vertical_lines):
    points = np.array(vertical_lines, dtype = np.float32).reshape(-1, 2)
    center, (width, height), angle = cv.minAreaRect(points)

    # extindem dreptunghiul pentru a include marginile tablei
    if width < height:
        width *= config.SCORE_WIDTH_EXPAND
        height *= config.SCORE_HEIGHT_EXPAND
    else:
        width *= config.SCORE_HEIGHT_EXPAND
        height *= config.SCORE_WIDTH_EXPAND

    rect = (center, (width, height), angle)
    return cv.boxPoints(rect).astype(np.float32)

def order_points(points):
    points = np.asarray(points, dtype = np.float32)
    s = points.sum(axis = 1)
    diff = np.diff(points, axis = 1).ravel()

    top_left = points[np.argmin(s)]
    bottom_right = points[np.argmax(s)]
    top_right = points[np.argmin(diff)]
    bottom_left = points[np.argmax(diff)]

    return np.array([top_left, top_right, bottom_right, bottom_left], dtype = np.float32)

def warp_scoreboard(image, corners):
    corners = order_points(corners)
    width, height = config.SCOREBOARD_SIZE
    dest = np.array([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]], dtype = np.float32)
    transform = cv.getPerspectiveTransform(corners, dest)
    return cv.warpPerspective(image, transform, config.SCOREBOARD_SIZE)

# extragerea si rectificarea tablei de scor
def extract_scoreboard(image):
    _, _, edges = preprocess_scoreboard(image)
    vertical_lines = find_vertical_lines(edges)
    corners = find_scoreboard_corners(vertical_lines)
    return warp_scoreboard(image, corners)

# alinierea afina la tabla de referinta folosind ecc
def align_scoreboard(board, reference):
    ref_proc = cv.cvtColor(reference, cv.COLOR_BGR2GRAY)
    ref_proc = cv.GaussianBlur(ref_proc, (5, 5), 0)
    ref_proc = ref_proc.astype(np.float32) / 255.0

    board_proc = cv.cvtColor(board, cv.COLOR_BGR2GRAY)
    board_proc = cv.GaussianBlur(board_proc, (5, 5), 0)
    board_proc = board_proc.astype(np.float32) / 255.0

    transform = np.eye(2, 3, dtype = np.float32)
    criteria = (cv.TERM_CRITERIA_EPS | cv.TERM_CRITERIA_COUNT, config.SCORE_ECC_ITERATIONS, config.SCORE_ECC_EPS)

    # restrangem zona folosita pentru estimarea alinierii
    mask = np.zeros(ref_proc.shape, dtype = np.uint8)
    x1, y1, x2, y2 = config.SCORE_GRID_BOUNDS
    mask[y1 : y2, x1 : x2] = 255

    _, transform = cv.findTransformECC(ref_proc, board_proc, transform, cv.MOTION_AFFINE, criteria, inputMask = mask)
    h, w = reference.shape[: 2]
    return cv.warpAffine(board, transform, (w, h), flags = cv.INTER_LINEAR | cv.WARP_INVERSE_MAP)

# calculul coordonatelor liniilor grilei
def get_score_grid(bounds):
    x_left, y_top, x_right, y_bottom = bounds

    dx = (x_right - x_left) / config.SCORE_COLS
    dy = (y_bottom - y_top) / config.SCORE_ROWS

    xs = [round(x_left + i * dx) for i in range(config.SCORE_COLS + 1)]
    ys = [round(y_top + i * dy) for i in range(config.SCORE_ROWS + 1)]

    return xs, ys

# extragerea celulelor fara marginile grilei
def extract_score_cells(board):
    xs, ys = get_score_grid(config.SCORE_GRID_BOUNDS)
    margin = config.SCORE_CELL_MARGIN
    cells = []
    for i in range(config.SCORE_ROWS):
        row = []
        for j in range(config.SCORE_COLS):
            patch = board[ys[i] + margin : ys[i + 1] - margin, xs[j] + margin : xs[j + 1] - margin].copy()
            row.append(patch)
        cells.append(row)
    return cells

# culoarea medie bgr din centrul celulei
def marker_features(patch):
    h, w = patch.shape[: 2]
    center = patch[h // 4 : 3 * h // 4, w // 4 : 3 * w // 4]
    return np.mean(center, axis = (0, 1))

# evidentierea markerului mov
def purple_strength(patch):
    h, w = patch.shape[: 2]
    center = patch[h // 4 : 3 * h // 4, w // 4 : 3 * w // 4]

    b, g, r = cv.split(center.astype(np.float32))
    strength = np.minimum(b - g, r - g)

    return np.mean(np.maximum(strength, 0))

# evidentierea markerului verde
def green_strength(patch):
    h, w = patch.shape[: 2]
    center = patch[h // 4 : 3 * h // 4, w // 4 : 3 * w // 4]

    b, g, r = cv.split(center.astype(np.float32))
    strength = np.minimum(g - b, g - r)

    return np.mean(np.maximum(strength, 0))

# evaluarea celulelor unei coloane pentru localizarea markerului
def marker_strengths(cells, j, color):
    if color == config.PURPLE:
        return np.array([purple_strength(cells[i][j]) for i in range(config.SCORE_ROWS)])
    elif color == config.GREEN:
        return np.array([green_strength(cells[i][j]) for i in range(config.SCORE_ROWS)])
    features = np.array([marker_features(cells[i][j]) for i in range(config.SCORE_ROWS)])
    background = np.median(features, axis = 0)
    return np.linalg.norm(features - background, axis = 1)

# identificarea punctajelor dintr-o tabla aliniata
def recognize_scoreboard(board):
    cells = extract_score_cells(board)
    scores = {}
    for j, color in enumerate(config.COLORS):
        strengths = marker_strengths(cells, j, color)
        marker_row = int(np.argmax(strengths))
        scores[color] = config.SCORE_ROWS - marker_row - 1
    return scores

# procesarea fotografiilor candidate ale tablelor de scor
def recognize_scoreboard_images(folder = None):
    folder = Path(config.SCOREBOARD_DIR if folder is None else folder)
    reference_image = cv.imread(str(config.SCOREBOARD_REFERENCE))
    if reference_image is None:
        raise ValueError(f"Imaginea de referinta nu poate fi citita: {config.SCOREBOARD_REFERENCE}")

    reference = extract_scoreboard(reference_image)

    paths = sorted(folder.glob("*.jpg"))
    if not paths:
        raise ValueError(f"Nu exista imagini .jpg in {folder}")

    results = {}
    for i, path in enumerate(paths, 1):
        print(f"Se proceseaza imaginea tablei de scor {i}/{len(paths)} ...")

        try:
            image = cv.imread(str(path))
            if image is None:
                raise ValueError(f"Imaginea nu poate fi citita: {path.name}")

            board = extract_scoreboard(image)
            aligned = align_scoreboard(board, reference)
            results[path.stem] = recognize_scoreboard(aligned)
        except (ValueError, cv.error) as error:
            print(f"Imagine omisa: {path.name} | {error}")

    return results
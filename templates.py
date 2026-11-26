import cv2 as cv
import numpy as np

import config
from game import FIXED_SYMBOLS
from vision import extract_board_cells, extract_color_features

# exemplele selectate din imaginile auxiliare
REFERENCE_SYMBOLS = {
    config.AUXILIARY_DIR / "tabla_joc_1.jpg": {},
    config.AUXILIARY_DIR / "piese_1.jpg": {
        (0, 2): config.RED,
        (0, 3): config.GREEN,
        (2, 0): config.RED,
        (2, 1): config.RED,
        (2, 3): config.RED,
        (2, 4): config.BLUE,
        (2, 6): config.RED,
        (2, 7): config.YELLOW,
        (4, 5): config.PURPLE,
        (4, 6): config.GREEN,
        (5, 2): config.RED,
        (5, 3): config.ORANGE,
        (6, 6): config.PURPLE,
        (6, 7): config.PURPLE,
        (7, 3): config.RED,
        (7, 4): config.PURPLE,
        (8, 0): config.YELLOW,
        (8, 1): config.PURPLE,
        (8, 6): config.PURPLE,
        (8, 7): config.BLUE,
        (10, 2): config.PURPLE,
        (10, 3): config.ORANGE
    },
    config.AUXILIARY_DIR / "piese_2.jpg": {
        (0, 2): config.ORANGE,
        (0, 3): config.ORANGE,
        (2, 0): config.ORANGE,
        (2, 1): config.BLUE,
        (2, 3): config.ORANGE,
        (2, 4): config.GREEN,
        (2, 6): config.ORANGE,
        (2, 7): config.YELLOW,
        (4, 0): config.YELLOW,
        (4, 1): config.BLUE,
        (4, 3): config.YELLOW,
        (4, 4): config.GREEN,
        (4, 6): config.YELLOW,
        (4, 7): config.YELLOW,
        (7, 0): config.GREEN,
        (7, 1): config.GREEN,
        (7, 3): config.GREEN,
        (7, 4): config.BLUE,
        (7, 6): config.BLUE,
        (7, 7): config.BLUE
    }
}

# construim histogramele exemplelor de referinta
def build_templates(reference_symbols):
    templates = {color: [] for color in config.COLORS}

    for image_path, pieces in reference_symbols.items():
        image = cv.imread(str(image_path))
        if image is None:
            raise ValueError(f"Imaginea nu poate fi citita: {image_path}")

        _, _, cells, mask = extract_board_cells(image)

        symbols = FIXED_SYMBOLS | pieces
        for (i, j), color in symbols.items():
            hist = extract_color_features(cells[i][j], mask)
            if hist is None:
                raise ValueError(f"Nu se pot extrage caracteristici din {image_path}, celula ({i}, {j})")
            templates[color].append(hist)

    return templates

def save_templates(templates, path):
    arrays = {color: np.stack(templates[color]) for color in config.COLORS}
    np.savez_compressed(path, **arrays)

def load_templates(path):
    with np.load(path) as data:
        templates = {color: data[color] for color in config.COLORS}

    if any(len(histograms) == 0 for histograms in templates.values()):
        raise ValueError(f"Modelul nu contine exemple pentru fiecare culoare")

    return templates

if __name__ == "__main__":
    templates = build_templates(REFERENCE_SYMBOLS)
    save_templates(templates, config.MODEL_PATH)
    for color in config.COLORS:
        print(f"{color}: {len(templates[color])} exemple")
    print(f"Template-urile au fost salvate in {config.MODEL_PATH}")
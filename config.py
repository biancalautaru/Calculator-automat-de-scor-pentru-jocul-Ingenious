from pathlib import Path

# caile sunt raportate la directorul proiectului
BASE_DIR = Path(__file__).resolve().parent

# datele de intrare si rezultatele
INPUT_DIR = BASE_DIR / "evaluare" / "fake_test"
OUTPUT_DIR = BASE_DIR / "rezultate"
GAME_COUNT = 1
TURNS_PER_GAME = 20

# modelul si imaginile auxiliare
MODEL_PATH = BASE_DIR / "hsv_templates.npz"
AUXILIARY_DIR = BASE_DIR / "imagini_auxiliare"
SCOREBOARD_REFERENCE = AUXILIARY_DIR / "tabla_scor_1.jpg"

# datele pentru validare
TRAINING_DIR = BASE_DIR / "antrenare"
TRAINING_GAME_COUNT = 5
SCOREBOARD_DIR = TRAINING_DIR / "table-scor"

# codurile culorilor in ordinea de pe tabla de scor
RED = 'R'
GREEN = 'G'
ORANGE = 'O'
BLUE = 'B'
YELLOW = 'Y'
PURPLE = 'P'
COLORS = (RED, GREEN, ORANGE, BLUE, YELLOW, PURPLE)

# starea necunoscuta a unei celule din tabla de joc
UNKNOWN = '?'

# dimensiunea tablei de joc dupa rectificare
BOARD_SIZE = 900

# pozitionarea centrelor hexagoanelor
X_START = 450
Y_START = 160
DX = 47.8
DY = 41.2

# decupajele celulelor si masca hexagonala
PATCH_SIZE = 56
HEX_RADIUS = 24

# selectia pixelilor si histogramele HSV
S_MIN = 55
V_MIN = 100
BINS = 18
MIN_PIXELS = 100

# detectarea celulelor ocupate pe tabla de joc
BRIGHTNESS_THRESHOLD = 120
OCCUPANCY_THRESHOLD = 0.3

# dimensiunile tablei de scor
SCOREBOARD_SIZE = (360, 900)

# limitele si configuratia grilei de scor
SCORE_GRID_BOUNDS = (55, 26, 328, 829)
SCORE_ROWS = 19
SCORE_COLS = 6
SCORE_CELL_MARGIN = 3

# detectarea liniilor tablei de scor
SCORE_CANNY = (80, 200)
SCORE_HOUGH_THRESHOLD = 140
SCORE_MIN_LINE_RATIO = 0.3
SCORE_MAX_GAP_RATIO = 0.1

# extinderea dreptunghiului estimat
SCORE_WIDTH_EXPAND = 1.22
SCORE_HEIGHT_EXPAND = 1.06

# alinierea afina prin ecc
SCORE_ECC_ITERATIONS = 200
SCORE_ECC_EPS = 1e-6
import config

# numerotarea celulelor ca in pdf
CELL_ROWS = [
    [-1, 1, 2, 3, 4, -2],
    [5, 6, 7, 8, 9, 10, 11],
    [12, 13, 14, 15, 16, 17, 18, 19],
    [20, 21, 22, 23, 24, 25, 26, 27, 28],
    [29, 30, 31, 32, 33, 34, 35, 36, 37, 38],
    [-3, 39, 40, 41, 42, 43, 44, 45, 46, 47, -4],
    [48, 49, 50, 51, 52, 53, 54, 55, 56, 57],
    [58, 59, 60, 61, 62, 63, 64, 65, 66],
    [67, 68, 69, 70, 71, 72, 73, 74],
    [75, 76, 77, 78, 79, 80, 81],
    [-5, 82, 83, 84, 85, -6]
]

# culorile simbolurilor imprimate, dupa identificator
FIXED_CELLS = {
    -1: config.RED,
    -2: config.GREEN,
    -3: config.PURPLE,
    -4: config.BLUE,
    -5: config.YELLOW,
    -6: config.ORANGE
}

# culorile simbolurilor imprimate, dupa indici
FIXED_SYMBOLS = {
    (0, 0): config.RED,
    (0, 5): config.GREEN,
    (5, 0): config.PURPLE,
    (5, 10): config.BLUE,
    (10, 0): config.YELLOW,
    (10, 5): config.ORANGE
}

def get_cell(row, j):
    if row is None or not (0 <= j < len(row)):
        return None
    return row[j]

# identifica un vecin de pe randul de sus sau de jos
def get_adjacent_cell(other_row, j, current_length, right = False):
    if other_row is None:
        return None

    if len(other_row) < current_length:
        if right:
            index = j
        else:
            index = j - 1
    else:
        if right:
            index = j + 1
        else:
            index = j

    return get_cell(other_row, index)

# vecinii sunt pastrati in aceeasi ordine pentru toate celulele
NEIGHBORS = {}
for i, row in enumerate(CELL_ROWS):
    upper_row = CELL_ROWS[i - 1] if i > 0 else None
    lower_row = CELL_ROWS[i + 1] if i < len(CELL_ROWS) - 1 else None
    for j, position in enumerate(row):
        NEIGHBORS[position] = (
            get_cell(row, j - 1), # stanga
            get_cell(row, j + 1), # dreapta
            get_adjacent_cell(upper_row, j, len(row)), # stanga sus
            get_adjacent_cell(upper_row, j, len(row), right = True), # dreapta sus
            get_adjacent_cell(lower_row, j, len(row)), # stanga jos
            get_adjacent_cell(lower_row, j, len(row), right = True), # dreapta jos
        )

# numara simbolurile consecutive de aceeasi culoare pe o directie
def count_direction(board_state, position, color, direction):
    neighbor = NEIGHBORS[position][direction]
    count = 0
    while neighbor is not None:
        if board_state.get(neighbor) != color:
            break
        count += 1
        neighbor = NEIGHBORS[neighbor][direction]
    return count

# calculeaza punctele unui segment
def segment_score(board_state, position, color):
    return sum(count_direction(board_state, position, color, direction) for direction in range(6))

# calculeaza punctele folosind tabla de dinaintea mutarii
def move_score(board_state, move):
    if len(move) != 2:
        raise ValueError("Mutarea trebuie sa contina doua segmente")

    positions = []
    for position, color in move:
        if not 1 <= position <= 85:
            raise ValueError(f"Pozitie invalida: {position}")

        if color not in config.COLORS:
            raise ValueError(f"Culoare invalida: {color}")

        if position in board_state:
            raise ValueError(f"Celula {position} este deja ocupata")

        positions.append(position)

    if positions[0] == positions[1]:
        raise ValueError("Ambele segmente ocupa aceeasi celula")

    if positions[1] not in NEIGHBORS[positions[0]]:
        raise ValueError("Segmentele nu sunt adiacente")

    scores = {}
    for position, color in move:
        points = segment_score(board_state, position, color)
        scores[color] = scores.get(color, 0) + points

    return {color: points for color, points in scores.items() if points > 0}

# construieste o stare noua dupa plasarea piesei
def apply_move(board_state, move):
    new_state = board_state.copy()
    for position, color in move:
        new_state[position] = color
    return new_state

# identifica piesa adaugata intre doua stari consecutive
def detect_new_move(previous_state, current_state):
    for position, color in previous_state.items():
        if current_state.get(position) != color:
            raise ValueError(f"Celula {position} s-a modificat")

    move = [(position, color) for position, color in current_state.items() if position not in previous_state]
    if len(move) != 2:
        raise ValueError(f"{len(move)} segmente noi detectate in loc de 2")

    return sorted(move)

# actualizeaza scorurile cumulative ale unui jucator
def update_score(total_score, move_points):
    new_score = total_score.copy()
    for color, points in move_points.items():
        new_score[color] += points
    return new_score

# reprezinta scorurile in ordinea culorilor de pe tabla de scor
def score_key(scores):
    return tuple(scores[color] for color in config.COLORS)
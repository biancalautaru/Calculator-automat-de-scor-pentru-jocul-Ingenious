# Calculator automat de scor pentru jocul Ingenious

Versiune Python necesară: 3.9+.
Proiectul a fost testat cu Python 3.14.7.
Biblioteci necesare: **NumPy** și **OpenCV**. Instalare:
```bash
python -m pip install numpy opencv-python
```
Pentru rularea *opțională* a `debug.py`, instalați și **Matplotlib**:
```bash
python -m pip install matplotlib
```

Înainte de rulare:
- Fișierul `hsv_templates.npz` trebuie să fie lângă fișierele `.py`.
- Imaginea de referință trebuie să fie în `imagini_auxiliare/tabla_scor_1.jpg`.
- Directorul `testare/` trebuie să conțină subdirectoarele `table-joc` și `table-scor`.

În `config.py`, configurați pentru testare astfel:
```python
INPUT_DIR = BASE_DIR / "testare"
GAME_COUNT = 5
```

Rulați din directorul proiectului (realizează toate task-urile):
```bash
python main.py
```

Rezultatele vor fi salvate în `rezultate/`.

Opțional, pentru regenerarea modelului, rulați:
```bash
python templates.py
```
Sunt necesare imaginile `tabla_joc_1.jpg`, `piese_1.jpg` și `piese_2.jpg` în directorul `imagini_auxiliare/`.
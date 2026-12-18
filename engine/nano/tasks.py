"""Small set of new tasks with automatically checked answers, to compare Qwen4 and Mistral 5 Nano on real work
(reasoning, arithmetic, code). The expected answers are computed here, the code answers run against hidden tests."""
import datetime, itertools, re, subprocess, sys, tempfile, os

FORMAT = "\n\nAlla fine scrivi l'ultima riga esattamente così: RISPOSTA: <solo il valore>"
CODE = "\n\nRispondi con un solo blocco ```python contenente la funzione (nessun esempio d'uso)."


def _count_paths():
    # lattice paths from (0,0) to (6,4) with steps R/U that never pass through (3,2)
    from math import comb
    return comb(10, 4) - comb(5, 2) * comb(5, 2)


def _digits():
    return sum(1 for n in range(1, 2001) if sum(map(int, str(n))) % 7 == 0)


def _perm_count():
    return sum(1 for p in itertools.permutations(range(1, 7)) if all(abs(p[i] - p[i + 1]) != 1 for i in range(5)))


TASKS = [
    dict(id="soldi", kind="num", q="Una libreria vende un libro a 18,40 euro. Con la tessera si ha il 15% di sconto, "
         "poi sul prezzo scontato si applica un buono da 2,50 euro. Luca compra 3 libri, usa la tessera su tutti e un solo "
         "buono in tutto. Quanto paga in euro?" + FORMAT, a=round(3 * 18.40 * 0.85 - 2.50, 2)),
    dict(id="modpow", kind="num", q="Quanto vale 7^123 modulo 1000?" + FORMAT, a=pow(7, 123, 1000)),
    dict(id="giorno", kind="text", q="Che giorno della settimana sarà il 14 marzo 2031? Rispondi con il nome del giorno in "
         "italiano." + FORMAT, a=["lunedì", "martedì", "mercoledì", "giovedì", "venerdì", "sabato", "domenica"][
             datetime.date(2031, 3, 14).weekday()]),
    dict(id="cammini", kind="num", q="Su una griglia si va dal punto (0,0) al punto (6,4) con passi di una unità solo verso "
         "destra o verso l'alto. Quanti percorsi NON passano per il punto (3,2)?" + FORMAT, a=_count_paths()),
    dict(id="cifre", kind="num", q="Quanti numeri interi da 1 a 2000 (inclusi) hanno la somma delle cifre divisibile per 7?"
         + FORMAT, a=_digits()),
    dict(id="permutazioni", kind="num", q="Quante permutazioni dei numeri 1,2,3,4,5,6 non hanno mai due numeri consecutivi "
         "(come 3 e 4, in qualunque ordine) uno accanto all'altro?" + FORMAT, a=_perm_count()),
    dict(id="logica", kind="text", q="Anna, Bruno e Carla hanno ciascuno un animale diverso tra cane, gatto e pesce. Chi ha "
         "il cane non è Bruno. Carla non ha il pesce. Anna è allergica ai pesci e non ne tiene. "
         "Chi ha il pesce? Rispondi con il nome." + FORMAT, a="Bruno"),
    dict(id="intervalli", kind="code", q="Scrivi in Python una funzione merge(intervals) che riceve una lista di coppie "
         "[inizio, fine] con inizio <= fine, non ordinata, e restituisce la lista degli intervalli uniti, ordinata per inizio. "
         "Due intervalli che si toccano (fine di uno uguale all'inizio dell'altro) vanno uniti." + CODE,
         tests="assert merge([]) == []\nassert merge([[1,3],[2,6],[8,10],[15,18]]) == [[1,6],[8,10],[15,18]]\n"
               "assert merge([[1,4],[4,5]]) == [[1,5]]\nassert merge([[5,7],[1,2],[2,3],[6,6]]) == [[1,3],[5,7]]\n"
               "assert merge([[1,10],[2,3],[4,5]]) == [[1,10]]\n"),
    dict(id="romani", kind="code", q="Scrivi in Python una funzione to_int(s) che converte un numero romano valido (da I a "
         "MMMCMXCIX) nel suo valore intero." + CODE,
         tests="assert to_int('III') == 3\nassert to_int('LVIII') == 58\nassert to_int('MCMXCIV') == 1994\n"
               "assert to_int('MMMCMXCIX') == 3999\nassert to_int('XLIV') == 44\nassert to_int('CDXC') == 490\n"),
    dict(id="parentesi", kind="code", q="Scrivi in Python una funzione longest_valid(s) che, data una stringa di soli "
         "caratteri '(' e ')', restituisce la lunghezza della più lunga sottostringa contigua di parentesi bilanciate." + CODE,
         tests="assert longest_valid('') == 0\nassert longest_valid('(()') == 2\nassert longest_valid(')()())') == 4\n"
               "assert longest_valid('()(()') == 2\nassert longest_valid('()(())') == 6\nassert longest_valid('))((') == 0\n"),
]


def strip_reasoning(text):
    return re.sub(r"\[THINK\].*?\[/THINK\]|<think>.*?</think>", "", text, flags=re.S)


def check(task, text):
    """(ok, what was extracted)."""
    text = strip_reasoning(text)
    if task["kind"] == "code":
        m = re.findall(r"```(?:python)?\s*\n(.*?)```", text, re.S)
        if not m:
            return False, "nessun blocco di codice"
        src = m[-1] + "\n\n" + task["tests"] + "print('TEST OK')\n"
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as f:
            f.write(src)
        try:
            r = subprocess.run([sys.executable, "-I", f.name], capture_output=True, text=True, timeout=20)
            ok = "TEST OK" in r.stdout
            return ok, "test superati" if ok else (r.stderr.strip().splitlines() or ["?"])[-1][:120]
        except subprocess.TimeoutExpired:
            return False, "timeout"
        finally:
            os.unlink(f.name)
    m = re.findall(r"RISPOSTA:\s*\**\s*(.+)", text)
    if not m:
        return False, "nessuna riga RISPOSTA"
    got = m[-1].strip().strip("*").strip()
    if task["kind"] == "num":
        n = re.findall(r"-?\d+(?:[.,]\d+)?", got.replace(".", "").replace(",", ".") if re.search(r"\d\.\d{3}", got) else got.replace(",", "."))
        if not n:
            return False, got[:40]
        try:
            return abs(float(n[0]) - float(task["a"])) < 0.006, got[:40]
        except ValueError:
            return False, got[:40]
    return task["a"].lower() in got.lower(), got[:40]


if __name__ == "__main__":
    for t in TASKS:
        print(t["id"], t.get("a", "(test)"))


# ---------------------------------------------------------------- harder set (Qwen4 got the first one all right)

def _digitsum27():
    # integers 1..999999 with digit sum 27 (six digits with leading zeros)
    from functools import lru_cache
    @lru_cache(None)
    def f(n, s):
        return (1 if s == 0 else 0) if n == 0 else sum(f(n - 1, s - d) for d in range(10) if d <= s)
    return f(6, 27)


def _tiling(cols):
    # domino tilings of a 3 x cols board, by brute force over column profiles
    from functools import lru_cache
    @lru_cache(None)
    def go(c, mask):
        if c == cols:
            return 1 if mask == 0 else 0
        def fill(r, cur, nxt):
            if r == 3:
                return go(c + 1, nxt)
            if cur >> r & 1:
                return fill(r + 1, cur, nxt)
            t = fill(r + 1, cur | 1 << r, nxt | 1 << r) if c + 1 < cols else 0       # horizontal
            if r + 1 < 3 and not cur >> (r + 1) & 1:
                t += fill(r + 2, cur | 3 << r, nxt)                                 # vertical
            return t
        return fill(0, mask, 0)
    return go(0, 0)


def _pattern_wait(p):
    return sum(2 ** k for k in range(1, len(p) + 1) if p[:k] == p[-k:])


def _squares_missing_corners():
    n = 8
    gone = {(0, 0), (n - 1, n - 1)}
    return sum(1 for k in range(1, n + 1) for r in range(n - k + 1) for c in range(n - k + 1)
               if not any(r <= a < r + k and c <= b < c + k for a, b in gone))


def _friday13():
    return sum(1 for y in range(2025, 2036) for m in range(1, 13) if datetime.date(y, m, 13).weekday() == 4)


def _base12_zeros():
    v = lambda p: sum(100 // p ** i for i in range(1, 10))
    return min(v(2) // 2, v(3))


def _lattice(n):
    r = int(n ** .5) + 1
    return sum(1 for x in range(-r, r + 1) for y in range(-r, r + 1) if x * x + y * y == n)


def _ref_eval(s):
    import ast
    def ev(nd):
        if isinstance(nd, ast.Expression): return ev(nd.body)
        if isinstance(nd, ast.Constant): return nd.value
        if isinstance(nd, ast.UnaryOp): return -ev(nd.operand) if isinstance(nd.op, ast.USub) else ev(nd.operand)
        a, b = ev(nd.left), ev(nd.right)
        if isinstance(nd.op, ast.Add): return a + b
        if isinstance(nd.op, ast.Sub): return a - b
        if isinstance(nd.op, ast.Mult): return a * b
        q = abs(a) // abs(b)
        return q if (a >= 0) == (b >= 0) else -q
    return ev(ast.parse(s.replace("/", "//"), mode="eval"))


def _expr_tests():
    import random
    rnd = random.Random(5)
    def gen(d):
        if d == 0 or rnd.random() < .3:
            return str(rnd.randint(0, 30))
        r = rnd.random()
        if r < .15: return "-" + ("(" + gen(d - 1) + ")")
        if r < .3: return "(" + gen(d - 1) + ")"
        return gen(d - 1) + rnd.choice([" + ", "-", " * ", " / ", "*", " - "]) + gen(d - 1)
    out = ["assert eval_expr('1 + 2 * 3') == 7", "assert eval_expr('-7 / 2') == -3", "assert eval_expr('7/-2') == -3",
           "assert eval_expr('(1-(2-3))*-(4)') == -8", "assert eval_expr(' 42 ') == 42"]
    while len(out) < 40:
        s = gen(4)
        try:
            v = _ref_eval(s)
        except ZeroDivisionError:
            continue
        out.append(f"assert eval_expr({s!r}) == {v}, {s!r}")
    return "\n".join(out) + "\n"


def _ref_keys(grid):
    from collections import deque
    R, C = len(grid), len(grid[0])
    nk = sum(ch.islower() for row in grid for ch in row)
    full = (1 << nk) - 1
    sr, sc = next((r, c) for r in range(R) for c in range(C) if grid[r][c] == "@")
    seen = {(sr, sc, 0)}
    q = deque([(sr, sc, 0, 0)])
    while q:
        r, c, m, d = q.popleft()
        if m == full:
            return d
        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            a, b = r + dr, c + dc
            if not (0 <= a < R and 0 <= b < C) or grid[a][b] == "#":
                continue
            ch = grid[a][b]
            if ch.isupper() and not m >> (ord(ch) - 65) & 1:
                continue
            m2 = m | (1 << (ord(ch) - 97)) if ch.islower() else m
            if (a, b, m2) not in seen:
                seen.add((a, b, m2))
                q.append((a, b, m2, d + 1))
    return -1


def _keys_tests():
    import random
    rnd = random.Random(11)
    out = ['assert shortest_all_keys(["@.a..","###.#","b.A.B"]) == 8', 'assert shortest_all_keys(["@..aA","..B#.","....b"]) == 6',
           'assert shortest_all_keys(["@Aa"]) == -1']
    while len(out) < 30:
        R, C = rnd.randint(3, 6), rnd.randint(3, 7)
        cells = [rnd.choice(".....#") for _ in range(R * C)]
        nk = rnd.randint(1, 3)
        spots = rnd.sample(range(R * C), 1 + 2 * nk)
        cells[spots[0]] = "@"
        for i in range(nk):
            cells[spots[1 + i]] = chr(97 + i)
            cells[spots[1 + nk + i]] = chr(65 + i)
        g = ["".join(cells[r * C:(r + 1) * C]) for r in range(R)]
        out.append(f"assert shortest_all_keys({g!r}) == {_ref_keys(g)}, {g!r}")
    return "\n".join(out) + "\n"


def _pal_brute(s):
    from itertools import combinations
    seen = set()
    for k in range(1, len(s) + 1):
        for ix in combinations(range(len(s)), k):
            t = "".join(s[i] for i in ix)
            if t == t[::-1]:
                seen.add(t)
    return len(seen)


def _pal_tests():
    import random
    rnd = random.Random(3)
    out = ["assert count_pal('bccb') == 6", "assert count_pal('a') == 1"]
    for _ in range(25):
        s = "".join(rnd.choice("abcd") for _ in range(rnd.randint(1, 12)))
        out.append(f"assert count_pal({s!r}) == {_pal_brute(s)}, {s!r}")
    long = "".join(rnd.choice("abcd") for _ in range(1000))
    out.append(f"import time as _t\n_t0 = _t.time()\n_v = count_pal({long!r})\nassert 0 <= _v < 10**9 + 7 and _t.time() - _t0 < 10, 'lenta'")
    return "\n".join(out) + "\n"


TASKS_HARD = [
    dict(id="somma27", kind="num", q="Quanti numeri interi da 1 a 999999 hanno la somma delle cifre uguale a 27?" + FORMAT,
         a=_digitsum27()),
    dict(id="domino", kind="num", q="In quanti modi si può ricoprire completamente una scacchiera di 3 righe e 14 colonne con "
         "tessere del domino 1×2 (orizzontali o verticali, senza sovrapposizioni)?" + FORMAT, a=_tiling(14)),
    dict(id="moneta", kind="num", q="Si lancia ripetutamente una moneta equa. Qual è il numero atteso di lanci fino a quando "
         "compare per la prima volta la sequenza consecutiva Testa, Testa, Croce, Testa?" + FORMAT, a=_pattern_wait("TTCT")),
    dict(id="quadrati", kind="num", q="Da una scacchiera 8×8 si tolgono le due caselle d'angolo opposte (in alto a sinistra e in "
         "basso a destra). Quanti quadrati di qualunque dimensione, con i lati sulle linee della griglia, sono formati "
         "interamente da caselle rimaste?" + FORMAT, a=_squares_missing_corners()),
    dict(id="venerdi13", kind="num", q="Quanti venerdì 13 ci sono dal 1 gennaio 2025 al 31 dicembre 2035 inclusi?" + FORMAT,
         a=_friday13()),
    dict(id="base12", kind="num", q="Con quanti zeri finisce 100! (fattoriale di 100) scritto in base 12?" + FORMAT,
         a=_base12_zeros()),
    dict(id="reticolo", kind="num", q="Quante coppie ordinate di interi (x, y), anche negativi, soddisfano "
         "x² + y² = 105625?" + FORMAT, a=_lattice(105625)),
    dict(id="espressioni", kind="code", q="Scrivi in Python una funzione eval_expr(s) che valuta un'espressione intera con "
         "+, -, *, /, parentesi tonde, meno unario e spazi arbitrari. La divisione è intera e tronca verso zero (come in C: "
         "-7/2 vale -3). Precedenze usuali, associatività a sinistra. Non usare eval né il modulo ast." + CODE,
         tests=_expr_tests()),
    dict(id="chiavi", kind="code", q="Scrivi in Python una funzione shortest_all_keys(grid) dove grid è una lista di stringhe: "
         "'@' è la partenza, '.' una cella libera, '#' un muro, lettere minuscole a-f chiavi e maiuscole A-F le porte "
         "corrispondenti (si attraversa una porta solo se si ha la sua chiave). Ci si muove di un passo nelle 4 direzioni. "
         "Restituisci il numero minimo di passi per raccogliere tutte le chiavi presenti, oppure -1 se impossibile." + CODE,
         tests=_keys_tests()),
    dict(id="palindromi", kind="code", q="Scrivi in Python una funzione count_pal(s) che, data una stringa di lettere tra "
         "'a' e 'd' lunga fino a 1000, restituisce il numero di sottosequenze palindrome non vuote DISTINTE, modulo "
         "1000000007. Deve girare in meno di 10 secondi per lunghezza 1000." + CODE, tests=_pal_tests()),
]

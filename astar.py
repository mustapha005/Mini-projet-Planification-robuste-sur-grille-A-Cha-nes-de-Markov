"""
astar.py — Planification sur grille : UCS, Greedy, A*
Mini-projet : Planification robuste sur grille (A* + Chaînes de Markov)
"""

import heapq
import time


# ─────────────────────────────────────────────
# Heuristiques
# ─────────────────────────────────────────────

def manhattan(p, goal):
    """Distance de Manhattan (admissible pour 4-voisins, coût 1)."""
    return abs(p[0] - goal[0]) + abs(p[1] - goal[1])

def zero_heuristic(p, goal):
    """h=0 : dégénère en UCS (Dijkstra)."""
    return 0

def euclidean(p, goal):
    """Distance euclidienne (admissible, moins informée que Manhattan en grille 4-voisins)."""
    return ((p[0] - goal[0])**2 + (p[1] - goal[1])**2)**0.5


# ─────────────────────────────────────────────
# Voisins (4-connectivité)
# ─────────────────────────────────────────────

MOVES = [(-1, 0), (1, 0), (0, -1), (0, 1)]   # haut, bas, gauche, droite

def get_neighbors(state, grid, cost_grid=None):
    """
    Retourne [(voisin, coût)] pour les cellules libres adjacentes.
    grid[i][j] = 0 : libre ; 1 : obstacle.
    cost_grid optionnel : coûts variables par cellule.
    """
    rows, cols = len(grid), len(grid[0])
    r, c = state
    neighbors = []
    for dr, dc in MOVES:
        nr, nc = r + dr, c + dc
        if 0 <= nr < rows and 0 <= nc < cols and grid[nr][nc] == 0:
            cost = cost_grid[nr][nc] if cost_grid else 1
            neighbors.append(((nr, nc), cost))
    return neighbors


# ─────────────────────────────────────────────
# Algorithme générique (UCS / Greedy / A*)
# ─────────────────────────────────────────────

def search(grid, start, goal, heuristic=manhattan, weight_g=1.0, weight_h=1.0,
           cost_grid=None):
    """
    Algorithme de recherche paramétrable.
      f(n) = weight_g * g(n) + weight_h * h(n)

      - UCS     : weight_g=1, weight_h=0   (h=0 ou heuristic ignorée)
      - Greedy  : weight_g=0, weight_h=1
      - A*      : weight_g=1, weight_h=1   (heuristic=manhattan)
      - A* pond.: weight_g=1, weight_h=w>1 (ε-suboptimal)

    Retourne :
      path         : liste de cellules du chemin (ou None si échec)
      cost         : coût total du chemin
      nodes_expanded: nombre de nœuds développés (retirés de OPEN)
      open_max     : taille max de OPEN (mémoire)
      elapsed      : temps d'exécution (secondes)
    """
    t0 = time.perf_counter()

    # OPEN : heap de (f, g, état)
    open_heap = []
    h0 = heuristic(start, goal)
    heapq.heappush(open_heap, (weight_g * 0 + weight_h * h0, 0, start))

    came_from = {start: None}
    g_score   = {start: 0}
    closed    = set()

    nodes_expanded = 0
    open_max       = 1

    while open_heap:
        open_max = max(open_max, len(open_heap))
        f, g, current = heapq.heappop(open_heap)

        if current in closed:
            continue
        closed.add(current)
        nodes_expanded += 1

        if current == goal:
            # Reconstruction du chemin
            path = []
            node = goal
            while node is not None:
                path.append(node)
                node = came_from[node]
            path.reverse()
            elapsed = time.perf_counter() - t0
            return path, g_score[goal], nodes_expanded, open_max, elapsed

        for neighbor, step_cost in get_neighbors(current, grid, cost_grid):
            if neighbor in closed:
                continue
            tentative_g = g + step_cost
            if neighbor not in g_score or tentative_g < g_score[neighbor]:
                g_score[neighbor] = tentative_g
                came_from[neighbor] = current
                h = heuristic(neighbor, goal)
                f_val = weight_g * tentative_g + weight_h * h
                heapq.heappush(open_heap, (f_val, tentative_g, neighbor))

    elapsed = time.perf_counter() - t0
    return None, float('inf'), nodes_expanded, open_max, elapsed


# ─────────────────────────────────────────────
# Fonctions de commodité
# ─────────────────────────────────────────────

def ucs(grid, start, goal, cost_grid=None):
    return search(grid, start, goal, heuristic=zero_heuristic,
                  weight_g=1, weight_h=0, cost_grid=cost_grid)

def greedy(grid, start, goal, cost_grid=None):
    return search(grid, start, goal, heuristic=manhattan,
                  weight_g=0, weight_h=1, cost_grid=cost_grid)

def astar(grid, start, goal, heuristic=manhattan, cost_grid=None):
    return search(grid, start, goal, heuristic=heuristic,
                  weight_g=1, weight_h=1, cost_grid=cost_grid)

def weighted_astar(grid, start, goal, w=2.0, cost_grid=None):
    return search(grid, start, goal, heuristic=manhattan,
                  weight_g=1, weight_h=w, cost_grid=cost_grid)


# ─────────────────────────────────────────────
# Grilles de test
# ─────────────────────────────────────────────

def make_grid_easy():
    """Grille 8×8 — peu d'obstacles."""
    g = [[0]*8 for _ in range(8)]
    obstacles = [(2,2),(2,3),(2,4),(3,4),(4,4),(4,3)]
    for r,c in obstacles:
        g[r][c] = 1
    return g, (0,0), (7,7)

def make_grid_medium():
    """Grille 12×12 — obstacles formant un labyrinthe partiel."""
    g = [[0]*12 for _ in range(12)]
    walls = [
        (1,1),(1,2),(1,3),(1,4),(1,5),(1,6),
        (3,5),(3,6),(3,7),(3,8),(3,9),
        (5,1),(5,2),(5,3),(5,4),(5,5),
        (7,4),(7,5),(7,6),(7,7),(7,8),(7,9),
        (9,2),(9,3),(9,4),(9,5),(9,6),
    ]
    for r,c in walls:
        g[r][c] = 1
    return g, (0,0), (11,11)

def make_grid_hard():
    """Grille 16×16 — labyrinthe dense."""
    g = [[0]*16 for _ in range(16)]
    walls = [
        # Mur horizontal 1
        *[(2,c) for c in range(1,13)],
        # Mur vertical 1
        *[(r,3) for r in range(4,10)],
        # Mur horizontal 2
        *[(6,c) for c in range(3,14)],
        # Mur vertical 2
        *[(r,12) for r in range(6,13)],
        # Mur horizontal 3
        *[(10,c) for c in range(1,10)],
        # Mur vertical 3
        *[(r,7) for r in range(10,15)],
        # Mur horizontal 4
        *[(13,c) for c in range(7,15)],
    ]
    for r,c in walls:
        if 0 <= r < 16 and 0 <= c < 16:
            g[r][c] = 1
    return g, (0,0), (15,15)

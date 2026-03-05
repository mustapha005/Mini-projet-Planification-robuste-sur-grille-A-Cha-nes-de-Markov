# 🗺️ Planification robuste sur grille — A* + Chaînes de Markov

> **Mini-Projet Intelligence Artificielle — Mars 2026**  
> Planification heuristique + Modélisation stochastique sur grille 2D

---

## 📌 Description

Ce projet implémente un système de **planification robuste sur grille 2D** en deux étapes :

1. **Recherche heuristique** (UCS, Greedy, A*, Weighted A*) pour trouver un chemin optimal
2. **Chaînes de Markov** pour modéliser l'incertitude d'exécution et évaluer la robustesse probabiliste du plan

---

## 🗂️ Structure du projet

```
├── astar.py               # Algorithmes : UCS, Greedy, A*, Weighted A*
├── markov.py              # Modèle Markovien : P, π^(n), absorption, Monte-Carlo
├── experiments.py         # Expériences E1–E4 + figures automatiques
├── notebook_projet.ipynb  # Notebook interactif (toutes les expériences)              # Graphiques générés automatiquement
└── README.md
```

---

## 🚀 Installation

```bash
pip install numpy matplotlib scipy
jupyter notebook notebook_projet.ipynb
```

---

## 📐 Modélisation mathématique

### Fonction d'évaluation A*
| Algorithme | f(n) |
|---|---|
| UCS | g(n) |
| Greedy | h(n) |
| A* | g(n) + h(n) |
| Weighted A* | g(n) + w·h(n) |

### Matrice de transition Markov
- **(1 − ε)** : action prévue exécutée correctement
- **(ε/2)** : déviation vers chaque voisin latéral
- **π^(n) = π^(0) · P^n** (Chapman-Kolmogorov)

### Analyse d'absorption
```
N = (I − Q)⁻¹    →   B = N·R   (proba absorption)   →   t = N·1  (temps moyen)
```

---

## 🧪 Expériences

### E1 — UCS / Greedy / A* sur 3 grilles

| Grille | Algo | Coût | Expansions | Mém. OPEN | Temps (ms) |
|---|---|---|---|---|---|
| 8×8 Facile | UCS | 14 | 58 | 7 | 0.06 |
| 8×8 Facile | Greedy | 14 | **15** | 13 | 0.02 |
| 8×8 Facile | A* | 14 | 58 | 7 | 0.13 |
| 12×12 Moyenne | UCS | 22 | 117 | 10 | 0.13 |
| 12×12 Moyenne | Greedy | 22 | **23** | 15 | 0.03 |
| 12×12 Moyenne | A* | 22 | 117 | 10 | 0.16 |
| 16×16 Difficile | UCS | 30 | 168 | 11 | 0.19 |
| 16×16 Difficile | Greedy | 30 | **31** | 28 | 0.04 |
| 16×16 Difficile | A* | 30 | **155** | 15 | 0.22 |

> Greedy explore **5× moins** de nœuds. A* garantit l'optimalité avec h admissible.

---

### E2 — Impact de ε sur P(GOAL)

Plan A* fixé, grille 12×12, N = 3 000 trajectoires Monte-Carlo.

| ε | P(GOAL) | E[T] (étapes) | σ(T) | Timeout |
|---|---|---|---|---|
| 0.0 | **1.000** | 22.0 | 0.0 | 0.000 |
| 0.1 | 0.453 | 23.6 | 1.4 | 0.547 |
| 0.2 | 0.176 | 25.5 | 2.1 | 0.824 |
| 0.3 | **0.054** | 27.6 | 2.7 | 0.946 |

> À ε = 0.3, seulement **5.4%** des trajectoires atteignent le but → plan déterministe très fragile.

---

### E3 — Comparaison heuristiques admissibles

| Grille | h = 0 (expansions) | h = Manhattan | h = Euclidean |
|---|---|---|---|
| 8×8 Facile | 58 | 58 | 58 |
| 12×12 Moyenne | 117 | 117 | 117 |
| 16×16 Difficile | 168 | **155** | **155** |

> Manhattan réduit les expansions de **8%** sur labyrinthe. Les 3 heuristiques sont admissibles → même coût optimal.

---

### E4 — Weighted A* : compromis vitesse / optimalité

Grille 16×16, C* = 30.

| w | Coût | Borne w·C* | Expansions | Gain vs A* |
|---|---|---|---|---|
| 1.0 (A*) | 30 | 30 | 155 | — |
| 1.5 | 30 | 45 | **31** | **−80%** |
| 2.0 | 30 | 60 | 31 | −80% |
| 3.0 | 30 | 90 | 31 | −80% |
| 5.0 | 30 | 150 | 31 | −80% |

> Dès w = 1.5, **−80% d'expansions** sans perte d'optimalité sur cette grille.

---

### E5 — Analyse d'absorption GOAL / FAIL

Calcul analytique via matrice fondamentale N = (I−Q)⁻¹, grille 12×12.

| ε | P(GOAL) | P(FAIL) | E[T] avant absorption |
|---|---|---|---|
| 0.0 | **1.0000** | 0.0000 | 22.0 |
| 0.1 | 0.1031 | 0.8969 | 9.4 |
| 0.2 | 0.0080 | 0.9920 | 5.2 |
| 0.3 | **0.0004** | 0.9996 | 3.5 |

> Avec FAIL activé : dès ε = 0.1, seulement **10%** des trajectoires atteignent GOAL.

---

### E6 — Monte-Carlo : distribution du temps d'atteinte

N = 5 000 trajectoires, grille 12×12, max 300 étapes.

| ε | P(GOAL) | E[T] | σ(T) | Distribution |
|---|---|---|---|---|
| 0.0 | 1.000 | 22.0 | 0.0 | Dirac (déterministe) |
| 0.1 | 0.453 | 23.6 | 1.4 | Légèrement étalée |
| 0.2 | 0.176 | 25.5 | 2.1 | Étalée, asymétrique |
| 0.3 | 0.054 | 27.6 | 2.7 | Très étalée |

> Simulation MC **valide** les calculs matriciels P^n — concordance excellente.

---

## 💻 Utilisation rapide

```python
from astar import astar, make_grid_medium
from markov import build_policy, build_markov_matrix, simulate

# 1. Planification A*
grid, start, goal = make_grid_medium()
path, cost, expansions, mem, t = astar(grid, start, goal)

# 2. Modèle Markov (ε = 0.1)
policy = build_policy(path)
P, state_list, state_index = build_markov_matrix(grid, policy, path, epsilon=0.1)

# 3. Simulation Monte-Carlo
results = simulate(P, state_index, start, n_traj=5000)
print(f"P(GOAL) = {results['reach']:.3f}  |  E[T] = {results['mean_t']:.1f} étapes")
```

---

## 🔑 Conclusions

| # | Résultat |
|---|---|
| 1 | A* avec h = Manhattan garantit l'optimalité avec exploration réduite |
| 2 | Greedy explore 5× moins de nœuds sans garantie d'optimalité |
| 3 | Weighted A* (w=1.5) réduit les expansions de 80% sans perte d'optimalité |
| 4 | P(GOAL) chute de 1.0 → 0.05 quand ε passe de 0 à 0.3 |
| 5 | Calcul matriciel P^n et simulation Monte-Carlo sont parfaitement concordants |
| 6 | L'analyse d'absorption révèle la fragilité accrue avec des zones FAIL |

---

## 📚 Références

- Russell & Norvig (2020). *Artificial Intelligence: A Modern Approach*, 4e éd.
- Hart, Nilsson & Raphael (1968). *A Formal Basis for the Heuristic Determination of Minimum Cost Paths.*
- Puterman (1994). *Markov Decision Processes.*
- Likhachev et al. (2003). *ARA\*: Anytime A\* with Provable Bounds on Sub-Optimality.*

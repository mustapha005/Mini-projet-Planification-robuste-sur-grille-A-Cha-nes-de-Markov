# Mini-projet — Planification robuste sur grille : A* + Chaînes de Markov

> Mini-projet d'Intelligence Artificielle — Mars 2026

## 📌 Description

Ce projet implémente un système de **planification robuste sur grille 2D** combinant :
- **Recherche heuristique** (UCS, Greedy Best-First, A*, Weighted A*) pour planifier un chemin optimal
- **Chaînes de Markov à temps discret** pour modéliser l'incertitude d'exécution et évaluer la robustesse probabiliste

## 🗂️ Structure du projet

```
├── astar.py          # Algorithmes de recherche : UCS, Greedy, A*, Weighted A*
├── markov.py         # Modèle Markovien : matrice P, π^(n), absorption, Monte-Carlo
├── experiments.py    # Expériences E1–E4 + figures
└── README.md
```

## 🚀 Installation et exécution

```bash
# Installer les dépendances
pip install numpy matplotlib scipy

# Lancer toutes les expériences
python experiments.py
```

## 🧪 Expériences

| Exp. | Description | Résultat clé |
|------|-------------|--------------|
| **E1** | UCS vs Greedy vs A* sur 3 grilles | Greedy 5× moins d'expansions, même coût optimal |
| **E2** | Impact de ε ∈ {0, 0.1, 0.2, 0.3} | P(GOAL) chute de 1.0 → 0.05 quand ε : 0→0.3 |
| **E3** | h=0 vs h=Manhattan vs h=Euclidean | Manhattan réduit les expansions de 8% sur labyrinthe |
| **E4** | Weighted A* (w = 1..5) | w=1.5 réduit expansions de 80% sans perte d'optimalité |

## 📐 Modélisation mathématique

### Heuristique de Manhattan
```
h((x, y)) = |x − xg| + |y − yg|
```
Admissible et cohérente pour déplacements à coût 1 en 4-connectivité.

### Matrice de transition Markov
```
P(Xn+1 = j | Xn = i) = pij
```
- Probabilité **(1 − ε)** : action prévue exécutée
- Probabilité **ε/2** : déviation vers chaque voisin latéral

### Distribution à l'étape n
```
π^(n) = π^(0) · P^n
```

### Analyse d'absorption (GOAL/FAIL)
```
N = (I − Q)^{−1}    (matrice fondamentale)
B = N · R            (probabilités d'absorption)
t = N · 1            (temps moyen avant absorption)
```

## 📊 Résultats principaux

- **ε = 0.0** → P(GOAL) = 1.000, E[T] = 22 étapes
- **ε = 0.1** → P(GOAL) = 0.453, E[T] = 23.6 étapes
- **ε = 0.2** → P(GOAL) = 0.176, E[T] = 25.5 étapes
- **ε = 0.3** → P(GOAL) = 0.054, E[T] = 27.6 étapes

## 🔧 Algorithmes implémentés

```python
from astar import ucs, greedy, astar, weighted_astar
from markov import build_markov_matrix, simulate_trajectories, absorption_analysis

# Planification
path, cost, expansions, mem, time = astar(grid, start, goal)

# Modèle Markov
policy = build_policy(path)
P, state_list, state_index = build_markov_matrix(grid, policy, path, epsilon=0.1)

# Simulation Monte-Carlo
results = simulate_trajectories(P, state_index, start, n_traj=5000)
print(f"P(GOAL) = {results['reach_goal']:.3f}")
```

## 📚 Références

- Russell & Norvig (2020). *Artificial Intelligence: A Modern Approach*, 4e éd.
- Hart, Nilsson & Raphael (1968). A* original paper.
- Puterman (1994). *Markov Decision Processes*.

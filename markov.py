"""
markov.py — Chaîne de Markov induite par une politique de navigation
Mini-projet : Planification robuste sur grille (A* + Chaînes de Markov)
"""

import numpy as np
from collections import defaultdict


# ─────────────────────────────────────────────
# Construction de la matrice de transition P
# ─────────────────────────────────────────────

MOVES = {
    (-1, 0): 'N',
    (1,  0): 'S',
    (0, -1): 'W',
    (0,  1): 'E',
}

LATERAL = {
    (-1, 0): [(0,-1),(0,1)],   # N : déviations W/E
    (1,  0): [(0,-1),(0,1)],   # S : déviations W/E
    (0, -1): [(-1,0),(1,0)],   # W : déviations N/S
    (0,  1): [(-1,0),(1,0)],   # E : déviations N/S
}

GOAL_IDX = -1   # indice symbolique (résolu en dernier état)
FAIL_IDX = -2   # état d'échec (si activé)


def build_policy(path):
    """
    Construit un dictionnaire état→action à partir du chemin A*.
    L'action est le vecteur (dr, dc) vers la prochaine cellule.
    Le goal est absorbant (action None).
    """
    policy = {}
    for i in range(len(path) - 1):
        r0,c0 = path[i]
        r1,c1 = path[i+1]
        policy[(r0,c0)] = (r1-r0, c1-c0)
    goal = path[-1]
    policy[goal] = None   # absorbant
    return policy


def build_markov_matrix(grid, policy, path, epsilon=0.1, include_fail=False):
    """
    Construit la matrice de transition P sur les états du chemin +
    les états accessibles latéralement.

    Paramètres
    ----------
    grid        : grille 2D (0=libre, 1=obstacle)
    policy      : dict état→action (dr,dc) ou None (goal)
    path        : chemin planifié (liste de cellules)
    epsilon     : probabilité de déviation totale (ε/2 par côté)
    include_fail: si True, ajoute un état FAIL absorbant

    Retourne
    --------
    P           : ndarray (n_states × n_states)
    state_list  : liste des états (cellules + 'GOAL' [+ 'FAIL'])
    state_index : dict état → indice dans P
    """
    rows, cols = len(grid), len(grid[0])

    # Collecter tous les états pertinents
    states_set = set(path)
    for state in path[:-1]:
        action = policy[state]
        if action is not None:
            for lat in LATERAL[action]:
                nr = state[0] + lat[0]
                nc = state[1] + lat[1]
                if 0 <= nr < rows and 0 <= nc < cols:
                    states_set.add((nr, nc))

    state_list = sorted(states_set)   # états courants
    goal = path[-1]
    state_list.append('GOAL')
    if include_fail:
        state_list.append('FAIL')

    state_index = {s: i for i, s in enumerate(state_list)}
    n = len(state_list)
    P = np.zeros((n, n))

    goal_idx = state_index['GOAL']
    fail_idx  = state_index.get('FAIL', None)

    # GOAL absorbant
    P[goal_idx, goal_idx] = 1.0
    # FAIL absorbant
    if include_fail and fail_idx is not None:
        P[fail_idx, fail_idx] = 1.0

    # Remplir les transitions pour chaque état courant
    for state in states_set:
        idx = state_index[state]
        if state == goal:
            continue   # déjà traité

        # Action de la politique (si état hors chemin → rester ou FAIL)
        action = policy.get(state, None)
        if action is None:
            # Hors politique : on reste sur place (ou FAIL)
            if include_fail and fail_idx is not None:
                P[idx, fail_idx] += 1.0
            else:
                P[idx, idx] += 1.0
            continue

        # Action principale : (1 - ε)
        main_r = state[0] + action[0]
        main_c = state[1] + action[1]
        if 0 <= main_r < rows and 0 <= main_c < cols and grid[main_r][main_c] == 0:
            main_next = (main_r, main_c)
            # Vérifier si c'est le goal
            if main_next == goal:
                next_idx = goal_idx
            else:
                next_idx = state_index.get(main_next, idx)
        else:
            # Collision → rester sur place (ou FAIL)
            if include_fail and fail_idx is not None:
                next_idx = fail_idx
            else:
                next_idx = idx
        P[idx, next_idx] += (1 - epsilon)

        # Déviations latérales : ε/2 chacune
        laterals = LATERAL[action]
        for lat in laterals:
            lr = state[0] + lat[0]
            lc = state[1] + lat[1]
            if 0 <= lr < rows and 0 <= lc < cols and grid[lr][lc] == 0:
                lat_next = (lr, lc)
                if lat_next == goal:
                    l_idx = goal_idx
                else:
                    l_idx = state_index.get(lat_next, idx)
            else:
                # Collision latérale → rester sur place
                if include_fail and fail_idx is not None:
                    l_idx = fail_idx
                else:
                    l_idx = idx
            P[idx, l_idx] += epsilon / 2

    # Normaliser (sécurité numérique)
    row_sums = P.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1
    P = P / row_sums

    return P, state_list, state_index


# ─────────────────────────────────────────────
# Calculs matriciels Markov
# ─────────────────────────────────────────────

def compute_pi_n(P, pi0, n):
    """
    Calcule la distribution à l'étape n : π^(n) = π^(0) · P^n
    Utilise l'exponentiation matricielle rapide.
    """
    Pn = np.linalg.matrix_power(P, n)
    return pi0 @ Pn


def goal_probability_over_time(P, pi0, goal_idx, max_steps=100):
    """
    Retourne P(Xn = GOAL) pour n = 0..max_steps.
    """
    probs = []
    pi = pi0.copy()
    for _ in range(max_steps + 1):
        probs.append(pi[goal_idx])
        pi = pi @ P
    return np.array(probs)


# ─────────────────────────────────────────────
# Analyse : classes, absorption
# ─────────────────────────────────────────────

def identify_classes(P, state_list):
    """
    Identifie grossièrement les états transitoires vs récurrents
    et les états absorbants.
    """
    n = len(state_list)
    absorbing = []
    for i in range(n):
        if P[i, i] == 1.0 and np.sum(P[i]) == 1.0:
            absorbing.append(state_list[i])

    # États qui ont une probabilité > 0 de revenir à eux-mêmes
    # (simplification : on repère les états absorbants et les autres)
    transient = [s for s in state_list if s not in absorbing]
    return absorbing, transient


def absorption_analysis(P, state_list, state_index):
    """
    Calcule les probabilités d'absorption et le temps moyen d'atteinte
    pour les états absorbants (GOAL, FAIL).

    Décomposition canonique :
        P = | Q  R |
            | 0  I |
    N = (I - Q)^{-1}  (matrice fondamentale)
    B = N · R          (probabilités d'absorption)
    t = N · 1          (temps moyen avant absorption)
    """
    absorbing_states = [s for s in state_list
                        if P[state_index[s], state_index[s]] == 1.0
                        and s in ('GOAL', 'FAIL')]
    transient_states = [s for s in state_list if s not in absorbing_states]

    if not absorbing_states or not transient_states:
        return None

    t_idx = [state_index[s] for s in transient_states]
    a_idx = [state_index[s] for s in absorbing_states]

    Q = P[np.ix_(t_idx, t_idx)]
    R = P[np.ix_(t_idx, a_idx)]

    try:
        N = np.linalg.inv(np.eye(len(t_idx)) - Q)
    except np.linalg.LinAlgError:
        N = None

    if N is None:
        return None

    B = N @ R                        # probabilités d'absorption
    t_mean = N @ np.ones(len(t_idx)) # temps moyen avant absorption

    results = {
        'transient_states': transient_states,
        'absorbing_states': absorbing_states,
        'N': N,
        'B': B,
        't_mean': t_mean,
    }
    return results


# ─────────────────────────────────────────────
# Simulation Monte-Carlo
# ─────────────────────────────────────────────

def simulate_trajectories(P, state_index, start, goal_label='GOAL',
                           fail_label='FAIL', n_traj=5000, max_steps=500,
                           rng=None):
    """
    Simule n_traj trajectoires à partir de start.

    Retourne
    --------
    reach_goal  : fraction des trajectoires atteignant GOAL
    hit_times   : liste des temps d'atteinte GOAL (seulement si atteint)
    fail_rate   : fraction atteignant FAIL (0 si pas de FAIL)
    timeout_rate: fraction n'atteignant ni GOAL ni FAIL en max_steps
    """
    if rng is None:
        rng = np.random.default_rng(42)

    n = P.shape[0]
    goal_idx = state_index.get(goal_label, None)
    fail_idx  = state_index.get(fail_label, None)
    start_idx = state_index.get(start, 0)

    reach_goal  = 0
    hit_times   = []
    fail_count  = 0
    timeout     = 0

    # Pré-calculer les distributions cumulatives pour accélération
    P_cumsum = np.cumsum(P, axis=1)

    for _ in range(n_traj):
        state = start_idx
        absorbed = False
        for step in range(1, max_steps + 1):
            u = rng.random()
            state = int(np.searchsorted(P_cumsum[state], u))
            if state >= n:
                state = n - 1

            if goal_idx is not None and state == goal_idx:
                reach_goal += 1
                hit_times.append(step)
                absorbed = True
                break
            if fail_idx is not None and state == fail_idx:
                fail_count += 1
                absorbed = True
                break

        if not absorbed:
            timeout += 1

    total = n_traj
    return {
        'reach_goal':   reach_goal / total,
        'hit_times':    hit_times,
        'fail_rate':    fail_count / total,
        'timeout_rate': timeout / total,
        'mean_time':    np.mean(hit_times) if hit_times else np.nan,
        'std_time':     np.std(hit_times)  if hit_times else np.nan,
    }

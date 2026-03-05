"""
experiments.py — Expériences et figures
Mini-projet : Planification robuste sur grille (A* + Chaînes de Markov)

Expériences :
  E1 : UCS vs Greedy vs A* sur 3 grilles
  E2 : A* fixé, ε ∈ {0, 0.1, 0.2, 0.3} → impact sur probabilité GOAL
  E3 : h=0 (UCS) vs h=Manhattan (A*) — expansions
  E4 : Weighted A* — compromis vitesse/optimalité
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import os, time

from astar import (ucs, greedy, astar, weighted_astar, manhattan,
                   make_grid_easy, make_grid_medium, make_grid_hard)
from markov import (build_policy, build_markov_matrix,
                    goal_probability_over_time, simulate_trajectories,
                    absorption_analysis)

OUTPUT_DIR = "/home/claude/projet/figures"
os.makedirs(OUTPUT_DIR, exist_ok=True)

COLORS = {
    'UCS':    '#2196F3',
    'Greedy': '#FF9800',
    'A*':     '#4CAF50',
    'wA*':    '#9C27B0',
}


# ═══════════════════════════════════════════════════════════
# Utilitaires de visualisation
# ═══════════════════════════════════════════════════════════

def draw_grid(ax, grid, path=None, start=None, goal=None, title=""):
    rows, cols = len(grid), len(grid[0])
    grid_arr = np.array(grid, dtype=float)

    # Base : blanc (libre) / noir (obstacle)
    ax.imshow(grid_arr, cmap='Greys', vmin=0, vmax=1.5, interpolation='nearest')

    if path:
        pr = [p[0] for p in path]
        pc = [p[1] for p in path]
        ax.plot(pc, pr, '-', color='#4CAF50', linewidth=2.5, zorder=3)

    if start:
        ax.plot(start[1], start[0], 's', color='#2196F3', markersize=10,
                zorder=4, label='Start')
    if goal:
        ax.plot(goal[1], goal[0], '*', color='#FF5722', markersize=14,
                zorder=4, label='Goal')

    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(title, fontsize=10, fontweight='bold')

    # Légende
    handles = []
    if start:
        handles.append(mpatches.Patch(color='#2196F3', label='Start'))
    if goal:
        handles.append(mpatches.Patch(color='#FF5722', label='Goal'))
    if path:
        handles.append(mpatches.Patch(color='#4CAF50', label='Chemin A*'))
    if handles:
        ax.legend(handles=handles, loc='lower right', fontsize=7)


# ═══════════════════════════════════════════════════════════
# E1 : Comparaison UCS / Greedy / A* sur 3 grilles
# ═══════════════════════════════════════════════════════════

def experiment_e1():
    print("\n══ E1 : UCS vs Greedy vs A* ══")
    grids = [
        ("Facile 8×8",   *make_grid_easy()),
        ("Moyenne 12×12", *make_grid_medium()),
        ("Difficile 16×16", *make_grid_hard()),
    ]

    results = {}
    fig_grids, axes = plt.subplots(1, 3, figsize=(15, 5))

    for col, (name, grid, start, goal) in enumerate(grids):
        res = {}
        path_a, cost_a, exp_a, mem_a, t_a = astar(grid, start, goal)
        path_u, cost_u, exp_u, mem_u, t_u = ucs(grid, start, goal)
        path_g, cost_g, exp_g, mem_g, t_g = greedy(grid, start, goal)

        res['A*']     = dict(cost=cost_a, expansions=exp_a, memory=mem_a, time=t_a)
        res['UCS']    = dict(cost=cost_u, expansions=exp_u, memory=mem_u, time=t_u)
        res['Greedy'] = dict(cost=cost_g, expansions=exp_g, memory=mem_g, time=t_g)
        results[name] = res

        print(f"\n  {name}")
        for algo, d in res.items():
            print(f"    {algo:8s} | coût={d['cost']:5.1f} | expansions={d['expansions']:5d} "
                  f"| mém={d['memory']:5d} | t={d['time']*1000:.2f} ms")

        draw_grid(axes[col], grid, path=path_a, start=start, goal=goal,
                  title=f"{name}\nA*: coût={cost_a}, expansions={exp_a}")

    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/e1_grilles.png", dpi=150)
    plt.close()

    # Barres comparatives
    metrics = ['cost', 'expansions', 'memory']
    labels  = ['Coût du chemin', 'Nœuds développés', 'Taille max OPEN']
    fig, axes2 = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle("E1 — Comparaison UCS / Greedy / A*", fontsize=13, fontweight='bold')

    for mi, (metric, label) in enumerate(zip(metrics, labels)):
        ax = axes2[mi]
        x = np.arange(len(grids))
        w = 0.25
        for i, algo in enumerate(['UCS', 'Greedy', 'A*']):
            vals = [results[g[0]][algo][metric] for g in grids]
            bars = ax.bar(x + i*w, vals, w, label=algo,
                          color=COLORS[algo], alpha=0.85, edgecolor='white')
        ax.set_xticks(x + w)
        ax.set_xticklabels([g[0] for g in grids], fontsize=8)
        ax.set_ylabel(label)
        ax.set_title(label)
        ax.legend(fontsize=8)
        ax.grid(axis='y', alpha=0.3)

    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/e1_barres.png", dpi=150)
    plt.close()

    return results


# ═══════════════════════════════════════════════════════════
# E2 : Impact de ε sur la probabilité d'atteindre GOAL
# ═══════════════════════════════════════════════════════════

def experiment_e2():
    print("\n══ E2 : Impact de ε (grille moyenne) ══")
    grid, start, goal = make_grid_medium()

    path, cost, _, _, _ = astar(grid, start, goal)
    if path is None:
        print("  Pas de chemin trouvé !")
        return {}

    policy = build_policy(path)
    epsilons = [0.0, 0.1, 0.2, 0.3]
    max_steps = 80

    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    fig.suptitle("E2 — Impact de ε sur P(Xn = GOAL) — Grille 12×12",
                 fontsize=13, fontweight='bold')
    axes = axes.flatten()

    all_results = {}

    for ei, eps in enumerate(epsilons):
        P, state_list, state_index = build_markov_matrix(
            grid, policy, path, epsilon=eps, include_fail=False)
        goal_idx = state_index['GOAL']
        start_idx = state_index[start]

        pi0 = np.zeros(len(state_list))
        pi0[start_idx] = 1.0

        probs_matrix = goal_probability_over_time(P, pi0, goal_idx, max_steps)
        sim_res = simulate_trajectories(P, state_index, start, n_traj=3000, max_steps=max_steps)

        all_results[eps] = {
            'probs_matrix': probs_matrix,
            'sim':          sim_res,
        }

        ax = axes[ei]
        steps = np.arange(max_steps + 1)
        ax.plot(steps, probs_matrix, '-', color='#4CAF50', linewidth=2,
                label='Calcul matriciel P^n')
        # Courbe cumulative simulation
        sorted_times = sorted(sim_res['hit_times'])
        if sorted_times:
            cum = np.arange(1, len(sorted_times)+1) / 3000
            ax.plot(sorted_times, cum[:len(sorted_times)],
                    '--', color='#FF9800', linewidth=1.5, label='Simulation MC')

        ax.axhline(sim_res['reach_goal'], color='red', linestyle=':', linewidth=1,
                   label=f"P∞(GOAL)={sim_res['reach_goal']:.3f}")
        ax.set_xlabel("Étape n")
        ax.set_ylabel("P(Xn = GOAL)")
        ax.set_title(f"ε = {eps}  |  P∞={sim_res['reach_goal']:.3f}  |  E[T]={sim_res['mean_time']:.1f}")
        ax.legend(fontsize=8)
        ax.set_xlim(0, max_steps)
        ax.set_ylim(0, 1.05)
        ax.grid(alpha=0.3)

        print(f"  ε={eps:.1f} | P(GOAL)={sim_res['reach_goal']:.4f} | E[T]={sim_res['mean_time']:.1f} "
              f"| std={sim_res['std_time']:.1f}")

    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/e2_epsilon.png", dpi=150)
    plt.close()

    # Synthèse ε
    fig2, ax2 = plt.subplots(figsize=(7, 4))
    p_goals = [all_results[e]['sim']['reach_goal'] for e in epsilons]
    e_times  = [all_results[e]['sim']['mean_time']  for e in epsilons]
    x = np.array(epsilons)
    ax2.plot(x, p_goals, 'o-', color='#4CAF50', linewidth=2, markersize=8,
             label='P(atteindre GOAL)')
    ax2b = ax2.twinx()
    ax2b.plot(x, e_times, 's--', color='#2196F3', linewidth=2, markersize=8,
              label='Temps moyen E[T]')
    ax2.set_xlabel("ε (taux de déviation)")
    ax2.set_ylabel("P(GOAL)", color='#4CAF50')
    ax2b.set_ylabel("E[T] (étapes)", color='#2196F3')
    ax2.set_title("Impact de ε — Plan A* fixé", fontweight='bold')
    ax2.set_ylim(0, 1.05)
    lines1, labs1 = ax2.get_legend_handles_labels()
    lines2, labs2 = ax2b.get_legend_handles_labels()
    ax2.legend(lines1+lines2, labs1+labs2, loc='center right', fontsize=9)
    ax2.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/e2_synthese.png", dpi=150)
    plt.close()

    return all_results


# ═══════════════════════════════════════════════════════════
# E3 : h=0 (UCS) vs h=Manhattan (A*)
# ═══════════════════════════════════════════════════════════

def experiment_e3():
    print("\n══ E3 : h=0 vs h=Manhattan ══")
    grids = [
        ("Facile",   *make_grid_easy()),
        ("Moyenne",  *make_grid_medium()),
        ("Difficile",*make_grid_hard()),
    ]

    from astar import zero_heuristic, manhattan as mh, euclidean

    results = {}
    for name, grid, start, goal in grids:
        h0_path,   h0_cost,   h0_exp,  _, _ = astar(grid, start, goal, heuristic=zero_heuristic)
        mh_path,   mh_cost,   mh_exp,  _, _ = astar(grid, start, goal, heuristic=mh)
        eu_path,   eu_cost,   eu_exp,  _, _ = astar(grid, start, goal, heuristic=euclidean)
        results[name] = {
            'h=0':         dict(cost=h0_cost, exp=h0_exp),
            'h=Manhattan': dict(cost=mh_cost, exp=mh_exp),
            'h=Euclidean': dict(cost=eu_cost, exp=eu_exp),
        }
        print(f"  {name}")
        for h, d in results[name].items():
            print(f"    {h:15s} | coût={d['cost']} | expansions={d['exp']}")

    # Figure
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle("E3 — Comparaison heuristiques admissibles", fontweight='bold')

    names = [g[0] for g in grids]
    heurs = ['h=0', 'h=Manhattan', 'h=Euclidean']
    colors_h = ['#F44336','#4CAF50','#2196F3']
    x = np.arange(len(names))
    w = 0.25

    for hi, (h, col) in enumerate(zip(heurs, colors_h)):
        exps  = [results[n][h]['exp']  for n in names]
        costs = [results[n][h]['cost'] for n in names]
        axes[0].bar(x + hi*w, exps,  w, label=h, color=col, alpha=0.85, edgecolor='white')
        axes[1].bar(x + hi*w, costs, w, label=h, color=col, alpha=0.85, edgecolor='white')

    for ax, ylabel, title in zip(axes,
                                  ['Nœuds développés', 'Coût du chemin'],
                                  ['Efficacité (nœuds)', 'Optimalité (coût)']):
        ax.set_xticks(x + w)
        ax.set_xticklabels(names)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.legend(fontsize=9)
        ax.grid(axis='y', alpha=0.3)

    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/e3_heuristiques.png", dpi=150)
    plt.close()
    return results


# ═══════════════════════════════════════════════════════════
# E4 : Weighted A* — compromis vitesse / optimalité
# ═══════════════════════════════════════════════════════════

def experiment_e4():
    print("\n══ E4 : Weighted A* (grille difficile) ══")
    grid, start, goal = make_grid_hard()
    weights = [1.0, 1.5, 2.0, 3.0, 5.0]

    results = {}
    for w in weights:
        path, cost, exp, mem, t = weighted_astar(grid, start, goal, w=w)
        results[w] = dict(cost=cost, exp=exp, mem=mem, time=t*1000)
        print(f"  w={w:.1f} | coût={cost} | expansions={exp} | t={t*1000:.2f} ms")

    opt_cost = results[1.0]['cost']
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    fig.suptitle("E4 — Weighted A* : compromis vitesse / optimalité (grille 16×16)",
                 fontweight='bold')

    ws = list(weights)
    costs = [results[w]['cost'] for w in ws]
    exps  = [results[w]['exp']  for w in ws]
    bound = [w * opt_cost for w in ws]

    axes[0].plot(ws, costs, 'o-', color='#4CAF50', linewidth=2, markersize=8, label='Coût réel')
    axes[0].plot(ws, bound, 's--', color='#FF9800', linewidth=1.5, markersize=7, label='Borne w·C*')
    axes[0].axhline(opt_cost, color='gray', linestyle=':', label=f'Optimal C*={opt_cost}')
    axes[0].set_xlabel("Poids w")
    axes[0].set_ylabel("Coût du chemin")
    axes[0].set_title("Coût vs Borne ε-sous-optimale")
    axes[0].legend(fontsize=9)
    axes[0].grid(alpha=0.3)

    axes[1].plot(ws, exps, 'o-', color='#2196F3', linewidth=2, markersize=8)
    axes[1].set_xlabel("Poids w")
    axes[1].set_ylabel("Nœuds développés")
    axes[1].set_title("Expansions vs Poids w")
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/e4_weighted.png", dpi=150)
    plt.close()
    return results


# ═══════════════════════════════════════════════════════════
# Analyse absorption (GOAL + FAIL)
# ═══════════════════════════════════════════════════════════

def experiment_absorption():
    print("\n══ Analyse absorption GOAL/FAIL ══")
    grid, start, goal = make_grid_medium()
    path, cost, _, _, _ = astar(grid, start, goal)
    policy = build_policy(path)

    results = {}
    for eps in [0.0, 0.1, 0.2, 0.3]:
        P, state_list, state_index = build_markov_matrix(
            grid, policy, path, epsilon=eps, include_fail=True)
        res = absorption_analysis(P, state_list, state_index)
        if res:
            # Probabilité d'absorption depuis start
            t_states = res['transient_states']
            if start in t_states:
                row = t_states.index(start)
                b_goal = res['B'][row, res['absorbing_states'].index('GOAL')]
                b_fail = res['B'][row, res['absorbing_states'].index('FAIL')]
                t_mean  = res['t_mean'][row]
                results[eps] = dict(b_goal=b_goal, b_fail=b_fail, t_mean=t_mean)
                print(f"  ε={eps:.1f} | P(abs→GOAL)={b_goal:.4f} | "
                      f"P(abs→FAIL)={b_fail:.4f} | E[T]={t_mean:.1f}")

    # Figure
    if results:
        eps_list = list(results.keys())
        bg = [results[e]['b_goal'] for e in eps_list]
        bf = [results[e]['b_fail'] for e in eps_list]
        et = [results[e]['t_mean'] for e in eps_list]

        fig, ax = plt.subplots(figsize=(8, 4))
        ax.bar(np.array(eps_list)-0.015, bg, 0.03, color='#4CAF50', label='P(GOAL)', alpha=0.85)
        ax.bar(np.array(eps_list)+0.015, bf, 0.03, color='#F44336', label='P(FAIL)', alpha=0.85)
        ax2 = ax.twinx()
        ax2.plot(eps_list, et, 'o--', color='#2196F3', linewidth=2, markersize=8, label='E[T]')
        ax.set_xlabel("ε")
        ax.set_ylabel("Probabilité d'absorption")
        ax2.set_ylabel("Temps moyen E[T]")
        ax.set_title("Analyse absorption GOAL/FAIL — Grille 12×12", fontweight='bold')
        lines1, labs1 = ax.get_legend_handles_labels()
        lines2, labs2 = ax2.get_legend_handles_labels()
        ax.legend(lines1+lines2, labs1+labs2, loc='upper right', fontsize=9)
        ax.set_ylim(0, 1.05)
        ax.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(f"{OUTPUT_DIR}/absorption.png", dpi=150)
        plt.close()

    return results


# ═══════════════════════════════════════════════════════════
# Simulation Monte-Carlo détaillée (distribution des temps)
# ═══════════════════════════════════════════════════════════

def experiment_monte_carlo():
    print("\n══ Monte-Carlo : distribution des temps d'atteinte ══")
    grid, start, goal = make_grid_medium()
    path, _, _, _, _ = astar(grid, start, goal)
    policy = build_policy(path)

    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    fig.suptitle("Monte-Carlo — Distribution du temps d'atteinte GOAL\n(grille 12×12, N=5000 trajectoires)",
                 fontsize=12, fontweight='bold')
    axes = axes.flatten()

    epsilons = [0.0, 0.1, 0.2, 0.3]
    all_res = {}

    for ei, eps in enumerate(epsilons):
        P, state_list, state_index = build_markov_matrix(
            grid, policy, path, epsilon=eps)
        sim = simulate_trajectories(P, state_index, start, n_traj=5000, max_steps=300)
        all_res[eps] = sim

        ax = axes[ei]
        if sim['hit_times']:
            ax.hist(sim['hit_times'], bins=40, color='#4CAF50', alpha=0.75,
                    edgecolor='white', density=True)
            ax.axvline(sim['mean_time'], color='red', linewidth=2,
                       label=f"E[T]={sim['mean_time']:.1f}")
            ax.axvline(sim['mean_time']+sim['std_time'], color='orange',
                       linestyle='--', linewidth=1, label=f"±σ={sim['std_time']:.1f}")
            ax.axvline(sim['mean_time']-sim['std_time'], color='orange',
                       linestyle='--', linewidth=1)
        ax.set_xlabel("Temps d'atteinte (étapes)")
        ax.set_ylabel("Densité")
        ax.set_title(f"ε={eps}  |  P(GOAL)={sim['reach_goal']:.3f}  |  timeout={sim['timeout_rate']:.3f}")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/mc_distribution.png", dpi=150)
    plt.close()
    return all_res


# ═══════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("=" * 60)
    print("  Mini-projet : A* + Chaînes de Markov")
    print("=" * 60)

    r_e1   = experiment_e1()
    r_e2   = experiment_e2()
    r_e3   = experiment_e3()
    r_e4   = experiment_e4()
    r_abs  = experiment_absorption()
    r_mc   = experiment_monte_carlo()

    print("\n✔ Toutes les figures sauvegardées dans", OUTPUT_DIR)
    print("  Fichiers :", sorted(os.listdir(OUTPUT_DIR)))

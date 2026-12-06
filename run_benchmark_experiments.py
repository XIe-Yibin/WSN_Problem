"""
DRO-WSN Benchmark Experiments
=============================
Reference: BendersDecomposition-master (Pramesh Kumar) for gurobipy patterns:
  - bendersClassic.py: classic single-cut Benders
  - bendersDisaggregatedCuts.py: multi-cut per time period
  - bendersClassicWithCallBackLazy.py: lazy constraint callback
  - bendersMultipleCuts.py: multiple cuts from pool solutions

Implements 3 Benders variants for the DRO-WSN paper:
  1. Classic Benders (baseline)       - single η variable, single cut per iteration
  2. Multi-cut Benders                - η_t per time period, disaggregated cuts (paper §A.3)
  3. Full accelerated Benders         - multi-cut + valid inequalities + lazy callback (paper's contribution)
"""

import numpy as np
import time, os, sys, json
from gurobipy import *
import matplotlib.pyplot as plt

np.set_printoptions(precision=4, suppress=True)

# ============================================================
# 1. WSN Problem Builder
# ============================================================

def build_4node_wsn(T=2):
    """Build the 4-node WSN instance (same as WSN_main.ipynb)"""
    G = np.array([[-1,0,0],[1,-1,0],[0,1,-1],[0,0,1]])
    N, N_R, N_J, N_T = [0,1,2,3], [0], [1,2], [3]
    L, L_U, L_P, L_V = [0,1,2], [0], [1], [2]
    num_N, num_L = len(N), len(L)
    
    # Physical parameters
    Q_R_bar_max = 20
    H_R_bar_val = 0.0
    H_T_bar_max = 20.0
    S_Tank = 1.0  # tank bottom area (simplified)
    Delta = 1.0   # time step
    
    q_min = np.array([3.0, 0.0, 0.0])
    q_max = np.array([7.0, 10.0, 10.0])
    h_min_node = np.array([-50.0, 0.0, 0.0, 0.0])
    h_max_node = np.array([50.0, 100.0, 100.0, 100.0])
    
    H_T_init = 0.0
    Omega_M_init = np.array([0, 1, 0])  # pipe on initially
    
    # Demand data
    np.random.seed(1)
    mu = np.zeros((num_N, T))
    for i in N_T:
        mu[i, :] = np.random.uniform(4, 6, T).round(3)
    
    d_max = np.zeros((num_N, T))
    for i in N_T:
        d_max[i, :] = 7.0
    
    # Linearization coefficients (pump: g(q)=1/3*q²+0.2*q-16/3, pipe: g(q)=0.0005*q², valve: g(q)=0)
    # Use q=1 for initial nominal flow
    q_nominal = np.array([[1.0]*T, [1.0]*T, [1.0]*T])
    
    def g_func(edge_idx, q_val):
        if edge_idx in L_U:  # pump
            return 1/3 * q_val**2 + 0.2 * q_val - 16/3
        elif edge_idx in L_P:  # pipe
            return 0.0005 * q_val**2
        else:  # valve
            return 0.0
    
    B_tilde_list = np.zeros((num_L, T))
    b_tilde_list = np.zeros((num_L, T))
    for t in range(T):
        for i in range(num_L):
            q_nom = q_nominal[i, t]
            if abs(q_nom) > 1e-10:
                B_tilde_list[i, t] = (g_func(i, q_nom) - g_func(i, 0.0)) / q_nom
                b_tilde_list[i, t] = g_func(i, 0.0)
            else:
                B_tilde_list[i, t] = 0.0
                b_tilde_list[i, t] = g_func(i, 0.0)
    
    # Store the g_func for re-linearization
    def g_func_4node(edge_idx, q_val):
        if edge_idx in L_U:  # pump
            return 1/3 * q_val**2 + 0.2 * q_val - 16/3
        elif edge_idx in L_P:  # pipe
            return 0.0005 * q_val**2
        else:  # valve
            return 0.0
    
    problem_data = {
        'name': '4node_WSN',
        'G': G, 'N_R': set(N_R), 'N_T': set(N_T), 'N_J': set(N_J),
        'L_U': set(L_U), 'L_P': set(L_P), 'L_V': set(L_V),
        'num_N': num_N, 'num_L': num_L, 'T': T,
        'q_min': q_min, 'q_max': q_max,
        'h_min_node': h_min_node, 'h_max_node': h_max_node,
        'H_R_bar_val': H_R_bar_val, 'H_T_bar_max': H_T_bar_max,
        'H_T_init': H_T_init, 'Omega_M_init': Omega_M_init,
        'mu': mu, 'd_max': d_max,
        'B_tilde_list': B_tilde_list, 'b_tilde_list': b_tilde_list,
        'S_Tank': S_Tank, 'Delta': Delta,
        'cost_c_R': np.array([0.003, 0, 0, 0]),
        'cost_c_T': np.array([0, 0, 0, 4]),
        'cost_c_M': np.array([0.5, 0, 0.1]),
        'cost_c_1': np.array([0.12, 0, 0]),
        'cost_c_2': np.array([2, 2, 2, 2]),
        'cost_c_3': np.array([5000, 5000, 5000, 5000]),
        'M_big': 500.0,
        '_g_func_4node': g_func_4node,
        'q_normal': q_nominal,
    }
    return problem_data


def build_anytown_benchmark(T=4):
    """Build Anytown benchmark (25 nodes, 46 links) from saved instance files"""
    INST_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'instance', 'anytown')
    
    G = np.load(os.path.join(INST_DIR, 'G.npy'))
    N_R = set(np.load(os.path.join(INST_DIR, 'node_types_R.npy')).tolist())
    N_J = set(np.load(os.path.join(INST_DIR, 'node_types_J.npy')).tolist())
    N_T = set(np.load(os.path.join(INST_DIR, 'node_types_T.npy')).tolist())
    L_U_list = np.load(os.path.join(INST_DIR, 'edge_types_U.npy')).tolist()
    L_P_list = np.load(os.path.join(INST_DIR, 'edge_types_P.npy')).tolist()
    L_V_list = np.load(os.path.join(INST_DIR, 'edge_types_V.npy')).tolist()
    
    d_dro = np.load(os.path.join(INST_DIR, 'd_dro.npy'))
    q_min = np.load(os.path.join(INST_DIR, 'q_min_dro.npy'))
    q_max = np.load(os.path.join(INST_DIR, 'q_max_dro.npy'))
    h_min_dro = np.load(os.path.join(INST_DIR, 'h_min_dro.npy'))
    h_max_dro = np.load(os.path.join(INST_DIR, 'h_max_dro.npy'))
    H_R_bar_dro = np.load(os.path.join(INST_DIR, 'H_R_bar_dro.npy'))
    H_T_init_dro = np.load(os.path.join(INST_DIR, 'H_T_init_dro.npy'))
    H_T_bar_max_dro = np.load(os.path.join(INST_DIR, 'H_T_bar_max_dro.npy'))
    omega_init = np.load(os.path.join(INST_DIR, 'omega_init.npy'))
    
    num_N, num_L = G.shape
    
    # Load pump and pipe coefficients for linearization
    kappa_U = np.load(os.path.join(INST_DIR, 'kappa_U.npy'))
    r_P = np.load(os.path.join(INST_DIR, 'r_P.npy'))
    r_V = np.load(os.path.join(INST_DIR, 'r_V.npy'))
    
    # Real G_Fun secant linearization (same as run_anytown_dro.py)
    def g_func(edge_idx, q_val):
        """Head-loss (positive) or pump head-gain (negative in DRO convention)."""
        if edge_idx in L_P_list:  # pipe: g(q) = r * q^2
            return r_P[edge_idx] * q_val ** 2
        elif edge_idx in L_V_list:  # valve: g(q) = r * q^2
            return r_V[edge_idx] * q_val ** 2
        elif edge_idx in L_U_list:  # pump: g(q) = k2*q^2 + k1*q + k0, DRO: positive=head loss
            k2, k1, k0 = kappa_U[edge_idx, :]
            return -(k2 * q_val ** 2 + k1 * q_val + k0)
        return 0.0
    
    # Nominal flow at 40% of max (50% for pumps)
    q_normal = 0.4 * q_max
    for eid in L_U_list:
        q_normal[eid] = 0.5 * q_max[eid]
    q_normal[q_normal < 1e-10] = 0.1  # avoid zero
    
    B_tilde_list = np.zeros((num_L, T))
    b_tilde_list = np.zeros((num_L, T))
    for t in range(T):
        for i in range(num_L):
            q_nom = q_normal[i]
            if abs(q_nom) > 1e-10:
                g_nom = g_func(i, q_nom)
                g_0 = g_func(i, 0.0)
                B_tilde_list[i, t] = (g_nom - g_0) / q_nom
                b_tilde_list[i, t] = g_0
            else:
                B_tilde_list[i, t] = 0.0
                b_tilde_list[i, t] = g_func(i, 0.0)
    
    print(f"  Anytown B_tilde range: [{B_tilde_list.min():.4e}, {B_tilde_list.max():.4e}]")
    print(f"  Anytown b_tilde range: [{b_tilde_list.min():.4e}, {b_tilde_list.max():.4e}]")
    
    # Use only rows with demand data
    mu = np.copy(d_dro)
    
    # Store g_func coefficients and L types for later re-linearization
    L_U_set = set(L_U_list)
    L_P_set = set(L_P_list)
    L_V_set = set(L_V_list)
    
    # External g_func for re-linearization (uses stored coefficients)
    def g_func_ext(edge_idx, q_val, kU, rP, rV, lu_set, lp_set, lv_set):
        if edge_idx in lp_set:
            return rP[edge_idx] * q_val ** 2
        elif edge_idx in lv_set:
            return rV[edge_idx] * q_val ** 2
        elif edge_idx in lu_set:
            k2, k1, k0 = kU[edge_idx, :]
            return -(k2 * q_val ** 2 + k1 * q_val + k0)
        return 0.0
    
    problem_data = {
        'name': f'Anytown_T{T}',
        'G': G, 'N_R': N_R, 'N_T': N_T, 'N_J': N_J,
        'L_U': L_U_set, 'L_P': L_P_set, 'L_V': L_V_set,
        'num_N': num_N, 'num_L': num_L, 'T': T,
        'q_min': q_min, 'q_max': q_max,
        'h_min_node': h_min_dro, 'h_max_node': h_max_dro,
        'H_R_bar_val': H_R_bar_dro, 'H_T_bar_max': H_T_bar_max_dro,
        'H_T_init': H_T_init_dro, 'Omega_M_init': omega_init.flatten(),
        'mu': mu[:, :T] if mu.shape[1] >= T else np.tile(mu, (1, T//mu.shape[1]+1))[:,:T],
        'd_max': mu[:, :T] if mu.shape[1] >= T else np.tile(mu, (1, T//mu.shape[1]+1))[:,:T],
        'B_tilde_list': B_tilde_list[:, :T], 'b_tilde_list': b_tilde_list[:, :T],
        'S_Tank': 1.0, 'Delta': 1.0,
        'cost_c_R': np.array([1.0]*num_N),
        'cost_c_T': np.array([1.5]*num_N),
        'cost_c_M': np.array([10.0]*num_L),
        'cost_c_1': np.array([3.0]*num_L),
        'cost_c_2': np.array([2.0]*num_N),
        'cost_c_3': np.array([0.0 if i in N_R else 100.0 for i in range(num_N)]),
        'M_big': 500.0,
        # For re-linearization
        '_kappa_U': kappa_U, '_r_P': r_P, '_r_V': r_V,
        '_g_func_ext': g_func_ext,
        'q_normal': q_normal,
    }
    return problem_data


def build_anytown_tree_benchmark(T=4):
    """Build Anytown TREE version (spanning tree from BFS, 24 links for 25 nodes).
    
    Uses BFS from the reservoir to extract a spanning tree from the looped
    Anytown network. This converts the 46-link looped network to a 24-link
    radial network, eliminating the direction-dependency issues of the 
    secant linearization in looped networks.
    """
    INST_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'instance', 'anytown_tree')
    
    G = np.load(os.path.join(INST_DIR, 'G.npy'))
    N_R = set(np.load(os.path.join(INST_DIR, 'node_types_R.npy')).tolist())
    N_J = set(np.load(os.path.join(INST_DIR, 'node_types_J.npy')).tolist())
    N_T = set(np.load(os.path.join(INST_DIR, 'node_types_T.npy')).tolist())
    L_U_list = np.load(os.path.join(INST_DIR, 'edge_types_U.npy')).tolist()
    L_P_list = np.load(os.path.join(INST_DIR, 'edge_types_P.npy')).tolist()
    L_V_list = np.load(os.path.join(INST_DIR, 'edge_types_V.npy')).tolist()
    
    d_dro = np.load(os.path.join(INST_DIR, 'd_dro.npy'))
    q_min = np.load(os.path.join(INST_DIR, 'q_min_dro.npy'))
    q_max = np.load(os.path.join(INST_DIR, 'q_max_dro.npy'))
    h_min_dro = np.load(os.path.join(INST_DIR, 'h_min_dro.npy'))
    h_max_dro = np.load(os.path.join(INST_DIR, 'h_max_dro.npy'))
    H_R_bar_dro = np.load(os.path.join(INST_DIR, 'H_R_bar_dro.npy'))
    H_T_init_dro = np.load(os.path.join(INST_DIR, 'H_T_init_dro.npy'))
    H_T_bar_max_dro = np.load(os.path.join(INST_DIR, 'H_T_bar_max_dro.npy'))
    omega_init = np.load(os.path.join(INST_DIR, 'omega_init.npy'))
    
    num_N, num_L = G.shape
    
    kappa_U = np.load(os.path.join(INST_DIR, 'kappa_U.npy'))
    r_P = np.load(os.path.join(INST_DIR, 'r_P.npy'))
    r_V = np.load(os.path.join(INST_DIR, 'r_V.npy'))
    
    # Same linearization logic as build_anytown_benchmark
    def g_func(edge_idx, q_val):
        if edge_idx in L_P_list:
            return r_P[edge_idx] * q_val ** 2
        elif edge_idx in L_V_list:
            return r_V[edge_idx] * q_val ** 2
        elif edge_idx in L_U_list:
            k2, k1, k0 = kappa_U[edge_idx, :]
            return -(k2 * q_val ** 2 + k1 * q_val + k0)
        return 0.0
    
    q_normal = 0.4 * q_max
    for eid in L_U_list:
        q_normal[eid] = 0.5 * q_max[eid]
    q_normal[q_normal < 1e-10] = 0.1
    
    B_tilde_list = np.zeros((num_L, T))
    b_tilde_list = np.zeros((num_L, T))
    for t in range(T):
        for i in range(num_L):
            q_nom = q_normal[i]
            if abs(q_nom) > 1e-10:
                g_nom = g_func(i, q_nom)
                g_0 = g_func(i, 0.0)
                B_tilde_list[i, t] = (g_nom - g_0) / q_nom
                b_tilde_list[i, t] = g_0
            else:
                B_tilde_list[i, t] = 0.0
                b_tilde_list[i, t] = g_func(i, 0.0)
    
    mu = np.copy(d_dro)
    
    L_U_set = set(L_U_list)
    L_P_set = set(L_P_list)
    L_V_set = set(L_V_list)
    
    def g_func_ext(edge_idx, q_val, kU, rP, rV, lu_set, lp_set, lv_set):
        if edge_idx in lp_set:
            return rP[edge_idx] * q_val ** 2
        elif edge_idx in lv_set:
            return rV[edge_idx] * q_val ** 2
        elif edge_idx in lu_set:
            k2, k1, k0 = kU[edge_idx, :]
            return -(k2 * q_val ** 2 + k1 * q_val + k0)
        return 0.0
    
    problem_data = {
        'name': f'AnytownTree_T{T}',
        'G': G, 'N_R': N_R, 'N_T': N_T, 'N_J': N_J,
        'L_U': L_U_set, 'L_P': L_P_set, 'L_V': L_V_set,
        'num_N': num_N, 'num_L': num_L, 'T': T,
        'q_min': q_min, 'q_max': q_max,
        'h_min_node': h_min_dro, 'h_max_node': h_max_dro,
        'H_R_bar_val': H_R_bar_dro, 'H_T_bar_max': H_T_bar_max_dro,
        'H_T_init': H_T_init_dro, 'Omega_M_init': omega_init.flatten(),
        'mu': mu[:, :T] if mu.shape[1] >= T else np.tile(mu, (1, T//mu.shape[1]+1))[:,:T],
        'd_max': mu[:, :T] if mu.shape[1] >= T else np.tile(mu, (1, T//mu.shape[1]+1))[:,:T],
        'B_tilde_list': B_tilde_list[:, :T], 'b_tilde_list': b_tilde_list[:, :T],
        'S_Tank': 1.0, 'Delta': 1.0,
        'cost_c_R': np.array([1.0]*num_N),
        'cost_c_T': np.array([1.5]*num_N),
        'cost_c_M': np.array([10.0]*num_L),
        'cost_c_1': np.array([3.0]*num_L),
        'cost_c_2': np.array([2.0]*num_N),
        'cost_c_3': np.array([0.0 if i in N_R else 100.0 for i in range(num_N)]),
        'M_big': 500.0,
        '_kappa_U': kappa_U, '_r_P': r_P, '_r_V': r_V,
        '_g_func_ext': g_func_ext,
        'q_normal': q_normal,
    }
    return problem_data


def build_anytown_tank_tree_benchmark(T=4):
    """Build Anytown Tree benchmark with demand at tank nodes (not junctions).
    
    Precondition: Run create_tank_demand_tree.py first to generate instance data.
    
    The network is a spanning tree from BFS, G matrix fixed for parent→child
    flow direction, and all junction demand aggregated to the nearest tank.
    """
    INST_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'instance', 'anytown_tank_tree')
    
    G = np.load(os.path.join(INST_DIR, 'G.npy'))
    N_R = set(np.load(os.path.join(INST_DIR, 'node_types_R.npy')).tolist())
    N_J = set(np.load(os.path.join(INST_DIR, 'node_types_J.npy')).tolist())
    N_T = set(np.load(os.path.join(INST_DIR, 'node_types_T.npy')).tolist())
    L_U_list = np.load(os.path.join(INST_DIR, 'edge_types_U.npy')).tolist()
    L_P_list = np.load(os.path.join(INST_DIR, 'edge_types_P.npy')).tolist()
    L_V_list = np.load(os.path.join(INST_DIR, 'edge_types_V.npy')).tolist()
    
    d_dro = np.load(os.path.join(INST_DIR, 'd_dro.npy'))
    q_min = np.load(os.path.join(INST_DIR, 'q_min_dro.npy'))
    q_max = np.load(os.path.join(INST_DIR, 'q_max_dro.npy'))
    h_min_dro = np.load(os.path.join(INST_DIR, 'h_min_dro.npy'))
    h_max_dro = np.load(os.path.join(INST_DIR, 'h_max_dro.npy'))
    H_R_bar_dro = np.load(os.path.join(INST_DIR, 'H_R_bar_dro.npy'))
    H_T_init_dro = np.load(os.path.join(INST_DIR, 'H_T_init_dro.npy'))
    H_T_bar_max_dro = np.load(os.path.join(INST_DIR, 'H_T_bar_max_dro.npy'))
    omega_init = np.load(os.path.join(INST_DIR, 'omega_init.npy'))
    
    num_N, num_L = G.shape
    
    kappa_U = np.load(os.path.join(INST_DIR, 'kappa_U.npy'))
    r_P = np.load(os.path.join(INST_DIR, 'r_P.npy'))
    r_V = np.load(os.path.join(INST_DIR, 'r_V.npy'))
    
    def g_func(edge_idx, q_val):
        if edge_idx in L_P_list:
            return r_P[edge_idx] * q_val ** 2
        elif edge_idx in L_V_list:
            return r_V[edge_idx] * q_val ** 2
        elif edge_idx in L_U_list:
            k2, k1, k0 = kappa_U[edge_idx, :]
            return -(k2 * q_val ** 2 + k1 * q_val + k0)
        return 0.0
    
    q_normal = 0.4 * q_max
    for eid in L_U_list:
        q_normal[eid] = 0.5 * q_max[eid]
    q_normal[q_normal < 1e-10] = 0.1
    
    B_tilde_list = np.zeros((num_L, T))
    b_tilde_list = np.zeros((num_L, T))
    for t in range(T):
        for i in range(num_L):
            q_nom = q_normal[i]
            if abs(q_nom) > 1e-10:
                g_nom = g_func(i, q_nom)
                g_0 = g_func(i, 0.0)
                B_tilde_list[i, t] = (g_nom - g_0) / q_nom
                b_tilde_list[i, t] = g_0
            else:
                B_tilde_list[i, t] = 0.0
                b_tilde_list[i, t] = g_func(i, 0.0)
    
    mu = np.copy(d_dro)
    
    L_U_set = set(L_U_list)
    L_P_set = set(L_P_list)
    L_V_set = set(L_V_list)
    
    def g_func_ext(edge_idx, q_val, kU, rP, rV, lu_set, lp_set, lv_set):
        if edge_idx in lp_set:
            return rP[edge_idx] * q_val ** 2
        elif edge_idx in lv_set:
            return rV[edge_idx] * q_val ** 2
        elif edge_idx in lu_set:
            k2, k1, k0 = kU[edge_idx, :]
            return -(k2 * q_val ** 2 + k1 * q_val + k0)
        return 0.0
    
    problem_data = {
        'name': f'AnytownTankTree_T{T}',
        'G': G, 'N_R': N_R, 'N_T': N_T, 'N_J': N_J,
        'L_U': L_U_set, 'L_P': L_P_set, 'L_V': L_V_set,
        'num_N': num_N, 'num_L': num_L, 'T': T,
        'q_min': q_min, 'q_max': q_max,
        'h_min_node': h_min_dro, 'h_max_node': h_max_dro,
        'H_R_bar_val': H_R_bar_dro, 'H_T_bar_max': H_T_bar_max_dro,
        'H_T_init': H_T_init_dro, 'Omega_M_init': omega_init.flatten(),
        'mu': mu[:, :T] if mu.shape[1] >= T else np.tile(mu, (1, T//mu.shape[1]+1))[:,:T],
        'd_max': mu[:, :T] if mu.shape[1] >= T else np.tile(mu, (1, T//mu.shape[1]+1))[:,:T],
        'B_tilde_list': B_tilde_list[:, :T], 'b_tilde_list': b_tilde_list[:, :T],
        'S_Tank': 1.0, 'Delta': 1.0,
        'cost_c_R': np.array([1.0 if i in N_R else 0.0 for i in range(num_N)]),
        'cost_c_T': np.array([1.5 if i in N_T else 0.0 for i in range(num_N)]),
        'cost_c_M': np.array([10.0]*num_L),
        'cost_c_1': np.array([3.0]*num_L),
        'cost_c_2': np.array([2.0]*num_N),
        'cost_c_3': np.array([0.0 if i in N_R else 100.0 for i in range(num_N)]),
        'M_big': 500.0,
        '_kappa_U': kappa_U, '_r_P': r_P, '_r_V': r_V,
        '_g_func_ext': g_func_ext,
        'q_normal': q_normal,
    }
    return problem_data


# ============================================================
# 2. Benders Solvers (Direct gurobipy implementation)
# ============================================================
# Reference pattern: bendersClassic.py from BendersDecomposition-master
# Uses gurobipy.Model() directly (not cvxpy) for both master and subproblem

class WSNBendersBase:
    """Base Benders solver for DRO-WSN"""
    def __init__(self, data, verbose=0):
        self.data = data
        self.verbose = verbose
        self._build_matrices()
        
        # Benders tracking
        self.optimality_cuts = []  # list of dual solutions
        self.feasibility_cuts = []
        self.LB = -float('inf')
        self.UB = float('inf')
        self.iteration_log = []  # (iter, LB, UB, gap, time)
        
    @staticmethod
    def _to_lin(expr):
        """Convert MLinExpr/MVar to scalar LinExpr for cbLazy (which doesn't accept MLinExpr).
        
        Gurobi's cbLazy() requires LinExpr; numpy_array @ MVar produces MLinExpr.
        This helper extracts elements and returns a scalar LinExpr.
        Handles: MLinExpr (0-d -> item(), multi-dim -> quicksum), MVar, float, ndarray.
        """
        if isinstance(expr, MLinExpr):
            if expr.ndim == 0:
                return expr.item()  # returns LinExpr for 0-d MLinExpr
            return quicksum(expr)   # iterate and sum for multi-dim
        if isinstance(expr, MVar):
            return quicksum(expr)
        return expr

    def _build_matrices(self):
        """Build constraint matrices A, B, b for the two-stage formulation"""
        d = self.data
        self.N_R, self.N_T, self.N_J = d['N_R'], d['N_T'], d['N_J']
        self.L_U, self.L_P, self.L_V = d['L_U'], d['L_P'], d['L_V']
        num_N, num_L, T = d['num_N'], d['num_L'], d['T']
        G, M_big = d['G'], d['M_big']
        
        # Identity/indicator matrices
        I_R = np.zeros((num_N, num_N))
        for i in d['N_R']: I_R[i, i] = 1
        I_T = np.zeros((num_N, num_N))
        for i in d['N_T']: I_T[i, i] = 1
        I_J = np.zeros((num_N, num_N))
        for i in d['N_J']: I_J[i, i] = 1
        
        O_nn = np.zeros((num_N, num_N))
        O_nl = np.zeros((num_N, num_L))
        O_ln = np.zeros((num_L, num_N))
        O_ll = np.zeros((num_L, num_L))
        I_l = np.eye(num_L)  # identity for link dimension (omega part of B)
        I_N_sign = np.diag([-1.0 if i in d['N_R'] else 1.0 for i in range(num_N)])  # sign for L_Q
        I_n = np.eye(num_N)
        
        Ny = num_N + num_N + num_L  # L_Q + H_T + omega
        
        # Flow conservation: G*q + I_T*zeta - I_N_sign*L_Q = d
        self.Ax_eq1 = np.hstack([G, O_nn, I_n])  # [q; h; zeta]
        self.By_eq1 = np.hstack([-I_N_sign, O_nn, O_nl])  # [L_Q; H_T; omega]
        self.b_eq1_template = d['mu'].T  # shape (T, num_N)
        
        # H_R constraint: I_R*h = H_R_bar (use helper for scalar/array handling)
        self.Ax_eq2 = np.hstack([O_nl, I_R, O_nn])
        self.By_eq2 = np.zeros((num_N, Ny))
        self.b_eq2 = np.array([self._h_r_bar_rhs(i) for i in range(num_N)])
        
        # H_T constraint: I_T*h - I_T*H_T = 0
        self.Ax_eq3 = np.hstack([O_nl, I_T, O_nn])
        self.By_eq3 = np.hstack([O_nn, -I_T, O_nl])
        self.b_eq3 = np.zeros(num_N)
        
        # Energy conservation (per t): B_t*q + G.T*h + M*(1-omega) >= -b_t  → rewritten as ≤ form
        # Ax: B_t*q + G.T*h + 0*zeta
        By_41 = np.hstack([O_ln, O_ln, -M_big * I_l])  # -M_big*omega on LHS
        self.Ax_neq1_per_t = [np.hstack([np.diag(d['B_tilde_list'][:,t]), G.T, O_ln]) for t in range(T)]
        self.By_neq1 = By_41
        self.b_neq1_per_t = [-d['b_tilde_list'][i, t] for t in range(T)]
        
        # Negative energy: -B_t*q - G.T*h + M*(1-omega) >= b_t
        self.Ax_neq2_per_t = [-np.hstack([np.diag(d['B_tilde_list'][:,t]), G.T, O_ln]) for t in range(T)]
        self.By_neq2 = By_41
        self.b_neq2_per_t = [d['b_tilde_list'][i, t] for t in range(T)]
        
        # q <= q_max * omega
        self.Ax_neq3 = np.hstack([I_l, O_ln, O_ln])
        self.By_neq3 = np.hstack([O_ln, O_ln, -np.diag(d['q_max'])])
        self.b_neq3 = np.zeros(num_L)
        
        # h <= h_max
        self.Ax_neq4 = np.hstack([O_nl, I_n, O_nn])
        self.By_neq4 = np.zeros((num_N, num_N + num_N + num_L))
        self.b_neq4 = d['h_max_node']
        
        # zeta <= d (shortage limit)
        # This depends on d which varies per t, handled in subproblem
        
        # q >= q_min * omega
        self.Ax_neq5 = np.hstack([-I_l, O_ln, O_ln])
        self.By_neq5 = np.hstack([O_ln, O_ln, np.diag(d['q_min'])])
        self.b_neq5 = np.zeros(num_L)
        
        # h >= 0, zeta >= 0 handled via lb
        
        self.Nx = num_L + num_N + num_N  # q, h, zeta
        self.Ny = num_N + num_N + num_L   # L_Q, H_T, omega
        
    def _get_y_from_solution(self, L_Q, H_T, omega):
        """Pack first-stage decision dict into y vector"""
        return {
            'L_Q': L_Q, 'H_T': H_T, 'Omega_M': omega
        }
    
    def _h_r_bar_rhs(self, i):
        """Get H_R_bar value for node i (handles scalar or array)."""
        val = self.data.get('H_R_bar_val', self.data.get('H_R_bar', 0.0))
        if np.isscalar(val):
            return val if i in self.data['N_R'] else 0.0
        else:
            return val[i] if i in self.data['N_R'] else 0.0
    
    def _make_initial_y(self, pumps_on=True):
        """Create feasible initial y.
        
        Strategy:
        - pumps_on=True: all pumps ON (ensures water can flow from reservoir to network)
        - pumps_on=False: all pumps OFF (demand met by shortage zeta)
        - pipes always ON, valves OFF
        """
        d = self.data
        T, num_N, num_L = d['T'], d['num_N'], d['num_L']
        L_Q = np.zeros((num_N, T))
        H_T_init = d['H_T_init']
        if np.isscalar(H_T_init):
            H_T = np.ones((num_N, T)) * H_T_init
        else:
            H_T = np.tile(H_T_init.reshape(-1, 1), (1, T))
        # Pipes ON, valves OFF
        omega = np.ones((num_L, T))
        for i in d['L_V']:
            omega[i, :] = 0
        if not pumps_on:
            # Pumps OFF → all demand satisfied by shortage
            for i in d['L_U']:
                omega[i, :] = 0
        else:
            # Pumps ON → pumps at 50% capacity nominal
            pass
        # Tank supply: if tank demand is negative (supplying), set L_Q
        for i in d['N_T']:
            L_Q[i, :] = np.maximum(0, -d['mu'][i, :])
        return L_Q, H_T, omega
    
    def _sp_switch_cost(self, omega, t):
        """Switching cost: |omega_t - omega_{t-1}| (as numpy, used for UB)."""
        d = self.data
        if t == 0:
            return np.abs(omega[:, t] - d['Omega_M_init'])
        return np.abs(omega[:, t] - omega[:, t-1])
    
    def _add_switching_cost(self, m, omega, T):
        """Linearize |omega_t - omega_{t-1}| with auxiliary vars z_{i,t}.
        Returns (z_vars, z_cost_expr) where z_vars is {t: MVar} 
        and z_cost_expr is sum(cost_c_M[i] * z_{i,t}).
        """
        d = self.data
        num_L = d['num_L']
        cost_c_M = d['cost_c_M']
        omega_init = d.get('Omega_M_init', np.zeros(num_L))
        
        # z_{i,t} = |omega_{i,t} - omega_{i,t-1}|
        z = {t: m.addMVar(num_L, lb=0, name=f"z_{t}") for t in range(T)}
        
        for t in range(T):
            if t == 0:
                m.addConstr(z[t] >= omega[:, t] - omega_init, name=f"switch_pos_t{t}")
                m.addConstr(z[t] >= omega_init - omega[:, t], name=f"switch_neg_t{t}")
            else:
                m.addConstr(z[t] >= omega[:, t] - omega[:, t-1], name=f"switch_pos_t{t}")
                m.addConstr(z[t] >= omega[:, t-1] - omega[:, t], name=f"switch_neg_t{t}")
        
        z_cost = quicksum(cost_c_M[i] * z[t][i] for t in range(T) for i in range(num_L))
        return z, z_cost
    
    def _build_benders_cut(self, m, dual_sol, A_diag, L_Q, H_T, omega):
        """Build Benders cut expression from dual solution.
        
        For each constraint A*x + B*y =/<= b, dual ν contributes νᵀ(b - B*y).
        Returns a list of (eta_t, cut_expr) tuples for multi-cut, or
        a single (eta, cut_sum) for single-cut.
        """
        d = self.data
        T = d['T']
        cuts = []
        for t in range(T):
            ds = dual_sol[t]
            # γ₁ᵀ(A_diag·L_Q + μ) — eq1: flow conservation
            term1 = ds['gamma_1'] @ (A_diag * L_Q[:, t] + d['mu'][:, t])
            # γ₂ᵀH_R_bar — eq2: reservoir head
            term2 = ds['gamma_2'] @ np.array([self._h_r_bar_rhs(i) for i in range(d['num_N'])])
            # γ₃ᵀ(I_T@H_T) — eq3 applies only to tank nodes (B*y = -I_T*H_T, so b-B*y = I_T*H_T)
            I_T_diag = np.array([1.0 if i in d['N_T'] else 0.0 for i in range(d['num_N'])])
            term3 = ds['gamma_3'] @ (I_T_diag * H_T[:, t])
            # γ₄ᵀ(M·(1-ω) - b_tilde) — neq4: energy upper
            term4 = ds['gamma_4'] @ (d['M_big'] * (1 - omega[:, t]) - d['b_tilde_list'][:, t])
            # γ₅ᵀ(M·(1-ω) + b_tilde) — neq5: energy lower
            term5 = ds['gamma_5'] @ (d['M_big'] * (1 - omega[:, t]) + d['b_tilde_list'][:, t])
            # γ₆ᵀ(q_max·ω) — neq6: flow upper bound (q <= q_max·ω, b=0, B=-q_max)
            term6 = ds['gamma_6'] @ (np.diag(d['q_max']) @ omega[:, t])
            # γ₇ᵀh_max — neq7: head upper bound (h <= h_max, b=h_max, B=0)
            term7 = ds['gamma_7'] @ d['h_max_node']
            # γ₈ᵀμ — neq8: shortage limit (zeta <= μ, b=μ, B=0)
            term8 = ds['gamma_8'] @ d['mu'][:, t]
            # γ₉ᵀ(-q_min·ω) = -γ₉ᵀ(q_min·ω) — neq9: flow lower bound (-q + q_min·ω <= 0, b=0, B=q_min)
            term9 = ds['gamma_9'] @ (-np.diag(d['q_min']) @ omega[:, t])
            
            cut_val = term1 + term2 + term3 + term4 + term5 + term6 + term7 + term8 + term9
            cuts.append(cut_val)
        return cuts
    
    def solve_subproblem_gurobi(self, y_dict):
        """Solve second-stage LP using gurobipy (reference: bendersClassic.py pattern)"""
        d = self.data
        T = d['T']
        num_N, num_L = d['num_N'], d['num_L']
        
        # Helper matrices (computed locally to avoid scope issues)
        G = d['G']
        I_R_mat = np.zeros((num_N, num_N))
        for i in d['N_R']: I_R_mat[i, i] = 1
        I_T_mat = np.zeros((num_N, num_N))
        for i in d['N_T']: I_T_mat[i, i] = 1
        I_J_mat = np.zeros((num_N, num_N))
        for i in d['N_J']: I_J_mat[i, i] = 1
        # Flow sign: +1 for all nodes except reservoir (-1 since water EXITS reservoir)
        I_l_mat = np.diag([-1.0 if i in d['N_R'] else 1.0 for i in range(num_N)])
        # Shortage allowed at all demand nodes (not just tanks)
        I_demand = np.eye(num_N)  # all nodes can have shortage
        
        m = Model("subproblem")
        m.Params.OutputFlag = 0
        m.Params.InfUnbdInfo = 1
        m.Params.DualReductions = 0
        
        # Variables: q(num_L,T), h(num_N,T), zeta(num_N,T)
        q = m.addMVar((num_L, T), lb=0, name="q")
        h = m.addMVar((num_N, T), lb=0, name="h")
        zeta = m.addMVar((num_N, T), lb=0, name="zeta")
        
        # Extract first-stage solution
        L_Q = y_dict['L_Q']
        H_T = y_dict['H_T']
        omega = y_dict['Omega_M']
        
        # Build reservoir RHS (handle scalar or array H_R_bar_val)
        H_R_bar_val = d.get('H_R_bar_val', d.get('H_R_bar', 0.0))
        if np.isscalar(H_R_bar_val):
            h_rhs_res = np.array([H_R_bar_val if i in d['N_R'] else 0 for i in range(num_N)])
        else:
            h_rhs_res = np.array([H_R_bar_val[i] if i in d['N_R'] else 0 for i in range(num_N)])
        
        constraints_per_t = {}
        for t in range(T):
            ct = {}
            # Eq1: Flow conservation (shortage zeta allowed at all demand nodes)
            ct['eq1'] = m.addConstr(
                G @ q[:, t] + I_demand @ zeta[:, t] - I_l_mat @ L_Q[:, t] == d['mu'][:, t],
                name=f"eq1_t{t}"
            )
            # Eq2: Reservoir head
            ct['eq2'] = m.addConstr(
                I_R_mat @ h[:, t] == h_rhs_res,
                name=f"eq2_t{t}"
            )
            # Eq3: Tank head constraint
            ct['eq3'] = m.addConstr(
                I_T_mat @ h[:, t] - I_T_mat @ H_T[:, t] == 0,
                name=f"eq3_t{t}"
            )
            # Neq4: Energy conservation (upper)
            ct['neq4'] = m.addConstr(
                np.diag(d['B_tilde_list'][:, t]) @ q[:, t] + d['G'].T @ h[:, t] 
                <= -d['b_tilde_list'][:, t] + d['M_big'] * (1 - omega[:, t]),
                name=f"neq4_t{t}"
            )
            # Neq5: Energy conservation (lower)
            ct['neq5'] = m.addConstr(
                -np.diag(d['B_tilde_list'][:, t]) @ q[:, t] - d['G'].T @ h[:, t]
                <= d['b_tilde_list'][:, t] + d['M_big'] * (1 - omega[:, t]),
                name=f"neq5_t{t}"
            )
            # Neq6: Flow upper bound
            ct['neq6'] = m.addConstr(
                q[:, t] <= np.diag(d['q_max']) @ omega[:, t],
                name=f"neq6_t{t}"
            )
            # Neq7: Head upper bound
            ct['neq7'] = m.addConstr(
                h[:, t] <= d['h_max_node'],
                name=f"neq7_t{t}"
            )
            # Neq8: Shortage limit zeta <= d (= mu for DP)
            ct['neq8'] = m.addConstr(
                zeta[:, t] <= d['mu'][:, t],
                name=f"neq8_t{t}"
            )
            # Neq9: Flow lower bound
            ct['neq9'] = m.addConstr(
                -q[:, t] <= -np.diag(d['q_min']) @ omega[:, t],
                name=f"neq9_t{t}"
            )
            constraints_per_t[t] = ct
        
        # Objective: cost_c_1*q + cost_c_2*h + cost_c_3*zeta
        obj = sum(
            d['cost_c_1'] @ q[:, t] + d['cost_c_2'] @ h[:, t] + d['cost_c_3'] @ zeta[:, t]
            for t in range(T)
        )
        # Add first-stage costs (for correct UB)
        obj_first = sum(
            d['cost_c_R'] @ L_Q[:, t] + d['cost_c_T'] @ H_T[:, t]
            + d['cost_c_M'] @ np.abs(omega[:, t] - (d['Omega_M_init'] if t == 0 else omega[:, t-1]))
            for t in range(T)
        )
        
        m.setObjective(obj, GRB.MINIMIZE)
        m.optimize()
        
        # Extract dual solutions
        dual_sol = {}
        if m.status == GRB.OPTIMAL:
            for t in range(T):
                ct = constraints_per_t[t]
                dual_sol[t] = {
                    'gamma_1': ct['eq1'].pi,
                    'gamma_2': ct['eq2'].pi,
                    'gamma_3': ct['eq3'].pi,
                    'gamma_4': ct['neq4'].pi,
                    'gamma_5': ct['neq5'].pi,
                    'gamma_6': ct['neq6'].pi,
                    'gamma_7': ct['neq7'].pi,
                    'gamma_8': ct['neq8'].pi,
                    'gamma_9': ct['neq9'].pi,
                }
            return m.objVal, dual_sol, m.status, {'q': q.X, 'h': h.X, 'zeta': zeta.X}
        else:
            # Farkas dual for infeasible
            for t in range(T):
                ct = constraints_per_t[t]
                dual_sol[t] = {
                    'gamma_1': ct['eq1'].FarkasDual,
                    'gamma_2': ct['eq2'].FarkasDual,
                    'gamma_3': ct['eq3'].FarkasDual,
                    'gamma_4': ct['neq4'].FarkasDual,
                    'gamma_5': ct['neq5'].FarkasDual,
                    'gamma_6': ct['neq6'].FarkasDual,
                    'gamma_7': ct['neq7'].FarkasDual,
                    'gamma_8': ct['neq8'].FarkasDual,
                    'gamma_9': ct['neq9'].FarkasDual,
                }
            return -float('inf'), dual_sol, m.status, None


class ClassicBenders(WSNBendersBase):
    """
    Classic single-cut Benders (baseline)
    Reference: bendersClassic.py — single η, one cut per iteration
    """
    def __init__(self, data, verbose=0, max_iter=500, eps=1e-4):
        super().__init__(data, verbose)
        self.max_iter = max_iter
        self.eps = eps
        
    def solve(self, y_init=None):
        d = self.data
        T = d['T']
        num_N, num_L = d['num_N'], d['num_L']
        
        # Initial feasible y (try pumps ON first, fall back to OFF)
        if y_init is None:
            L_Q, H_T, omega = self._make_initial_y(pumps_on=True)
            obj_sp, dual_sol, status, x_sol = self.solve_subproblem_gurobi(
                {'L_Q': L_Q.copy(), 'H_T': H_T.copy(), 'Omega_M': omega.copy()})
            if status != GRB.OPTIMAL:
                # Try pumps OFF (demand satisfied by shortage)
                L_Q, H_T, omega = self._make_initial_y(pumps_on=False)
                obj_sp, dual_sol, status, x_sol = self.solve_subproblem_gurobi(
                    {'L_Q': L_Q.copy(), 'H_T': H_T.copy(), 'Omega_M': omega.copy()})
                if self.verbose:
                    print(f"  Initial y pumps OFF: obj={obj_sp:.4f}, status={status}")
        else:
            L_Q, H_T, omega = y_init['L_Q'], y_init['H_T'], y_init['Omega_M']
            obj_sp, dual_sol, status, x_sol = self.solve_subproblem_gurobi(
                {'L_Q': L_Q.copy(), 'H_T': H_T.copy(), 'Omega_M': omega.copy()})
        
        y_dict = {'L_Q': L_Q.copy(), 'H_T': H_T.copy(), 'Omega_M': omega.copy()}
        
        if self.verbose:
            print(f"Initial subproblem: obj={obj_sp:.4f}, status={status}")
        
        self.LB = -float('inf')
        self.UB = float('inf')
        it = 0
        start_time = time.time()
        
        while it < self.max_iter:
            it += 1
            iter_start = time.time()
            
            # Solve subproblem
            obj_sp, dual_sol, status, x_sol = self.solve_subproblem_gurobi(y_dict)
            
            if status == GRB.OPTIMAL:
                # Add optimality cut
                self.optimality_cuts.append(dual_sol)
                
                # Compute UB = first-stage cost + second-stage cost
                obj_first = sum(
                    d['cost_c_R'] @ L_Q[:, t] + d['cost_c_T'] @ H_T[:, t]
                    + d['cost_c_M'] @ np.abs(omega[:, t] - (d['Omega_M_init'] if t == 0 else omega[:, t-1]))
                    for t in range(T)
                )
                self.UB = min(self.UB, obj_first + obj_sp)
            else:
                # Add feasibility cut
                self.feasibility_cuts.append(dual_sol)
            
            # Solve master problem
            y_dict, obj_master = self.solve_master()
            if y_dict is None:
                print(f"  Master failed at iteration {it}")
                break
            
            self.LB = obj_master
            gap = abs((self.UB - self.LB) / max(abs(self.LB), 1e-10)) * 100 if self.LB > -1e20 else float('inf')
            
            iter_time = time.time() - iter_start
            self.iteration_log.append((it, self.LB, self.UB, gap, iter_time))
            
            if self.verbose:
                print(f"Iter {it:3d}: LB={self.LB:12.4f}, UB={self.UB:12.4f}, Gap={gap:8.4f}%, Time={iter_time:.2f}s")
            
            if gap < self.eps * 100:
                if self.verbose:
                    print(f"CONVERGED after {it} iterations")
                break
            
            L_Q = y_dict['L_Q']
            H_T = y_dict['H_T']
            omega = y_dict['Omega_M']
        
        total_time = time.time() - start_time
        return y_dict, self.UB, self.LB, it, total_time, self.iteration_log
    
    def solve_master(self):
        """Build and solve master MILP with gurobipy"""
        d = self.data
        T = d['T']
        num_N, num_L = d['num_N'], d['num_L']
        
        m = Model("master")
        m.Params.OutputFlag = 0
        m.Params.NumericFocus = 1  # FIX: improve master numerical stability
        
        # Variables
        L_Q = m.addMVar((num_N, T), lb=-GRB.INFINITY, name="L_Q")
        H_T = m.addMVar((num_N, T), lb=0, name="H_T")
        omega = m.addMVar((num_L, T), vtype=GRB.BINARY, name="omega")
        eta = m.addVar(lb=0, ub=1e6, name="eta")
        
        # Switching cost linearization: z_{i,t} = |omega_{i,t} - omega_{i,t-1}|
        _, z_cost = self._add_switching_cost(m, omega, T)
        
        # A_diag for cut expression
        A_diag = np.array([-1 if i in d['N_R'] else 1 for i in range(num_N)])
        
        # Constraints
        # Tank level dynamics (handle scalar or array H_T_init)
        H_T_init = d.get('H_T_init', 0.0)
        for t in range(T):
            for i in d['N_T']:
                init_val = H_T_init if np.isscalar(H_T_init) else H_T_init[i]
                if t == 0:
                    m.addConstr(L_Q[i, t] == H_T[i, t] - init_val)
                else:
                    m.addConstr(L_Q[i, t] == H_T[i, t] - H_T[i, t-1])
        
        # Reservoir flow bounds
        for i in d['N_R']:
            for t in range(T):
                m.addConstr(L_Q[i, t] >= 0)
                m.addConstr(L_Q[i, t] <= d.get('Q_R_bar_max', 20))
        
        # Junction L_Q = 0
        for i in d['N_J']:
            for t in range(T):
                m.addConstr(L_Q[i, t] == 0)
        
        for i in d['N_R']:
            for t in range(T):
                m.addConstr(L_Q[i, t] >= 0)
        
        for i in d['L_P']:
            for t in range(T):
                m.addConstr(omega[i, t] == 1)
        
        # Tank max head (handle scalar or array H_T_bar_max)
        H_T_bar_max = d['H_T_bar_max']
        for i in d['N_T']:
            for t in range(T):
                max_val = float(H_T_bar_max[i] if not np.isscalar(H_T_bar_max) else H_T_bar_max)
                m.addConstr(H_T[i, t] <= max_val)
        
        # Non-tank H_T = 0
        for i in range(num_N):
            if i not in d['N_T']:
                for t in range(T):
                    m.addConstr(H_T[i, t] == 0)
        
        
        # FIX: Slack variable for Benders cut robustness (handles infeasible master)
        slack = m.addVar(lb=0, ub=GRB.INFINITY, name="benders_slack")
        
        # Optimality cuts (single eta via _build_benders_cut) — with slack
        for i, dual_sol in enumerate(self.optimality_cuts):
            cuts = self._build_benders_cut(m, dual_sol, A_diag, L_Q, H_T, omega)
            cut_expr = sum(cuts)
            m.addConstr(eta + slack >= cut_expr, name=f"optcut_{i}")
        
        # Feasibility cuts
        for i, dual_sol in enumerate(self.feasibility_cuts):
            cuts = self._build_benders_cut(m, dual_sol, A_diag, L_Q, H_T, omega)
            cut_expr = sum(cuts)
            m.addConstr(cut_expr >= 0, name=f"feascut_{i}")
        
        # Objective: min sum(first stage L_Q + H_T costs) + switching cost + eta + slack_penalty
        lq_cost = quicksum(d['cost_c_R'][i] * L_Q[i, t] for i in range(num_N) for t in range(T))
        ht_cost = quicksum(d['cost_c_T'][i] * H_T[i, t] for i in range(num_N) for t in range(T))
        SLACK_PENALTY = 5e3  # FIX: moderate slack penalty  # FIX: large penalty for cut slack
        obj = lq_cost + ht_cost + z_cost + eta + SLACK_PENALTY * slack
        m.setObjective(obj, GRB.MINIMIZE)
        
        m.optimize()
        
        if m.status == GRB.OPTIMAL or m.status == GRB.SUBOPTIMAL:
            y_dict = {
                'L_Q': L_Q.X, 'H_T': H_T.X, 'Omega_M': np.round(omega.X)
            }
            return y_dict, m.objVal
        else:
            if self.verbose:
                print(f"Master status: {m.status}")
            return None, None


class MultiCutBenders(WSNBendersBase):
    """
    Multi-cut Benders (disaggregated per time period)
    Reference: bendersDisaggregatedCuts.py — one η_t per customer/time period
    Paper: Equation (A.1)-(A.2) in Appendix §A.3
    """
    def __init__(self, data, verbose=0, max_iter=500, eps=1e-4):
        super().__init__(data, verbose)
        self.max_iter = max_iter
        self.eps = eps
        
    def solve(self, y_init=None):
        d = self.data
        T = d['T']
        num_N, num_L = d['num_N'], d['num_L']
        
        if y_init is None:
            L_Q, H_T, omega = self._make_initial_y(pumps_on=True)
            obj_sp_test, _, status_test, _ = self.solve_subproblem_gurobi(
                {'L_Q': L_Q.copy(), 'H_T': H_T.copy(), 'Omega_M': omega.copy()})
            if status_test != GRB.OPTIMAL:
                L_Q, H_T, omega = self._make_initial_y(pumps_on=False)
        else:
            L_Q, H_T, omega = y_init['L_Q'], y_init['H_T'], y_init['Omega_M']
        
        y_dict = {'L_Q': L_Q.copy(), 'H_T': H_T.copy(), 'Omega_M': omega.copy()}
        
        self.LB = -float('inf')
        self.UB = float('inf')
        it = 0
        start_time = time.time()
        
        while it < self.max_iter:
            it += 1
            iter_start = time.time()
            
            obj_sp, dual_sol, status, x_sol = self.solve_subproblem_gurobi(y_dict)
            
            if status == GRB.OPTIMAL:
                self.optimality_cuts.append(dual_sol)
                obj_first = sum(
                    d['cost_c_R'] @ L_Q[:, t] + d['cost_c_T'] @ H_T[:, t]
                    + d['cost_c_M'] @ np.abs(omega[:, t] - (d['Omega_M_init'] if t == 0 else omega[:, t-1]))
                    for t in range(T)
                )
                self.UB = min(self.UB, obj_first + obj_sp)
            else:
                self.feasibility_cuts.append(dual_sol)
            
            y_dict, obj_master = self.solve_master_multicut()
            if y_dict is None:
                print(f"  Master failed at iteration {it}")
                break
            
            self.LB = obj_master
            gap = abs((self.UB - self.LB) / max(abs(self.LB), 1e-10)) * 100 if self.LB > -1e20 else float('inf')
            
            iter_time = time.time() - iter_start
            self.iteration_log.append((it, self.LB, self.UB, gap, iter_time))
            
            if self.verbose:
                print(f"Iter {it:3d}: LB={self.LB:12.4f}, UB={self.UB:12.4f}, Gap={gap:8.4f}%, Time={iter_time:.2f}s")
            
            if gap < self.eps * 100:
                if self.verbose:
                    print(f"CONVERGED after {it} iterations")
                break
            
            L_Q = y_dict['L_Q']
            H_T = y_dict['H_T']
            omega = y_dict['Omega_M']
        
        total_time = time.time() - start_time
        return y_dict, self.UB, self.LB, it, total_time, self.iteration_log
    
    def solve_master_multicut(self):
        """Multi-cut master: separate η_t per time period"""
        d = self.data
        T = d['T']
        num_N, num_L = d['num_N'], d['num_L']
        
        m = Model("master_multicut")
        m.Params.OutputFlag = 0
        
        L_Q = m.addMVar((num_N, T), lb=-GRB.INFINITY, name="L_Q")
        H_T = m.addMVar((num_N, T), lb=0, name="H_T")
        omega = m.addMVar((num_L, T), vtype=GRB.BINARY, name="omega")
        eta = {t: m.addVar(lb=0, ub=1e6, name=f"eta_{t}") for t in range(T)}
        
        # Switching cost linearization
        _, z_cost = self._add_switching_cost(m, omega, T)
        
        A_diag = np.array([-1 if i in d['N_R'] else 1 for i in range(num_N)])
        H_T_init = d.get('H_T_init', 0.0)
        H_T_bar_max = d['H_T_bar_max']
        
        # Tank constraints (handle scalar or array H_T_init/H_T_bar_max)
        for t in range(T):
            for i in d['N_T']:
                init_val = H_T_init if np.isscalar(H_T_init) else H_T_init[i]
                if t == 0:
                    m.addConstr(L_Q[i, t] == H_T[i, t] - init_val)
                else:
                    m.addConstr(L_Q[i, t] == H_T[i, t] - H_T[i, t-1])
        
        for i in d['N_R']:
            for t in range(T):
                m.addConstr(L_Q[i, t] >= 0)
                m.addConstr(L_Q[i, t] <= d.get('Q_R_bar_max', 20))
        
        for i in d['N_J']:
            for t in range(T):
                m.addConstr(L_Q[i, t] == 0)
        
        for i in d['L_P']:
            for t in range(T):
                m.addConstr(omega[i, t] == 1)
        
        for i in d['N_T']:
            for t in range(T):
                max_val = H_T_bar_max if np.isscalar(H_T_bar_max) else H_T_bar_max[i]
                m.addConstr(H_T[i, t] <= max_val)
        
        for i in range(num_N):
            if i not in d['N_T']:
                for t in range(T):
                    m.addConstr(H_T[i, t] == 0)
        
        
        # Multi-cut optimality cuts using helper
        for dual_sol in self.optimality_cuts:
            cuts = self._build_benders_cut(m, dual_sol, A_diag, L_Q, H_T, omega)
            for t in range(T):
                m.addConstr(eta[t] >= cuts[t], name=f"optcut_t{t}")
        
        # Feasibility cuts
        for dual_sol in self.feasibility_cuts:
            cuts = self._build_benders_cut(m, dual_sol, A_diag, L_Q, H_T, omega)
            for t in range(T):
                m.addConstr(cuts[t] >= 0, name=f"feascut_t{t}")
        
        lq_cost = quicksum(d['cost_c_R'][i] * L_Q[i, t] for i in range(num_N) for t in range(T))
        ht_cost = quicksum(d['cost_c_T'][i] * H_T[i, t] for i in range(num_N) for t in range(T))
        obj = lq_cost + ht_cost + z_cost + quicksum(eta[t] for t in range(T))
        m.setObjective(obj, GRB.MINIMIZE)
        m.optimize()
        
        if m.status == GRB.OPTIMAL or m.status == GRB.SUBOPTIMAL:
            return {'L_Q': L_Q.X, 'H_T': H_T.X, 'Omega_M': np.round(omega.X)}, m.objVal
        return None, None


class AcceleratedBenders(MultiCutBenders):
    """
    Full accelerated Benders: multi-cut + valid inequalities + lazy callback
    This is the paper's proposed method.
    
    Valid inequalities (Proposition, Appendix §A.3):
      V1: Reservoir extraction bound
      V2: Tank level lower bound
      V3: Pump-valve coordination
      V4: Pump priority sequencing
    """
    def _add_valid_inequalities(self, m, L_Q, H_T, omega):
        """Add valid inequalities to the master problem"""
        d = self.data
        T = d['T']
        num_N, num_L = d['num_N'], d['num_L']
        
        # V1: ∑_{i∈R} l_{i,t} ≤ ∑_{i∈T} l_{i,t} + ∑_{i∈T} d̄_{i,t}
        for t in range(T):
            sum_R = sum(L_Q[i, t] for i in d['N_R'])
            sum_T_lq = sum(L_Q[i, t] for i in d['N_T'])
            sum_d_max = sum(d['d_max'][i, t] for i in d['N_T'])
            m.addConstr(sum_R <= sum_T_lq + sum_d_max, name=f"V1_t{t}")
        
        # V2: ∑_{i∈T} h_{i,t} ≥ max{0, (Δt/S)(∑_{i∈R} l_{i,t} - ∑_{i∈T} d̄_{i,t}) + ∑_{i∈T} h_{i,t-1}}
        S = d['S_Tank']
        Delta = d['Delta']
        H_T_init = d.get('H_T_init', 0.0)
        for t in range(T):
            sum_R = sum(L_Q[i, t] for i in d['N_R'])
            sum_d_max = sum(d['d_max'][i, t] for i in d['N_T'])
            rhs = (Delta / S) * (sum_R - sum_d_max)
            if t > 0:
                rhs += sum(H_T[i, t-1] for i in d['N_T'])
            else:
                # Sum of initial tank levels (handle scalar or array)
                if np.isscalar(H_T_init):
                    rhs += len(d['N_T']) * H_T_init
                else:
                    rhs += sum(H_T_init[i] for i in d['N_T'])
            
            # Introduce aux variable for max(0, rhs)
            aux = m.addVar(lb=0, name=f"V2_aux_t{t}")
            sum_HT = sum(H_T[i, t] for i in d['N_T'])
            m.addConstr(sum_HT >= aux, name=f"V2a_t{t}")
            m.addConstr(aux >= rhs, name=f"V2b_t{t}")
            # Also aux >= 0 (by lb)
        
        # V3: (1/|U|)·∑_{ij∈U} ω_{ij,t} ≤ ∑_{ij∈V^T} ω_{ij,t} ≤ |V^T|·∑_{ij∈U} ω_{ij,t}
        U = d['L_U']
        V_T = set()  # tank inlet valves: valve edges connected to tank nodes
        for i in d['L_V']:
            for j in d['N_T']:
                if abs(d['G'][j, i]) > 0.5:  # edge i connects to tank j
                    V_T.add(i)
        
        if U and V_T:
            for t in range(T):
                sum_U = sum(omega[i, t] for i in U)
                sum_VT = sum(omega[i, t] for i in V_T)
                m.addConstr(sum_U / len(U) <= sum_VT, name=f"V3a_t{t}")
                m.addConstr(sum_VT <= len(V_T) * sum_U, name=f"V3b_t{t}")
        
        # V4: ω_{ij,t} ≤ ω_{i'j',t} for ordered pump pairs (priority)
        # Simplified: if edges are ordered by index, lower index = higher priority
        U_sorted = sorted(U)
        for idx, i in enumerate(U_sorted[:-1]):
            for j in U_sorted[idx+1:]:
                for t in range(T):
                    m.addConstr(omega[i, t] <= omega[j, t], name=f"V4_{i}_{j}_t{t}")
    
    def solve_master_accelerated(self):
        """Accelerated master: multi-cut + valid inequalities (built once, cuts added via lazy callback)"""
        d = self.data
        T = d['T']
        num_N, num_L = d['num_N'], d['num_L']
        
        m = Model("master_accelerated")
        m.Params.OutputFlag = 0
        m.Params.lazyConstraints = 1
        
        L_Q = m.addMVar((num_N, T), lb=-GRB.INFINITY, name="L_Q")
        H_T = m.addMVar((num_N, T), lb=0, name="H_T")
        omega = m.addMVar((num_L, T), vtype=GRB.BINARY, name="omega")
        eta = {t: m.addVar(lb=0, ub=1e6, name=f"eta_{t}") for t in range(T)}
        
        # Switching cost linearization
        _, z_cost = self._add_switching_cost(m, omega, T)
        
        A_diag = np.array([-1 if i in d['N_R'] else 1 for i in range(num_N)])
        H_T_init = d.get('H_T_init', 0.0)
        H_T_bar_max = d['H_T_bar_max']
        
        # Tank constraints (handle scalar or array)
        for t in range(T):
            for i in d['N_T']:
                init_val = H_T_init if np.isscalar(H_T_init) else H_T_init[i]
                if t == 0:
                    m.addConstr(L_Q[i, t] == H_T[i, t] - init_val)
                else:
                    m.addConstr(L_Q[i, t] == H_T[i, t] - H_T[i, t-1])
        
        for i in d['N_R']:
            for t in range(T):
                m.addConstr(L_Q[i, t] >= 0)
                m.addConstr(L_Q[i, t] <= d.get('Q_R_bar_max', 20))
        
        for i in d['N_J']:
            for t in range(T):
                m.addConstr(L_Q[i, t] == 0)
        
        for i in d['L_P']:
            for t in range(T):
                m.addConstr(omega[i, t] == 1)
        
        for i in d['N_T']:
            for t in range(T):
                max_val = H_T_bar_max if np.isscalar(H_T_bar_max) else H_T_bar_max[i]
                m.addConstr(H_T[i, t] <= max_val)
        
        for i in range(num_N):
            if i not in d['N_T']:
                for t in range(T):
                    m.addConstr(H_T[i, t] == 0)
        
        # Valid inequalities (built into master)
        self._add_valid_inequalities(m, L_Q, H_T, omega)
        
        # Store references for callback
        m._L_Q = L_Q
        m._H_T = H_T
        m._omega = omega
        m._eta = eta
        m._A_diag = A_diag
        m._z_cost = z_cost
        
        # Objective with proper switching cost
        lq_cost = quicksum(d['cost_c_R'][i] * L_Q[i, t] for i in range(num_N) for t in range(T))
        ht_cost = quicksum(d['cost_c_T'][i] * H_T[i, t] for i in range(num_N) for t in range(T))
        obj = lq_cost + ht_cost + z_cost + quicksum(eta[t] for t in range(T))
        m.setObjective(obj, GRB.MINIMIZE)
        m.update()
        
        return m
    
    def _benders_callback(self, model, where):
        """Lazy constraint callback (reference: bendersClassicWithCallBackLazy.py)"""
        if where == GRB.Callback.MIPSOL:
            # Get candidate solution
            L_Q_val = model.cbGetSolution(model._L_Q)
            H_T_val = model.cbGetSolution(model._H_T)
            omega_val = np.round(model.cbGetSolution(model._omega))
            
            y_dict = {'L_Q': L_Q_val, 'H_T': H_T_val, 'Omega_M': omega_val}
            
            # Solve subproblem
            obj_sp, dual_sol, status, x_sol = self.solve_subproblem_gurobi(y_dict)
            
            d = self.data
            T = d['T']
            num_N = d['num_N']
            
            if status != GRB.OPTIMAL:
                # Add feasibility cut (per time period)
                for t in range(T):
                    ds = dual_sol[t]
                    A_diag = model._A_diag
                    # Correct gamma mapping:
                    #   γ₆ᵀ(q_max·ω) — flow UB (b=0, B=-q_max → b-B*y = q_max·ω)
                    #   γ₇ᵀ(h_max) — head UB (b=h_max, B=0 → b-B*y = h_max)
                    #   γ₈ᵀ(μ) — shortage limit (b=μ, B=0 → b-B*y = μ)
                    cut_val = (
                        ds['gamma_1'] @ (A_diag * model._L_Q[:, t] + d['mu'][:, t])
                        + ds['gamma_2'] @ np.array([self._h_r_bar_rhs(i) for i in range(num_N)])
                        + ds['gamma_3'] @ model._H_T[:, t]
                        + ds['gamma_4'] @ (d['M_big'] * (1 - model._omega[:, t]) - d['b_tilde_list'][:, t])
                        + ds['gamma_5'] @ (d['M_big'] * (1 - model._omega[:, t]) + d['b_tilde_list'][:, t])
                        + ds['gamma_6'] @ (np.diag(d['q_max']) @ model._omega[:, t])
                        + ds['gamma_7'] @ d['h_max_node']
                        + ds['gamma_8'] @ d['mu'][:, t]
                        + ds['gamma_9'] @ (-np.diag(d['q_min']) @ model._omega[:, t])
                    )
                    model.cbLazy(self._to_lin(cut_val) >= 0)
            else:
                # Compute true objective for violation check
                obj_first = sum(
                    d['cost_c_R'] @ L_Q_val[:, t] + d['cost_c_T'] @ H_T_val[:, t]
                    + d['cost_c_M'] @ self._sp_switch_cost(omega_val, t)
                    for t in range(T)
                )
                total_obj = obj_first + obj_sp
                master_obj = model.cbGet(GRB.Callback.MIPSOL_OBJ)
                
                if abs(total_obj - master_obj) > self.eps * max(1, abs(master_obj)):
                    for t in range(T):
                        ds = dual_sol[t]
                        A_diag = model._A_diag
                        cut_val = (
                            ds['gamma_1'] @ (A_diag * model._L_Q[:, t] + d['mu'][:, t])
                            + ds['gamma_2'] @ np.array([self._h_r_bar_rhs(i) for i in range(num_N)])
                            + ds['gamma_3'] @ model._H_T[:, t]
                            + ds['gamma_4'] @ (d['M_big'] * (1 - model._omega[:, t]) - d['b_tilde_list'][:, t])
                            + ds['gamma_5'] @ (d['M_big'] * (1 - model._omega[:, t]) + d['b_tilde_list'][:, t])
                            + ds['gamma_6'] @ (np.diag(d['q_max']) @ model._omega[:, t])
                            + ds['gamma_7'] @ d['h_max_node']
                            + ds['gamma_8'] @ d['mu'][:, t]
                            + ds['gamma_9'] @ (-np.diag(d['q_min']) @ model._omega[:, t])
                        )
                        model.cbLazy(model._eta[t] >= self._to_lin(cut_val))
    
    def solve(self, y_init=None):
        """Solve using accelerated Benders with lazy callback"""
        d = self.data
        T = d['T']
        num_N, num_L = d['num_N'], d['num_L']
        
        self.LB = -float('inf')
        self.UB = float('inf')
        start_time = time.time()
        
        # Set up master with valid cuts + lazy callback
        m = self.solve_master_accelerated()
        
        # Add initial optimality cuts from initial y
        if y_init is None:
            L_Q, H_T, omega = self._make_initial_y(pumps_on=True)
            obj_sp_test, _, status_test, _ = self.solve_subproblem_gurobi(
                {'L_Q': L_Q.copy(), 'H_T': H_T.copy(), 'Omega_M': omega.copy()})
            if status_test != GRB.OPTIMAL:
                L_Q, H_T, omega = self._make_initial_y(pumps_on=False)
        else:
            L_Q, H_T, omega = y_init['L_Q'], y_init['H_T'], y_init['Omega_M']
        
        y_dict_init = {'L_Q': L_Q.copy(), 'H_T': H_T.copy(), 'Omega_M': omega.copy()}
        obj_sp, dual_sol, status, x_sol = self.solve_subproblem_gurobi(y_dict_init)
        
        if status == GRB.OPTIMAL:
            self.optimality_cuts.append(dual_sol)
            obj_first = sum(
                d['cost_c_R'] @ L_Q[:, t] + d['cost_c_T'] @ H_T[:, t]
                + d['cost_c_M'] @ np.abs(omega[:, t] - (d['Omega_M_init'] if t == 0 else omega[:, t-1]))
                for t in range(T)
            )
            self.UB = obj_first + obj_sp
        
        # Add explicit cuts from dual solutions into master (use correct gamma mapping)
        A_diag = np.array([-1 if i in d['N_R'] else 1 for i in range(num_N)])
        for dual_sol in self.optimality_cuts:
            cuts = self._build_benders_cut(None, dual_sol, A_diag, m._L_Q, m._H_T, m._omega)
            for t in range(T):
                m.addConstr(m._eta[t] >= cuts[t])
        
        m.update()
        
        # Solve with lazy callback
        m.optimize(lambda model, where: self._benders_callback(model, where))
        
        total_time = time.time() - start_time
        
        if m.status == GRB.OPTIMAL or m.status == GRB.SUBOPTIMAL:
            y_dict = {
                'L_Q': m._L_Q.X, 'H_T': m._H_T.X, 'Omega_M': np.round(m._omega.X)
            }
            # Final subproblem for verification
            obj_sp, _, status, x_sol = self.solve_subproblem_gurobi(y_dict)
            obj_first = sum(
                d['cost_c_R'] @ y_dict['L_Q'][:, t] + d['cost_c_T'] @ y_dict['H_T'][:, t]
                + d['cost_c_M'] @ np.abs(y_dict['Omega_M'][:, t] - (d['Omega_M_init'] if t == 0 else y_dict['Omega_M'][:, t-1]))
                for t in range(T)
            )
            final_obj = obj_first + obj_sp
            
            return y_dict, final_obj, final_obj, 1, total_time, [(1, final_obj, final_obj, 0, total_time)]
        
        return None, None, None, 0, total_time, []


# ============================================================
# 3. DRO Benders Implementation
# ============================================================

def prepare_dro_data(data, eta_ratio=0.1, d_range=0.2):
    """Add DRO ambiguity set parameters to existing problem data.
    
    Ambiguity set: F(S, mu, eta) = {P | E[d] = mu, E[|d - mu|] <= eta, d in [d_min, d_max]}
    
    Args:
        data: Existing problem data dict
        eta_ratio: MAD = eta_ratio * mu (default 0.1 = 10%)
        d_range: Support half-width, so d in [mu*(1-d_range), mu*(1+d_range)]
    Returns:
        Updated data dict with DRO-specific fields
    """
    d = dict(data)
    T, num_N = d['T'], d['num_N']
    mu = d['mu'].copy()
    
    # Only nodes with non-zero demand participate in DRO
    demand_node_mask = np.zeros(num_N, dtype=bool)
    for i in range(num_N):
        if np.any(np.abs(mu[i, :]) > 1e-10):
            demand_node_mask[i] = True
    
    # MAD: mean absolute deviation per demand node
    eta = np.zeros_like(mu)
    for i in range(num_N):
        if demand_node_mask[i]:
            eta[i, :] = eta_ratio * np.abs(mu[i, :])
    
    # Support bounds: d in [d_min, d_max]
    d_min = np.zeros_like(mu)
    d_max = np.zeros_like(mu)
    for i in range(num_N):
        if demand_node_mask[i]:
            d_min[i, :] = mu[i, :] * (1 - d_range)
            d_max[i, :] = mu[i, :] * (1 + d_range)
    d_min = np.maximum(0, d_min)
    d_max = np.maximum(d_min + 1e-6, d_max)
    
    d['mu_dro'] = mu
    d['eta_dro'] = eta
    d['d_min_dro'] = d_min
    d['d_max_dro'] = d_max
    d['demand_node_mask'] = demand_node_mask
    return d


# ============================================================
# 3.5 Re-linearization Support
# ============================================================

def update_linearization(data, q_ref):
    """Recompute B_tilde_list and b_tilde_list at a new reference flow q_ref.
    
    The energy constraint g(q) ≈ B̃·q + b̃ is linearized via the secant method:
      B̃ = (g(q_ref) - g(0)) / q_ref,  b̃ = g(0)
    
    This updates data['B_tilde_list'] and data['b_tilde_list'] in-place.
    
    Args:
        data: problem_data dict (must contain _g_func_4node or _g_func_ext)
        q_ref: reference flow matrix (num_L × T)
    """
    T, num_L = data['T'], data['num_L']
    L_U, L_P, L_V = data['L_U'], data['L_P'], data['L_V']
    
    if '_g_func_ext' in data:
        # Anytown: use stored coefficients
        kU = data['_kappa_U']
        rP = data['_r_P']
        rV = data['_r_V']
        def g_func(i, q):
            return data['_g_func_ext'](i, q, kU, rP, rV, L_U, L_P, L_V)
    elif '_g_func_4node' in data:
        g_func = data['_g_func_4node']
    else:
        raise ValueError("No g_func found in data for re-linearization")
    
    B_tilde = np.zeros((num_L, T))
    b_tilde = np.zeros((num_L, T))
    for t in range(T):
        for i in range(num_L):
            q_val = q_ref[i, t]
            if abs(q_val) > 1e-10:
                g_nom = g_func(i, q_val)
                g_0 = g_func(i, 0.0)
                B_tilde[i, t] = (g_nom - g_0) / q_val
                b_tilde[i, t] = g_0
            else:
                B_tilde[i, t] = 0.0
                b_tilde[i, t] = g_func(i, 0.0)
    
    data['B_tilde_list'] = B_tilde
    data['b_tilde_list'] = b_tilde


class DROSubproblem:
    """DRO subproblem: max_{γ, d} γ·RHS(d) - d·ρ - |d-μ|·ψ
    
    Solved as a MILP with:
    - d ∈ {d_min, d_max} (binary choice at vertices of hyperrectangle)
    - γ: dual variables with dual feasibility constraints
    - |d-μ|·ψ: linearized via auxiliary k ≥ ±(d-μ)
    - (γ¹+γ⁸)·d: bilinear term linearized via McCormick
    """
    
    def __init__(self, data, verbose=0):
        self.d = data
        self.verbose = verbose
        self._model = None
        self._gamma = {}  # store variable references
        self._var_cache = {}  # for McCormick variables
        self._dual_q_constraints = {}  # store for q extraction
        self._z_vars = {}  # store binary z variables for re-solve
        self._d_vars = {}  # store d expressions
        self._last_d_opt = None  # optimal d from last solve (for q extraction)
        self._primal_model = None  # cached primal LP for q extraction
        self._primal_refs = {}  # constraint refs for primal LP
    
    def _get_q_from_primal(self, l_Q, h_T, omega, d_opt):
        """Solve primal recourse LP at d_opt and return q, h, zeta.
        
        Uses cached model for efficiency.
        """
        d = self.d
        T, num_N, num_L = d['T'], d['num_N'], d['num_L']
        G = d['G']
        N_R, N_T = d['N_R'], d['N_T']
        A_diag = np.array([-1.0 if i in N_R else 1.0 for i in range(num_N)])
        I_T = np.diag([1.0 if i in N_T else 0.0 for i in range(num_N)])
        hr_val = float(np.array(d['H_R_bar_val']).flat[0]) if not np.isscalar(d['H_R_bar_val']) else float(d['H_R_bar_val'])
        hr_rhs = np.array([hr_val if i in N_R else 0.0 for i in range(num_N)])
        r_mask = np.array([1.0 if i in N_R else 0.0 for i in range(num_N)])
        Bt = d['B_tilde_list']; bt = d['b_tilde_list']
        
        from gurobipy import Model, GRB, quicksum
        m = Model("primal_q_extract")
        m.Params.OutputFlag = 0
        m.Params.DualReductions = 0
        
        q = m.addMVar((num_L, T), lb=0, name="q")
        h = m.addMVar((num_N, T), lb=0, name="h")
        zeta = m.addMVar((num_N, T), lb=0, name="zeta")
        
        for t in range(T):
            m.addConstr(G @ q[:, t] + zeta[:, t] - A_diag * l_Q[:, t] == d_opt[:, t], name=f"e1_{t}")
            m.addConstr(r_mask * h[:, t] == hr_rhs, name=f"e2_{t}")
            m.addConstr(I_T @ h[:, t] == I_T @ h_T[:, t], name=f"e3_{t}")
            m.addConstr(np.diag(Bt[:, t]) @ q[:, t] + G.T @ h[:, t] 
                <= -bt[:, t] + 500.0 * (1.0 - omega[:, t]), name=f"n4_{t}")
            m.addConstr(-np.diag(Bt[:, t]) @ q[:, t] - G.T @ h[:, t] 
                <= bt[:, t] + 500.0 * (1.0 - omega[:, t]), name=f"n5_{t}")
            m.addConstr(q[:, t] <= d['q_max'] * omega[:, t])
            m.addConstr(h[:, t] <= d['h_max_node'])
            m.addConstr(zeta[:, t] <= d_opt[:, t])
            m.addConstr(-q[:, t] <= -d['q_min'] * omega[:, t])
        
        obj = sum(d['cost_c_1'] @ q[:, t] + d['cost_c_2'] @ h[:, t] + d['cost_c_3'] @ zeta[:, t] for t in range(T))
        m.setObjective(obj, GRB.MINIMIZE)
        m.optimize()
        
        if m.status == GRB.OPTIMAL:
            return q.X, h.X, zeta.X
        return np.zeros((num_L, T)), np.zeros((num_N, T)), np.zeros((num_N, T))
    
    def extract_q_from_model(self):
        """Extract primal flow q by solving recourse LP at optimal demand d*.
        
        Uses the stored _last_d_opt from the most recent solve().
        Returns q values for re-linearization.
        """
        if self._last_d_opt is not None and hasattr(self, '_last_y'):
            ly = self._last_y
            q, h, zeta = self._get_q_from_primal(ly['l_Q'], ly['h_T'], ly['omega'], self._last_d_opt)
            if self.verbose > 1:
                print(f"    Primal q range: [{q.min():.4e}, {q.max():.4e}]")
            return q
        # FIX: return non-zero fallback instead of zeros to preserve B̃
        q_norm = self.d.get('q_normal', 0.4 * self.d['q_max'])
        return np.maximum(0.1, np.tile(q_norm.reshape(-1, 1), (1, self.d['T'])))
    
    def solve(self, l_Q, h_T, omega, rho, psi, verbose=False, time_limit=None):
        """Solve DRO subproblem for fixed (l^Q, h^T, ω^M, ρ, ψ).

        Args:
            l_Q, h_T, omega, rho, psi: problem data
            verbose: output level
            time_limit: optional max seconds for MILP solve (accepts SUBOPTIMAL)
        """
        d = self.d
        T, num_N, num_L = d['T'], d['num_N'], d['num_L']
        G = d['G']
        demand_mask = d['demand_node_mask']
        demand_indices = np.where(demand_mask)[0]
        
        # Helper matrices
        I_R = np.zeros((num_N, num_N))
        for i in d['N_R']: I_R[i, i] = 1
        I_T = np.zeros((num_N, num_N))
        for i in d['N_T']: I_T[i, i] = 1
        A_diag = np.array([-1.0 if i in d['N_R'] else 1.0 for i in range(num_N)])
        B_tilde = d['B_tilde_list']
        b_tilde = d['b_tilde_list']
        
        # Bounds for gamma_1 + gamma_8 (for McCormick)
        # FIX: Increased M_dual bounds + NumericFocus for numerical stability
        c3_max = max(abs(d['cost_c_3'].max()), 1.0)
        M_dual = max(c3_max * 10, 10000.0)
        
        m = Model("dro_sp")
        self._model = m
        m.Params.OutputFlag = 0
        m.Params.InfUnbdInfo = 1
        m.Params.NumericFocus = 1
        
        # === Dual Variables ===
        # γ¹ (free) — flow conservation eq (node balance)
        g1 = m.addMVar((num_N, T), lb=-M_dual, ub=M_dual, name="g1")
        # γ² (free) — reservoir head eq
        g2 = m.addMVar((num_N, T), lb=-M_dual, ub=M_dual, name="g2")
        # γ³ (free) — tank head eq
        g3 = m.addMVar((num_N, T), lb=-M_dual, ub=M_dual, name="g3")
        # γ⁴ (≤0) — energy upper bound
        g4 = m.addMVar((num_L, T), lb=-M_dual, ub=0, name="g4")
        # γ⁵ (≤0) — energy lower bound
        g5 = m.addMVar((num_L, T), lb=-M_dual, ub=0, name="g5")
        # γ⁶ (≤0) — flow upper bound
        g6 = m.addMVar((num_L, T), lb=-M_dual, ub=0, name="g6")
        # γ⁷ (≤0) — head upper bound
        g7 = m.addMVar((num_N, T), lb=-M_dual, ub=0, name="g7")
        # γ⁸ (≤0) — shortage upper bound
        g8 = m.addMVar((num_N, T), lb=-M_dual, ub=0, name="g8")
        # γ⁹ (≤0) — flow lower bound
        g9 = m.addMVar((num_L, T), lb=-M_dual, ub=0, name="g9")
        
        # === Dual Feasibility Constraints ===
        # For min c·x s.t. A₁x = b₁ (γ free), A₂x ≤ b₂ (γ ≤ 0), x ≥ 0:
        # Standard dual (Gurobi convention): max b·γ s.t. A^T·γ ≤ c, γ≤0 for ≤
        #
        # 1. From q ≥ 0: G^T·γ¹ + diag(B_tilde)·(γ⁴-γ⁵) + γ⁶ - γ⁹ ≤ c₁
        #    (Gurobi dual convention: A≤b constraints → dual π≤0, stationarity: Aᵀ·π ≤ c)
        #    From eq1: G·q → Gᵀ·g1, neq4: +B̃·q → B̃·g4, neq5: -B̃·q → -B̃·g5,
        #    neq6: I·q → g6, neq9: -I·q → -g9
        for t in range(T):
            for i in range(num_L):
                q_term = quicksum(G[j, i] * g1[j, t] for j in range(num_N))
                q_term += B_tilde[i, t] * (g4[i, t] - g5[i, t])
                q_term += g6[i, t] - g9[i, t]
                c = m.addConstr(q_term <= d['cost_c_1'][i], name=f"dual_q_{i}_t{t}")
                self._dual_q_constraints[(i, t)] = c
        
        # 2. From h ≥ 0: I_R·γ² + I_T·γ³ + G·(γ⁴-γ⁵) + γ⁷ ≤ c₂
        #    I_R/I_T are diagonal (1 on reservoir/tank nodes, 0 elsewhere) → element-wise
        for t in range(T):
            for i in range(num_N):
                h_term = (I_R[i, i] * g2[i, t] + I_T[i, i] * g3[i, t] + g7[i, t])
                h_term += quicksum(G[i, j] * (g4[j, t] - g5[j, t]) for j in range(num_L))
                m.addConstr(h_term <= d['cost_c_2'][i], name=f"dual_h_{i}_t{t}")
        
        # 3. From ζ ≥ 0 stationarity: c₃ + γ¹ + γ⁸ ≥ 0  →  γ¹ + γ⁸ ≥ -c₃
        # (min primal, ≤ constraints → dual ≥ 0; Lagrangian: inf_{ζ≥0} L = c₃+γ¹+γ⁸ ≥ 0)
        for t in range(T):
            for i in range(num_N):
                m.addConstr(g1[i, t] + g8[i, t] >= -d['cost_c_3'][i], name=f"dual_zeta_{i}_t{t}")
        
        # === Demand Variables (binary at bounds) ===
        # d_i,t ∈ {d_min, d_max} → d = d_min + z·Δ, z ∈ {0,1}
        z_vars = {}
        d_vars = {}
        k_vars = {}  # |d - μ|
        
        # Clear previous variable tracking
        self._z_vars = {}
        self._d_vars = {}
        
        for t in range(T):
            for i in demand_indices:
                d_min_val = d['d_min_dro'][i, t]
                d_max_val = d['d_max_dro'][i, t]
                Delta = d_max_val - d_min_val
                mu_val = d['mu_dro'][i, t]
                
                if Delta < 1e-10:
                    # Fixed demand — no DRO uncertainty
                    d_vars[(i, t)] = d_min_val
                    k_vars[(i, t)] = abs(d_min_val - mu_val)
                    continue
                
                z = m.addVar(vtype=GRB.BINARY, name=f"z_{i}_{t}")
                z_vars[(i, t)] = z
                self._z_vars[(i, t)] = z
                
                # d = d_min + z·Δ  (linear expression in z)
                d_expr = d_min_val + Delta * z
                d_vars[(i, t)] = d_expr
                self._d_vars[(i, t)] = d_expr
                
                # k = |d - μ| = |d_min + Δ·z - μ|
                k = m.addVar(lb=0, name=f"k_{i}_{t}")
                k_vars[(i, t)] = k
                m.addConstr(k >= d_expr - mu_val, name=f"k_pos_{i}_{t}")
                m.addConstr(k >= mu_val - d_expr, name=f"k_neg_{i}_{t}")
        
        # === McCormick for bilinear term (γ¹+γ⁸)·d ===
        # x_i,t = g1[i,t] + g8[i,t]; w_i,t = x_i,t · z_i,t (binary×continuous)
        # d·x = d_min·x + Δ·w
        mc_vars = {}
        for t in range(T):
            for i in demand_indices:
                d_min_val = d['d_min_dro'][i, t]
                d_max_val = d['d_max_dro'][i, t]
                Delta = d_max_val - d_min_val
                if Delta < 1e-10:
                    continue
                
                z = z_vars[(i, t)]
                # x = γ¹ + γ⁸, bounded by dual constraint: x ≥ -c₃, and variable bounds: x ≤ M_dual
                x_L = -d['cost_c_3'][i]  # from γ¹ + γ⁸ ≥ -c₃
                x_U = M_dual  # from variable bounds (γ¹ ≤ M_dual, γ⁸ ≤ 0)
                if isinstance(x_U, np.ndarray):
                    x_U = float(x_U)
                
                # w = x·z (binary × continuous)
                w = m.addVar(lb=-M_dual, ub=M_dual, name=f"mc_w_{i}_{t}")
                mc_vars[(i, t)] = w
                
                # McCormick envelopes
                m.addConstr(w >= x_L * z, name=f"mc1_{i}_{t}")
                m.addConstr(w <= x_U * z, name=f"mc2_{i}_{t}")
                m.addConstr(w >= (g1[i, t] + g8[i, t]) - x_U * (1 - z), name=f"mc3_{i}_{t}")
                m.addConstr(w <= (g1[i, t] + g8[i, t]) - x_L * (1 - z), name=f"mc4_{i}_{t}")
        
        # === Dual Objective (MAX) ===
        # We need to compute: SP = γ·(A·l^Q) + γ¹·d + γ⁸·d + other_RHS_terms - d·ρ - k·ψ
        # 
        # The bilinear γ¹·d + γ⁸·d = x·d = d_min·x + Δ·w
        # 
        # Full objective:
        # Σ_t[γ¹_t·(A·l^Q_t) + γ²·H_R_bar + γ³·H_T_t
        #   + γ⁴_t·(M(1-ω_t) - b̃_t) + γ⁵_t·(M(1-ω_t) + b̃_t)
        #   + γ⁶_t·(q_max·ω_t) + γ⁷·h_max + γ⁸·(-d) ... wait
        #   + γ⁸·d_t ... from ζ ≤ d
        #   + γ⁹_t·(-q_min·ω_t)]
        #   - d·ρ - k·ψ
        #
        # Actually, looking at the Lagrangian derivation and our existing _build_benders_cut:
        # The dual objective is: sum(gamma * RHS_of_constraint)
        # RHS(eq1) = A·l^Q + d  → γ¹·(A·l^Q) + γ¹·d
        # RHS(neq8) = d  → γ⁸·d
        # So total from d: γ¹·d + γ⁸·d = (γ¹+γ⁸)·d
        
        obj_terms = []
        for t in range(T):
            # Known RHS terms (no d)
            term_RHS = (
                quicksum(g1[i, t] * (A_diag[i] * l_Q[i, t] + d['mu_dro'][i, t]) for i in range(num_N))
                # Wait, the RHS of eq1 is A·l^Q + d. For the deterministic part: A·l^Q + μ
                # We handle d separately.
                # Let me redo this more carefully.
            )
            # Actually I need to be more precise. The RHS of eq1 is NOT "A·l^Q + μ" in the deterministic case.
            # Looking at our cut formula: γ¹·(A·l^Q + μ) where μ is demand.
            # For DRO: γ¹·(A·l^Q + d) = γ¹·A·l^Q + γ¹·d
            # 
            # In the cut: term1 = γ¹ @ (A_diag * L_Q[:, t] + mu[:, t])
            # For DRO: γ¹ @ (A_diag * L_Q[:, t]) + γ¹·d
            pass
        
        # OK let me be very explicit. The dual objective for our code's constraints is:
        # sum over constraints of: (dual variable) * (RHS of constraint)
        # where for eq1: RHS = A·l^Q + d  → γ¹·(A·l^Q) + γ¹·d
        # for eq2: RHS = H_R_bar → γ²·H_R_bar
        # for eq3: RHS = H_T → γ³·H_T
        # for neq4: RHS = M(1-ω) - b̃ → γ⁴·(M(1-ω) - b̃)
        # for neq5: RHS = M(1-ω) + b̃ → γ⁵·(M(1-ω) + b̃)
        # for neq6: RHS = q_max·ω → γ⁶·(q_max·ω)
        # for neq7: RHS = h_max → γ⁷·h_max
        # for neq8: RHS = d → γ⁸·d
        # for neq9: RHS = -q_min·ω → γ⁹·(-q_min·ω)
        #
        # DRO penalties: -d·ρ - k·ψ
        
        obj = 0
        for t in range(T):
            # γ¹·(A·l^Q) — the known part
            obj += quicksum(g1[i, t] * A_diag[i] * l_Q[i, t] for i in range(num_N))
            # γ²·H_R_bar
            h_r_bar_val = d['H_R_bar_val']
            if np.isscalar(h_r_bar_val):
                h_r_bar = np.array([h_r_bar_val if i in d['N_R'] else 0.0 for i in range(num_N)])
            else:
                h_r_bar = np.array([h_r_bar_val[i] if i in d['N_R'] else 0.0 for i in range(num_N)])
            obj += quicksum(g2[i, t] * h_r_bar[i] for i in range(num_N))
            # γ³·(I_T @ H_T) — eq3 applies only to tank nodes (I_T diagonal)
            obj += quicksum(g3[i, t] * (I_T[i, i] * h_T[i, t]) for i in range(num_N))
            # γ⁴·(M(1-ω) - b̃)
            obj += quicksum(g4[i, t] * (d['M_big'] * (1 - omega[i, t]) - b_tilde[i, t]) for i in range(num_L))
            # γ⁵·(M(1-ω) + b̃)
            obj += quicksum(g5[i, t] * (d['M_big'] * (1 - omega[i, t]) + b_tilde[i, t]) for i in range(num_L))
            # γ⁶·(q_max·ω)
            obj += quicksum(g6[i, t] * d['q_max'][i] * omega[i, t] for i in range(num_L))
            # γ⁷·h_max
            obj += quicksum(g7[i, t] * d['h_max_node'][i] for i in range(num_N))
            # γ⁹·(-q_min·ω)
            obj += quicksum(g9[i, t] * (-d['q_min'][i] * omega[i, t]) for i in range(num_L))
            
            # γ¹·d + γ⁸·d = γ¹·d_min + γ⁸·d_min + Δ·w (bilinear part via McCormick)
            for i in demand_indices:
                d_min_val = d['d_min_dro'][i, t]
                d_max_val = d['d_max_dro'][i, t]
                Delta = d_max_val - d_min_val
                if Delta < 1e-10:
                    obj += (g1[i, t] + g8[i, t]) * d_min_val
                else:
                    w = mc_vars[(i, t)]
                    # (γ¹+γ⁸)·d = (γ¹+γ⁸)·d_min + Δ·w
                    obj += (g1[i, t] + g8[i, t]) * d_min_val + Delta * w
            
            # -γ⁸·d ... wait, the γ⁸ term is already included above (γ⁸·d from neq8 RHS)
            # So the total bilinear is γ¹·d + γ⁸·d = (γ¹+γ⁸)·d ✓
            
            # Wait, I need to be careful. The γ⁸ term has RHS = d, so it contributes γ⁸·d.
            # I already included this in (γ¹+γ⁸)·d above. Let me remove the separate γ⁸·d.
            # Actually, above I have: (γ¹+γ⁸)·d = γ¹·d + γ⁸·d. Both contributions are there. ✓
            
            # DRO penalties
            obj += -quicksum(d_vars[(i, t)] * rho[i, t] for i in demand_indices)
            obj += -quicksum(k_vars[(i, t)] * psi[i, t] for i in demand_indices)
        
        m.setObjective(obj, GRB.MAXIMIZE)
        if time_limit is not None:
            m.Params.TimeLimit = time_limit
        m.optimize()
        
        # Extract dual solution
        dual_sol = {}
        if m.status == GRB.OPTIMAL or m.status == GRB.SUBOPTIMAL:
            for t in range(T):
                # Compute optimal demand values
                d_opt_t = np.zeros(num_N)
                for i in range(num_N):
                    if not demand_mask[i]:
                        d_opt_t[i] = d['mu_dro'][i, t]
                    else:
                        d_min_val = d['d_min_dro'][i, t]
                        d_max_val = d['d_max_dro'][i, t]
                        Delta = d_max_val - d_min_val
                        if Delta < 1e-10:
                            d_opt_t[i] = d_min_val
                        else:
                            z_val = z_vars[(i, t)].X
                            d_opt_t[i] = d_min_val + Delta * z_val
                
                dual_sol[t] = {
                    'gamma_1': g1.X[:, t].copy(),
                    'gamma_2': g2.X[:, t].copy(),
                    'gamma_3': g3.X[:, t].copy(),
                    'gamma_4': g4.X[:, t].copy(),
                    'gamma_5': g5.X[:, t].copy(),
                    'gamma_6': g6.X[:, t].copy(),
                    'gamma_7': g7.X[:, t].copy(),
                    'gamma_8': g8.X[:, t].copy(),
                    'gamma_9': g9.X[:, t].copy(),
                    'd_opt': d_opt_t,
                }
            # Store for q extraction (re-linearization)
            self._last_d_opt = np.column_stack([dual_sol[t]['d_opt'] for t in range(T)])
            self._last_y = {'l_Q': l_Q, 'h_T': h_T, 'omega': omega}
            return m.objVal, dual_sol, m.status
        else:
            # Farkas dual
            return -float('inf'), None, m.status


class DROMaster:
    """DRO master problem: first-stage variables + multi-cut Benders cuts + valid inequalities.
    
    Acceleration strategies (from Appendix A.3):
      1. Multi-cut: per-time-period δ_t instead of single aggregated δ
      2. Valid inequalities from Proposition: lower bounds on L_Q, H_T, ω coupling
      3. Optimize-on-demand: build fresh model each solve() call (avoids model bloat)
    """
    
    def __init__(self, data, verbose=0):
        self.d = data
        self.verbose = verbose
        self._model = None
    
    def _build_cut_for_period(self, ds, t, lQ_expr, ht_expr, omega_expr,
                              rho_expr=None, psi_expr=None):
        """Build a single-period Benders cut expression from dual solution ds (for time t).
        
        When rho_expr and psi_expr are provided (MVar objects from the Master),
        the cut includes the DRO penalty terms: -ρ·d_opt - ψ·|d_opt-μ|.
        This makes the cut valid for the full DRO objective with ambiguity set penalties.
        """
        d = self.d
        num_N, num_L = d['num_N'], d['num_L']
        A_diag = np.array([-1 if i in d['N_R'] else 1 for i in range(num_N)])
        
        # Deterministic part of RHS contributions
        # term1: γ¹·(A·l^Q + μ) 
        term1 = ds['gamma_1'] @ (A_diag * lQ_expr + d['mu_dro'][:, t])
        # term2: γ²·H_R_bar
        hr_val = d['H_R_bar_val']
        hr_vec = np.array([float(hr_val) if i in d['N_R'] else 0.0 for i in range(num_N)]) if np.isscalar(hr_val) else np.array([float(hr_val[i]) if i in d['N_R'] else 0.0 for i in range(num_N)])
        term2 = ds['gamma_2'] @ hr_vec
        # term3: γ³·H_T
        term3 = ds['gamma_3'] @ ht_expr
        # term4: γ⁴·(M(1-ω) - b̃)
        term4 = ds['gamma_4'] @ (d['M_big'] * (1 - omega_expr) - d['b_tilde_list'][:, t])
        # term5: γ⁵·(M(1-ω) + b̃)
        term5 = ds['gamma_5'] @ (d['M_big'] * (1 - omega_expr) + d['b_tilde_list'][:, t])
        # term6: γ⁶·(q_max·ω)
        term6 = ds['gamma_6'] @ (d['q_max'] * omega_expr)
        # term7: γ⁷·h_max
        term7 = ds['gamma_7'] @ d['h_max_node']
        # term8: γ⁸·μ (base) — corrected below for d_opt
        term8 = ds['gamma_8'] @ d['mu_dro'][:, t]
        # term9: γ⁹·(-q_min·ω)
        term9 = ds['gamma_9'] @ (-d['q_min'] * omega_expr)
        
        cut = term1 + term2 + term3 + term4 + term5 + term6 + term7 + term8 + term9
        
        # DRO correction: replace μ with d_opt, add -d·ρ - |d-μ|·ψ
        d_opt = ds.get('d_opt', d['mu_dro'][:, t])
        demand_indices = np.where(d['demand_node_mask'])[0]
        for i in demand_indices:
            d_opt_i = float(d_opt[i])
            mu_i = d['mu_dro'][i, t]
            # γ¹·(d_opt - μ) and γ⁸·(d_opt - μ)
            cut += ds['gamma_1'][i] * (d_opt_i - mu_i)
            cut += ds['gamma_8'][i] * (d_opt_i - mu_i)
        
        # DRO penalties: -ρ·d_opt - ψ·|d_opt-μ| (Lemma 2 dual contribution)
        if rho_expr is not None and psi_expr is not None:
            for i in demand_indices:
                d_opt_i = float(d_opt[i])
                mu_i = d['mu_dro'][i, t]
                cut += -rho_expr[i] * d_opt_i
                cut += -psi_expr[i] * abs(d_opt_i - mu_i)
        
        return cut
    
    def solve(self, optimality_cuts, feasibility_cuts=None,
              mip_start=None, time_limit=None, keep_last_cuts=None):
        """Build and solve the DRO master problem with multi-cut + valid inequalities.

        Args:
            optimality_cuts: list of dual solutions (each T per-period cuts)
            feasibility_cuts: list of feasibility dual solutions
            mip_start: dict with 'L_Q','H_T','Omega_M' for Gurobi MIP warm-start
            time_limit: max seconds for master solve (SUBOPTIMAL accepted)
            keep_last_cuts: if set, only keep last N optimality cuts (sparsification)
        """
        d = self.d
        T, num_N, num_L = d['T'], d['num_N'], d['num_L']

        # Cut sparsification: keep only most recent cuts to bound master size
        if keep_last_cuts is not None and len(optimality_cuts) > keep_last_cuts:
            optimality_cuts = optimality_cuts[-keep_last_cuts:]

        m = Model("dro_master")
        self._model = m
        m.Params.OutputFlag = 0
        m.Params.DualReductions = 0
        if time_limit is not None:
            m.Params.TimeLimit = time_limit
        m.Params.MIPFocus = 1 if time_limit is not None else 0
        
        # === Variables ===
        L_Q = m.addMVar((num_N, T), lb=-1000, ub=1000, name="L_Q")
        H_T = m.addMVar((num_N, T), lb=0, name="H_T")
        omega = m.addMVar((num_L, T), vtype=GRB.BINARY, name="omega")
        
        # === DRO penalty variables (ρ, ψ) for ambiguity set dual ===
        # ρ penalizes linear deviation from mean, ψ penalizes absolute deviation
        # Only demand nodes have non-zero μ and η, so ρ,ψ for non-demand nodes
        # have zero objective coefficient (μ=0, η=0) and naturally stay at lb=0.
        rho = m.addMVar((num_N, T), lb=0, name="rho")
        psi = m.addMVar((num_N, T), lb=0, name="psi")
        
        # === Strategy 1: MULTI-CUT ===
        # δ_t for each time period (instead of single δ)
        # Subproblem cost is always ≥ 0: δ_t represents recourse cost per period
        delta = m.addMVar(T, lb=0, name="delta")
        
        # === Switching cost linearization ===
        z_cost_expr = 0
        omega_init = d.get('Omega_M_init', np.zeros(num_L))
        for t in range(T):
            z_t = m.addMVar(num_L, lb=0, name=f"z_sw_{t}")
            if t == 0:
                m.addConstr(z_t >= omega[:, t] - omega_init, name=f"sw_pos_t{t}")
                m.addConstr(z_t >= omega_init - omega[:, t], name=f"sw_neg_t{t}")
            else:
                m.addConstr(z_t >= omega[:, t] - omega[:, t-1], name=f"sw_pos_t{t}")
                m.addConstr(z_t >= omega[:, t-1] - omega[:, t], name=f"sw_neg_t{t}")
            z_cost_expr += quicksum(d['cost_c_M'][i] * z_t[i] for i in range(num_L))
        
        # === First-stage constraints ===
        H_T_init_arr = d.get('H_T_init', 0.0)
        for t in range(T):
            for i in d['N_T']:
                init_i = H_T_init_arr[i] if not np.isscalar(H_T_init_arr) else float(H_T_init_arr)
                if t == 0:
                    m.addConstr(L_Q[i, t] == H_T[i, t] - init_i)
                else:
                    m.addConstr(L_Q[i, t] == H_T[i, t] - H_T[i, t-1])
        
        for i in d['N_J']:
            for t in range(T):
                m.addConstr(L_Q[i, t] == 0)
        
        for i in d['L_P']:
            for t in range(T):
                m.addConstr(omega[i, t] == 1)
        
        H_T_bar_max = d['H_T_bar_max']
        for i in d['N_T']:
            mv = float(H_T_bar_max[i] if not np.isscalar(H_T_bar_max) else H_T_bar_max)
            for t in range(T):
                m.addConstr(H_T[i, t] <= mv)
        
        for i in range(num_N):
            if i not in d['N_T']:
                for t in range(T):
                    m.addConstr(H_T[i, t] == 0)
        
        # === Strategy 2: VALID INEQUALITIES (Proposition in Appendix A.3) ===
        N_R_list = sorted(d['N_R'])
        N_T_list = sorted(d['N_T'])
        S_Tank = float(d.get('S_Tank', 1.0))
        Delta_t = float(d.get('Delta', 1.0))
        d_max_arr = d.get('d_max', d.get('mu_dro', np.zeros((num_N, T))))
        if d_max_arr.shape[1] < T:
            d_max_arr = np.tile(d_max_arr, (1, T // d_max_arr.shape[1] + 1))[:, :T]
        
        for t in range(T):
            # V1: Reservoir leakage ≤ Tank leakage + max demand at tanks
            reservoir_lq = quicksum(L_Q[i, t] for i in N_R_list)
            tank_lq = quicksum(L_Q[i, t] for i in N_T_list)
            tank_d_max = sum(float(d_max_arr[i, t]) for i in N_T_list)
            m.addConstr(reservoir_lq <= tank_lq + tank_d_max, name=f"VI1_t{t}")
            
            # V2: Tank head lower bound
            tank_h = quicksum(H_T[i, t] for i in N_T_list)
            if t == 0:
                if np.isscalar(H_T_init_arr):
                    tank_h_prev = len(N_T_list) * float(H_T_init_arr)
                else:
                    tank_h_prev = sum(float(H_T_init_arr[i]) for i in N_T_list)
            else:
                tank_h_prev = quicksum(H_T[i, t-1] for i in N_T_list)
            flow_from_reservoir = reservoir_lq - tank_d_max
            m.addConstr(tank_h >= tank_h_prev + (Delta_t / S_Tank) * flow_from_reservoir, name=f"VI2_t{t}")
        
        # V3: Pump-valve coupling (pumps ∈ L_U, tank-inlet valves ∈ V^T)
        L_U_list = sorted(d['L_U'])
        L_V_list = sorted(d['L_V'])
        # Tank inlet valves: (i,j) ∈ L_V and j ∈ N_T
        V_T = [v for v in L_V_list if v in range(num_L)]
        # Actually need edge→node mapping; approximate: valve indices that end at tanks
        # For simplicity, use all valves (or derive from topology)
        if len(L_U_list) > 0 and len(V_T) > 0:
            n_U = len(L_U_list)
            n_VT = len(V_T)
            for t in range(T):
                pump_sum = quicksum(omega[i, t] for i in L_U_list)
                valve_sum = quicksum(omega[v, t] for v in V_T)
                m.addConstr(valve_sum >= pump_sum / n_U, name=f"VI3a_t{t}")
                m.addConstr(valve_sum <= n_VT * pump_sum, name=f"VI3b_t{t}")
        
        # V4: Pump ordering symmetry-breaking (if ≥2 pumps)
        if len(L_U_list) >= 2:
            for idx in range(len(L_U_list) - 1):
                i1, i2 = L_U_list[idx], L_U_list[idx + 1]
                for t in range(T):
                    m.addConstr(omega[i1, t] <= omega[i2, t], name=f"VI4_{i1}_{i2}_t{t}")
        
        # === Strategy 2b: ENHANCED VALID INEQUALITIES (topology-based) ===
        G_mat = d['G']
        N_R_list = sorted(d['N_R'])
        
        # V5: Reservoir-outgoing edge critical-path inequality
        # Identify edges outgoing from reservoirs (essential for water supply)
        res_outgoing_edges = []
        for e in range(num_L):
            for r in N_R_list:
                if G_mat[r, e] == -1:  # edge tail is reservoir
                    res_outgoing_edges.append(e)
        
        if res_outgoing_edges:
            # If ALL reservoir-outgoing edges are OFF, shortage >= total_demand
            c3_val = float(max(d['cost_c_3'])) if 'cost_c_3' in d else 5000.0
            total_dem = float(np.sum(d['mu_dro']))
            avg_dem_t = total_dem / max(T, 1)
            
            for t in range(T):
                res_omega_sum = quicksum(omega[e, t] for e in res_outgoing_edges)
                n_res_out = len(res_outgoing_edges)
                # delta_t >= c3 * avg_dem_t * (n_res_out - sum_omega) / n_res_out
                m.addConstr(
                    delta[t] >= c3_val * avg_dem_t * (n_res_out - res_omega_sum) / max(n_res_out, 1),
                    name=f"VI5_res_t{t}"
                )
        
        # V6: Aggregate pump-capacity shortage bound
        # If total pump capacity < total demand, shortage is likely
        L_U_sorted = sorted(d['L_U'])
        n_U = len(L_U_sorted)
        if n_U > 0 and 'q_max' in d:
            c3_val = float(max(d['cost_c_3'])) if 'cost_c_3' in d else 5000.0
            total_dem = float(np.sum(d['mu_dro']))
            avg_dem_t = total_dem / max(T, 1)
            max_pump_cap = float(np.sum([d['q_max'][p] for p in L_U_sorted]))
            
            if max_pump_cap > 1e-10:
                for t in range(T):
                    pump_omega_sum = quicksum(omega[p, t] for p in L_U_sorted)
                    pump_cap_t = quicksum(d['q_max'][p] * omega[p, t] for p in L_U_sorted)
                    # delta_t >= c3 * max(0, avg_dem_t - pump_capacity_t)
                    # Linear relaxation: delta_t >= c3 * avg_dem_t - c3 * pump_cap_t
                    m.addConstr(
                        delta[t] >= c3_val * avg_dem_t - c3_val * pump_cap_t,
                        name=f"VI6_pumpcap_t{t}"
                    )
        
        # V7: Per-pump lower bound on shortage (if pump p is OFF, delta >= some bound)
        # This is a relaxed bound: delta >= c3 * avg_dem * (1 - omega_p) / n_U
        if n_U > 0:
            c3_val = float(max(d['cost_c_3'])) if 'cost_c_3' in d else 5000.0
            total_dem = float(np.sum(d['mu_dro']))
            avg_dem_t = total_dem / max(T, 1)
            for pump in L_U_sorted:
                for t in range(T):
                    m.addConstr(
                        delta[t] >= c3_val * avg_dem_t * (1 - omega[pump, t]) / max(n_U * 4, 1),
                        name=f"VI7_p{pump}_t{t}"
                    )
        
        # === Multi-cut Benders cuts ===
        # For each subproblem solution, add T per-period cuts (δ_t ≥ cut_t)
        for cut_idx, dual_sol in enumerate(optimality_cuts):
            for t in range(T):
                ds = dual_sol[t]
                cut_expr = self._build_cut_for_period(
                    ds, t, L_Q[:, t], H_T[:, t], omega[:, t],
                    rho_expr=rho[:, t], psi_expr=psi[:, t]
                )
                m.addConstr(delta[t] >= cut_expr, name=f"dro_opt_c{cut_idx}_t{t}")
        
        # Feasibility cuts (multi-cut style: 0 ≥ cut_t for each t)
        if feasibility_cuts:
            for cut_idx, dual_sol in enumerate(feasibility_cuts):
                for t in range(T):
                    ds = dual_sol[t]
                    cut_expr = self._build_cut_for_period(
                        ds, t, L_Q[:, t], H_T[:, t], omega[:, t],
                        rho_expr=rho[:, t], psi_expr=psi[:, t]
                    )
                    m.addConstr(0 >= cut_expr, name=f"dro_feas_c{cut_idx}_t{t}")
        
        # === Objective (multi-cut: Σ δ_t + DRO penalty Σ(μ·ρ + η·ψ)) ===
        lq_cost = quicksum(d['cost_c_R'][i] * L_Q[i, t] for i in range(num_N) for t in range(T))
        ht_cost = quicksum(d['cost_c_T'][i] * H_T[i, t] for i in range(num_N) for t in range(T))
        
        # DRO penalties: ρ·μ + ψ·η (dual variables × ambiguity set parameters)
        demand_indices = np.where(d['demand_node_mask'])[0]
        dro_penalty = quicksum(
            rho[i, t] * d['mu_dro'][i, t] + psi[i, t] * d['eta_dro'][i, t]
            for i in demand_indices for t in range(T)
        )
        
        obj = lq_cost + ht_cost + z_cost_expr + quicksum(delta[t] for t in range(T)) + dro_penalty
        m.setObjective(obj, GRB.MINIMIZE)

        # MIP warm-start from previous iteration's solution
        if mip_start is not None:
            try:
                for i in range(num_N):
                    for t in range(T):
                        L_Q[i, t].Start = float(mip_start['L_Q'][i, t])
                        H_T[i, t].Start = float(mip_start['H_T'][i, t])
                for i in range(num_L):
                    for t in range(T):
                        omega[i, t].Start = float(mip_start['Omega_M'][i, t])
            except Exception:
                pass  # warm-start is best-effort

        m.optimize()
        
        if m.status == GRB.OPTIMAL or m.status == GRB.SUBOPTIMAL:
            y_dict = {
                'L_Q': L_Q.X, 'H_T': H_T.X, 'Omega_M': np.round(omega.X),
                'rho': rho.X, 'psi': psi.X,
            }
            return y_dict, m.objVal
        else:
            # Diagnosis on failure
            if self.verbose:
                print(f"  DRO Master: status={m.status}, opt_cuts={len(optimality_cuts)}, feas_cuts={len(feasibility_cuts or [])}")
                if m.status == GRB.INF_OR_UNBD:
                    m.Params.DualReductions = 0
                    m.optimize()
            return None, -float('inf')


class DROBenders:
    """Benders decomposition for the DRO-WSN model."""
    
    def __init__(self, data, verbose=0, max_iter=200, eps=1e-4, use_pareto_duals=True):
        self.d = data
        self.verbose = verbose
        self.max_iter = max_iter
        self.eps = eps
        self.use_pareto_duals = use_pareto_duals
        self.optimality_cuts = []
        self.feasibility_cuts = []
        self.LB = -float('inf')
        self.UB = float('inf')
        self.iteration_log = []
        self._final_q = None  # stored for post-convergence error check
    
    def _make_initial_y(self, pumps_on=True):
        """Create feasible initial y, trying multiple configurations.

        FIX: Try multiple L_Q/omega configurations and verify subproblem
        feasibility internally. Order: (1) pumps_ON + tank L_Q=0,
        (2) pumps_OFF, (3) pumps_ON + original tank supply.
        Returns the first feasible config found.
        """
        d = self.d
        T, num_N, num_L = d['T'], d['num_N'], d['num_L']
        H_T_init = d['H_T_init']
        if np.isscalar(H_T_init):
            H_T = np.ones((num_N, T)) * H_T_init
        else:
            H_T = np.tile(H_T_init.reshape(-1, 1), (1, T))
        
        # Build candidate configurations
        candidates = []
        
        # Config 1: pumps ON, tank L_Q = 0
        L_Q1 = np.zeros((num_N, T))
        omega1 = np.ones((num_L, T))
        for i in d['L_V']:
            omega1[i, :] = 0
        for i in d['L_U']:
            omega1[i, :] = 1
        candidates.append(('pumps_ON+LQ0', L_Q1, H_T.copy(), omega1))
        
        # Config 2: pumps OFF
        L_Q2 = np.zeros((num_N, T))
        omega2 = np.ones((num_L, T))
        for i in d['L_V']:
            omega2[i, :] = 0
        for i in d['L_U']:
            omega2[i, :] = 0
        candidates.append(('pumps_OFF', L_Q2, H_T.copy(), omega2))
        
        # Config 3: pumps ON + tanks supply (original heuristic)
        L_Q3 = np.zeros((num_N, T))
        omega3 = np.ones((num_L, T))
        for i in d['L_V']:
            omega3[i, :] = 0
        for i in d['L_U']:
            omega3[i, :] = 1
        for i in d['N_T']:
            L_Q3[i, :] = np.maximum(0, -d['mu'][i, :])
        candidates.append(('pumps_ON+tank_supply', L_Q3, H_T.copy(), omega3))
        
        # Test each config for subproblem feasibility (at nominal demand)
        # FIX: Internal feasibility check via deterministic recourse LP
        base = WSNBendersBase(d)
        for name, lq, ht, om in candidates:
            y = {'L_Q': lq, 'H_T': ht, 'Omega_M': om}
            result = base.solve_subproblem_gurobi(y)
            if result is not None and result[0] is not None and result[2] == 2:  # OPTIMAL
                if self.verbose:
                    zeta_sum = float(result[3]['zeta'].sum()) if result[3] is not None else 0
                    print(f"  Initial y [{name}]: FEASIBLE, zeta={zeta_sum:.4f}")
                return lq, ht, om
        
        # Fallback: return first config (solve() will handle infeasibility)
        if self.verbose:
            print(f"  Initial y: NO feasible config found, using pumps_ON+LQ0")
        return L_Q1, H_T, omega1
    
    
    def _generate_extreme_cuts(self, sp_solver, L_Q_base=None, H_T_base=None, verbose=True):
        """Pre-compute Benders cuts for extreme pump configurations.
        
        Evaluates the DRO subproblem at all combinatorially-extreme pump
        configurations (all ON, all OFF, one OFF, one ON per period, etc.)
        and generates optimality cuts. These pre-computed cuts dramatically
        tighten the master problem's lower bound.
        
        Returns:
            List of dual_sol dicts to add as initial optimality cuts.
        """
        d = self.d
        T, num_N, num_L = d['T'], d['num_N'], d['num_L']
        L_U_list = sorted(d['L_U'])
        
        if L_Q_base is None:
            L_Q_base = np.zeros((num_N, T))
        if H_T_base is None:
            ht_init = d.get('H_T_init', 2.0)
            H_T_base = np.ones((num_N, T)) * float(ht_init if np.isscalar(ht_init) else ht_init[0])
        
        # Baseline omega: non-pump edges=1, valves=0, pumps=free
        omega_base = np.ones((num_L, T))
        for v in d['L_V']:
            omega_base[v, :] = 0
        
        # Save original linearization
        B_orig = d['B_tilde_list'].copy()
        b_orig = d['b_tilde_list'].copy()
        
        # === Generate candidate configurations ===
        # FIX: Only 4 key config types, removed allOn_xp{t} configurations
        configs = []
        
        # 1. All pumps ON all periods
        omega = omega_base.copy()
        for u in L_U_list:
            omega[u, :] = 1
        configs.append(('all_ON', omega))
        
        # 2. All pumps OFF all periods
        omega = omega_base.copy()
        for u in L_U_list:
            omega[u, :] = 0
        configs.append(('all_OFF', omega))
        
        # 3. One pump OFF all periods, others ON
        for pump in L_U_list:
            omega = omega_base.copy()
            for u in L_U_list:
                omega[u, :] = 1 if u != pump else 0
            configs.append((f'p{pump}_OFF', omega))
        
        # 4. Only one pump ON at a specific time, all others OFF everywhere
        # FIX: skip per-period configs for large T (they explode combinatorially:
        #      nU*T configs each requiring a full DRO SP solve). Global configs
        #      (all_ON/all_OFF/pump_OFF) suffice to seed the master LB.
        if T * len(L_U_list) <= 24:
            for pump in L_U_list:
                for t in range(T):
                    omega = omega_base.copy()
                    for u in L_U_list:
                        omega[u, :] = 0
                    omega[pump, t] = 1
                    configs.append((f'only_p{pump}_t{t}', omega))
        
        # FIX: Deduplicate configurations (same omega matrix → skip)
        seen_hashes = set()
        unique_configs = []
        for label, omega_c in configs:
            h = hash(omega_c.tobytes())
            if h not in seen_hashes:
                seen_hashes.add(h)
                unique_configs.append((label, omega_c))
        if len(unique_configs) < len(configs) and verbose:
            print(f"  Dedup: {len(configs)}→{len(unique_configs)} extreme configurations")
        configs = unique_configs
        
        cuts = []
        zeros_NxT = np.zeros((num_N, T))
        
        for label, omega_c in configs:
            d['B_tilde_list'] = B_orig.copy()
            d['b_tilde_list'] = b_orig.copy()
            
            sp_obj, dual_sol, status = sp_solver.solve(
                L_Q_base, H_T_base, omega_c, zeros_NxT, zeros_NxT, verbose=False
            )
            
            if status in (GRB.OPTIMAL, GRB.SUBOPTIMAL):
                # One re-linearization pass with subproblem q for tighter cut
                q_ref = sp_solver.extract_q_from_model()
                if q_ref is not None and np.any(np.abs(q_ref) > 1e-10):
                    update_linearization(d, q_ref)
                    sp_obj2, dual_sol2, status2 = sp_solver.solve(
                        L_Q_base, H_T_base, omega_c, zeros_NxT, zeros_NxT, verbose=False
                    )
                    if status2 in (GRB.OPTIMAL, GRB.SUBOPTIMAL):
                        dual_sol = dual_sol2
                        sp_obj = sp_obj2
                
                cuts.append(dual_sol)
                if verbose:
                    print(f"  Pre-cut [{label:>25s}]: sp={sp_obj:>10.2f}")
        
        # Restore original
        d['B_tilde_list'] = B_orig
        d['b_tilde_list'] = b_orig
        return cuts
    
    def _get_pareto_optimal_duals(self, sp_solver, dual_sol_reg, rho_k, psi_k, sp_value_k,
                                   L_Q_k, H_T_k, omega_k, verbose=False):
        """Solve auxiliary LP to find Pareto-optimal duals.
        
        Magnanti-Wong approach: among all dual solutions optimal at y_k,
        find the one that maximizes the dual objective at a core point y_0.
        This produces tighter Benders cuts.
        
        The auxiliary LP fixes optimal demand (z binary = z*_k from MILP solve),
        making the subproblem a pure LP over the dual polyhedron.
        
        Args:
            sp_solver: DROSubproblem instance (just solved at y_k)
            dual_sol_reg: regular dual solution (for fallback)
            rho_k, psi_k: DRO penalty variables at current iteration
            sp_value_k: SP objective value from regular MILP solve
            L_Q_k, H_T_k, omega_k: first-stage solution at current iteration
            verbose: print extra info
        
        Returns:
            Pareto-optimal dual_sol (same format as DROSubproblem.solve())
        """
        d = self.d
        T, num_N, num_L = d['T'], d['num_N'], d['num_L']
        demand_mask = d['demand_node_mask']
        demand_indices = np.where(demand_mask)[0]
        
        # Build fixed demand from optimal MILP solution
        d_fixed = np.zeros((num_N, T))
        k_fixed = np.zeros((num_N, T))
        for t in range(T):
            d_opt_t = dual_sol_reg[t]['d_opt']
            for i in demand_indices:
                d_i = float(d_opt_t[i])
                mu_i = d['mu_dro'][i, t]
                d_fixed[i, t] = d_i
                k_fixed[i, t] = abs(d_i - mu_i)
            for i in set(range(num_N)) - set(demand_indices):
                d_fixed[i, t] = d['mu_dro'][i, t]
        
        # Core point: interior of first-stage feasible region
        omega_core = np.ones((num_L, T)) * 0.5
        for v in d['L_V']:
            omega_core[v, :] = 0  # valves always 0
        L_Q_core = np.zeros((num_N, T))
        H_T_core_val = d.get('H_T_init', 2.0)
        if np.isscalar(H_T_core_val):
            H_T_core = np.ones((num_N, T)) * float(H_T_core_val)
        else:
            H_T_core = np.tile(H_T_core_val.reshape(-1, 1), (1, T))
        rho_core = np.zeros((num_N, T))
        psi_core = np.zeros((num_N, T))
        for i in demand_indices:
            for t in range(T):
                rho_core[i, t] = 0.001
                psi_core[i, t] = 0.001
        
        # === Build auxiliary LP model ===
        G = d['G']
        B_tilde = d['B_tilde_list']
        b_tilde = d['b_tilde_list']
        c3_max = max(abs(d['cost_c_3'].max()), 1.0)
        # FIX: Increased M_dual bounds for better numerical stability
        M_dual = max(c3_max * 10, 10000.0)
        
        I_R = np.zeros((num_N, num_N))
        for i in d['N_R']: I_R[i, i] = 1
        I_T_mat = np.zeros((num_N, num_N))
        for i in d['N_T']: I_T_mat[i, i] = 1
        A_diag = np.array([-1.0 if i in d['N_R'] else 1.0 for i in range(num_N)])
        
        m = Model("dro_sp_pareto")
        m.Params.OutputFlag = 0
        m.Params.InfUnbdInfo = 1
        # FIX: NumericFocus and tighter tolerance for Pareto LP
        m.Params.NumericFocus = 1
        m.Params.FeasibilityTol = 1e-6
        
        # γ variables (same as regular SP)
        g1 = m.addMVar((num_N, T), lb=-M_dual, ub=M_dual, name="g1")
        g2 = m.addMVar((num_N, T), lb=-M_dual, ub=M_dual, name="g2")
        g3 = m.addMVar((num_N, T), lb=-M_dual, ub=M_dual, name="g3")
        g4 = m.addMVar((num_L, T), lb=-M_dual, ub=0, name="g4")
        g5 = m.addMVar((num_L, T), lb=-M_dual, ub=0, name="g5")
        g6 = m.addMVar((num_L, T), lb=-M_dual, ub=0, name="g6")
        g7 = m.addMVar((num_N, T), lb=-M_dual, ub=0, name="g7")
        g8 = m.addMVar((num_N, T), lb=-M_dual, ub=0, name="g8")
        g9 = m.addMVar((num_L, T), lb=-M_dual, ub=0, name="g9")
        
        # Dual feasibility constraints (same as regular SP)
        for t in range(T):
            for i in range(num_L):
                q_term = quicksum(G[j, i] * g1[j, t] for j in range(num_N))
                q_term += B_tilde[i, t] * (g4[i, t] - g5[i, t])
                q_term += g6[i, t] - g9[i, t]
                m.addConstr(q_term <= d['cost_c_1'][i], name=f"dual_q_{i}_t{t}")
            for i in range(num_N):
                h_term = I_R[i, i] * g2[i, t] + I_T_mat[i, i] * g3[i, t] + g7[i, t]
                h_term += quicksum(G[i, j] * (g4[j, t] - g5[j, t]) for j in range(num_L))
                m.addConstr(h_term <= d['cost_c_2'][i], name=f"dual_h_{i}_t{t}")
            for i in range(num_N):
                m.addConstr(g1[i, t] + g8[i, t] >= -d['cost_c_3'][i], name=f"dual_zeta_{i}_t{t}")
        
        # Helper to build the γ · RHS_base(y) + (γ¹+γ⁸)·d_fixed expression
        def build_dual_expr(l_Q, h_T, omega):
            expr = 0
            h_r_bar_val = d['H_R_bar_val']
            if np.isscalar(h_r_bar_val):
                h_r_bar = np.array([float(h_r_bar_val) if i in d['N_R'] else 0.0 for i in range(num_N)])
            else:
                h_r_bar = np.array([float(h_r_bar_val[i]) if i in d['N_R'] else 0.0 for i in range(num_N)])
            for t in range(T):
                expr += quicksum(g1[i, t] * A_diag[i] * l_Q[i, t] for i in range(num_N))
                expr += quicksum(g2[i, t] * h_r_bar[i] for i in range(num_N))
                expr += quicksum(g3[i, t] * I_T_mat[i, i] * h_T[i, t] for i in range(num_N))
                expr += quicksum(g4[i, t] * (d['M_big'] * (1.0 - omega[i, t]) - b_tilde[i, t]) for i in range(num_L))
                expr += quicksum(g5[i, t] * (d['M_big'] * (1.0 - omega[i, t]) + b_tilde[i, t]) for i in range(num_L))
                expr += quicksum(g6[i, t] * d['q_max'][i] * omega[i, t] for i in range(num_L))
                expr += quicksum(g7[i, t] * d['h_max_node'][i] for i in range(num_N))
                expr += quicksum(g9[i, t] * (-d['q_min'][i] * omega[i, t]) for i in range(num_L))
                # (γ¹+γ⁸)·d_fixed (linear — no bilinear since d is fixed)
                for i in demand_indices:
                    expr += (g1[i, t] + g8[i, t]) * float(d_fixed[i, t])
            return expr
        
        # Objective: maximize at core point (omitting -ρ·d - ψ·k, which are constants)
        obj_core = build_dual_expr(L_Q_core, H_T_core, omega_core)
        m.setObjective(obj_core, GRB.MAXIMIZE)
        
        # Optimality constraint: SP at y_k must equal known value
        # SP_value_k = γ·RHS_base(y_k) + (γ¹+γ⁸)·d* - ρ_k·d* - ψ_k·k*
        # → γ·RHS_base(y_k) + (γ¹+γ⁸)·d* = SP_value_k + ρ_k·d* + ψ_k·k*
        opt_rhs = float(sp_value_k + np.sum(rho_k * d_fixed) + np.sum(psi_k * k_fixed))
        obj_at_k = build_dual_expr(L_Q_k, H_T_k, omega_k)
        m.addConstr(obj_at_k == opt_rhs, name="pareto_optimality")
        
        m.optimize()
        
        if m.status == GRB.OPTIMAL or m.status == GRB.SUBOPTIMAL:
            if verbose:
                print(f"    Pareto aux SP: obj_core={m.objVal:.4f}, status={m.status}")
            pareto_dual = {}
            for t in range(T):
                pareto_dual[t] = {
                    'gamma_1': g1.X[:, t].copy(),
                    'gamma_2': g2.X[:, t].copy(),
                    'gamma_3': g3.X[:, t].copy(),
                    'gamma_4': g4.X[:, t].copy(),
                    'gamma_5': g5.X[:, t].copy(),
                    'gamma_6': g6.X[:, t].copy(),
                    'gamma_7': g7.X[:, t].copy(),
                    'gamma_8': g8.X[:, t].copy(),
                    'gamma_9': g9.X[:, t].copy(),
                    'd_opt': d_fixed[:, t].copy(),
                }
            return pareto_dual
        else:
            # FIX: Try simplified Pareto before full fallback
            if verbose:
                print(f"    Pareto aux SP FAILED: status={m.status}, trying simplified...")
            try:
                m2 = m.copy()
                m2.Params.NumericFocus = 2
                # Relax optimality constraint to inequality with small tolerance
                opt_constr = m2.getConstrByName("pareto_optimality")
                if opt_constr is not None:
                    opt_constr.Sense = GRB.LESS_EQUAL
                    opt_constr.RHS = opt_rhs + 1e-3 * max(abs(opt_rhs), 1.0)
                m2.optimize()
                if m2.status in (GRB.OPTIMAL, GRB.SUBOPTIMAL):
                    if verbose:
                        print(f"    Simplified Pareto aux SP succeeded: obj_core={m2.objVal:.4f}")
                    pareto_dual = {}
                    for t in range(T):
                        pareto_dual[t] = {
                            'gamma_1': g1.X[:, t].copy(),
                            'gamma_2': g2.X[:, t].copy(),
                            'gamma_3': g3.X[:, t].copy(),
                            'gamma_4': g4.X[:, t].copy(),
                            'gamma_5': g5.X[:, t].copy(),
                            'gamma_6': g6.X[:, t].copy(),
                            'gamma_7': g7.X[:, t].copy(),
                            'gamma_8': g8.X[:, t].copy(),
                            'gamma_9': g9.X[:, t].copy(),
                            'd_opt': d_fixed[:, t].copy(),
                        }
                    return pareto_dual
            except Exception:
                pass
            
            if verbose:
                print(f"    Pareto aux SP: simplified also failed, falling back to regular duals")
            return dual_sol_reg
    
    def solve(self, y_init=None):
        """Solve the DRO-WSN model via Benders decomposition with sequential re-linearization.
        
        Each Benders iteration:
          1. Update linearization at q from previous iteration
          2. Solve DRO subproblem (MILP: worst-case demand + dual)
          3. Extract new q from subproblem constraint duals
          4. Update linearization at new q (re-linearize)
          5. Re-solve DRO subproblem with updated B_tilde/b_tilde
          6. Generate Benders cut from converged subproblem
          7. Solve master for new first-stage decisions
        """
        d = self.d
        T = d['T']
        num_N, num_L = d['num_N'], d['num_L']
        self.best_y = None
        
        # Initial y (try pumps ON first, fall back to OFF)
        if y_init is None:
            L_Q, H_T, omega = self._make_initial_y(pumps_on=True)
        else:
            L_Q, H_T, omega = y_init['L_Q'], y_init['H_T'], y_init['Omega_M']
        
        # Create subproblem solver
        sp_solver = DROSubproblem(d, verbose=self.verbose)
        master_solver = DROMaster(d, verbose=self.verbose)
        
        # === Pre-compute extreme-configuration cuts for rapid convergence ===
        pre_cuts = self._generate_extreme_cuts(sp_solver, L_Q_base=L_Q, H_T_base=H_T,
                                                 verbose=(self.verbose > 1))
        self.optimality_cuts.extend(pre_cuts)
        if self.verbose and pre_cuts:
            print(f"  Pre-computed {len(pre_cuts)} extreme-configuration cuts ({sp_solver.d['T']} periods)")
        
        # Initial q reference: MUST be non-zero or B̃=0 breaks energy constraints
        if y_init is not None and 'q_ref' in y_init:
            q_ref = y_init['q_ref'].copy()
        else:
            q_norm = d.get('q_normal', 0.4 * d['q_max'])
            q_ref = np.tile(q_norm.reshape(-1, 1), (1, d['T']))
        
        # Compute initial UB using current y
        sp_obj, dual_sol, status = sp_solver.solve(L_Q, H_T, omega, 
            np.zeros((num_N, T)), np.zeros((num_N, T)), verbose=(self.verbose > 1))
        if status == GRB.OPTIMAL or status == GRB.SUBOPTIMAL:
            self.optimality_cuts.append(dual_sol)
            obj_first = sum(
                d['cost_c_R'] @ L_Q[:, t] + d['cost_c_T'] @ H_T[:, t]
                + d['cost_c_M'] @ np.abs(omega[:, t] - (d['Omega_M_init'] if t == 0 else omega[:, t-1]))
                for t in range(T)
            )
            self.UB = obj_first + sp_obj
            if self.verbose:
                print(f"Initial SP: obj={sp_obj:.4f}, UB={self.UB:.4f}")
            # FIX: only overwrite q_ref if primal extraction returned non-trivial flow
            q_new = sp_solver.extract_q_from_model()
            if q_new.max() > 1e-6:
                q_ref = q_new
            if self.verbose:
                print(f"  Initial q range: [{q_ref.min():.4e}, {q_ref.max():.4e}]")
        else:
            L_Q, H_T, omega = self._make_initial_y(pumps_on=False)
            sp_obj, dual_sol, status = sp_solver.solve(L_Q, H_T, omega, 
                np.zeros((num_N, T)), np.zeros((num_N, T)))
            if status == GRB.OPTIMAL or status == GRB.SUBOPTIMAL:
                self.optimality_cuts.append(dual_sol)
                obj_first = sum(
                    d['cost_c_R'] @ L_Q[:, t] + d['cost_c_T'] @ H_T[:, t]
                    + d['cost_c_M'] @ np.abs(omega[:, t] - (d['Omega_M_init'] if t == 0 else omega[:, t-1]))
                    for t in range(T)
                )
                self.UB = obj_first + sp_obj
                q_ref = sp_solver.extract_q_from_model()
                if self.verbose:
                    print(f"  Initial y pumps OFF: SP={sp_obj:.4f}, UB={self.UB:.4f}")
            else:
                if self.verbose:
                    print(f"  Initial y failed: status={status}")
                return None, None, None, 0, 0, []
        
        it = 0
        start_time = time.time()
        
        # Current ρ, ψ (from Master; initially 0 before first Master solve)
        rho_curr = np.zeros((num_N, T))
        psi_curr = np.zeros((num_N, T))
        
        while it < self.max_iter:
            it += 1
            iter_start = time.time()
            
            # === Re-linearization inner loop (iterate until q converges) ===
            # FIX: Add damping, oscillation detection, reduce max_relin 15→8
            q_prev = q_ref.copy()
            n_relin = 0
            max_relin = 8          # FIX: reduced from 15
            relin_tol = 1e-4
            osc_count = 0          # FIX: oscillation counter
            prev_q_change = None   # FIX: track change history
            
            for relin in range(max_relin):
                update_linearization(d, q_ref)
                sp_obj, dual_sol, status = sp_solver.solve(L_Q, H_T, omega,
                    rho_curr, psi_curr)
                
                if status != GRB.OPTIMAL and status != GRB.SUBOPTIMAL:
                    break
                
                q_new = sp_solver.extract_q_from_model()
                n_relin = relin + 1
                
                if q_ref is not None:
                    # FIX: Damping — blend new with previous to smooth oscillations
                    q_new = 0.5 * q_new + 0.5 * q_ref
                    q_change = np.max(np.abs(q_new - q_ref))
                    if self.verbose > 1:
                        print(f"    relin {n_relin}: q_change={q_change:.6e}")
                    # FIX: Oscillation detection — if q_change increases 3x, break
                    if prev_q_change is not None and q_change > prev_q_change * 0.95:
                        osc_count += 1
                    else:
                        osc_count = 0
                    prev_q_change = q_change
                    if osc_count >= 3:
                        if self.verbose > 1:
                            print(f"    relin: oscillation detected, breaking at {n_relin}")
                        break
                    if q_change < relin_tol:
                        break
                
                q_ref = q_new.copy()
            
            # Store final reference flow for error computation
            self._final_q = q_ref.copy() if q_ref is not None else None
            
            if n_relin > 0:
                q_ref = q_new.copy()
            
            if status == GRB.OPTIMAL or status == GRB.SUBOPTIMAL:
                if self.use_pareto_duals:
                    # === Magnanti-Wong: solve auxiliary LP for Pareto-optimal duals ===
                    # Among all dual solutions optimal at y_k (same SP value),
                    # find the one that maxes the dual objective at core point y_0.
                    # This tightens Benders cuts by centering γ in the optimal face.
                    cut_dual = self._get_pareto_optimal_duals(
                        sp_solver, dual_sol, rho_curr, psi_curr, sp_obj,
                        L_Q, H_T, omega, verbose=(self.verbose > 1)
                    )
                else:
                    cut_dual = dual_sol
                self.optimality_cuts.append(cut_dual)
                
                # Compute UB (full DRO objective: first_stage + ρ·μ + ψ·η + SP)
                obj_first = sum(
                    d['cost_c_R'] @ L_Q[:, t] + d['cost_c_T'] @ H_T[:, t]
                    + d['cost_c_M'] @ np.abs(omega[:, t] - (d['Omega_M_init'] if t == 0 else omega[:, t-1]))
                    for t in range(T)
                )
                # DRO penalty term: ρ·μ + ψ·η (Lemma 2 objective)
                dro_penalty = float(np.sum(rho_curr * d['mu_dro']) + np.sum(psi_curr * d['eta_dro']))
                ub_candidate = obj_first + dro_penalty + sp_obj
                if ub_candidate < self.UB:
                    self.UB = ub_candidate
                    self.best_y = {'L_Q': L_Q.copy(), 'H_T': H_T.copy(), 'Omega_M': omega.copy(),
                                   'q_ref': q_ref.copy(), 'rho': rho_curr.copy(), 'psi': psi_curr.copy()}
            else:
                self.feasibility_cuts.append(dual_sol)
            
            # Solve DRO Master
            y_dict, obj_master = master_solver.solve(self.optimality_cuts, self.feasibility_cuts)
            if y_dict is None:
                if self.verbose:
                    print(f"  DRO Master failed at iteration {it}")
                break
            
            self.LB = obj_master
            # FIX: Robust gap denominator with absolute gap + stagnation detection
            denom = max(abs(self.UB), 1e-6)
            gap = abs(self.UB - self.LB) / denom * 100
            abs_gap = abs(self.UB - self.LB)
            
            iter_time = time.time() - iter_start
            self.iteration_log.append((it, self.LB, self.UB, gap, iter_time, n_relin))
            
            # FIX: Stagnation detection — track best LB improvement
            if it == 1:
                best_LB = self.LB
                no_improve_count = 0
            elif self.LB > best_LB + 1e-4:
                best_LB = self.LB
                no_improve_count = 0
            else:
                no_improve_count += 1
            
            if self.verbose:
                relin_info = f" [relin={n_relin}]" if n_relin > 1 else ""
                print(f"Iter {it:3d}: LB={self.LB:12.4f}, UB={self.UB:12.4f}, Gap={gap:8.4f}%, AbsGap={abs_gap:.4f}, Time={iter_time:.2f}s{relin_info}")
            
            # FIX: Convergence check — relative gap OR absolute gap
            if gap < self.eps * 100 or abs_gap < 1e-3:
                if self.verbose:
                    print(f"DRO CONVERGED after {it} iterations (gap={gap:.4f}%, abs={abs_gap:.4f})")
                break
            
            # FIX: Early termination on stagnation
            if no_improve_count >= 30:
                if self.verbose:
                    print(f"DRO STAGNATED: no LB improvement for {no_improve_count} iterations, stopping")
                break
            
            L_Q = y_dict['L_Q']
            H_T = y_dict['H_T']
            omega = y_dict['Omega_M']
            rho_curr = y_dict.get('rho', np.zeros((num_N, T)))
            psi_curr = y_dict.get('psi', np.zeros((num_N, T)))
        
        total_time = time.time() - start_time
        
        # === Post-convergence: linearization error & feasibility check ===
        if self.verbose and y_dict is not None and self._final_q is not None:
            lin_err = self._compute_linearization_error(d, self._final_q)
            feas_report = self._check_feasibility(d, y_dict)
            print("\n" + "=" * 56)
            print("POST-CONVERGENCE VERIFICATION")
            print("=" * 56)
            print("Linearization error (g_true vs g_lin):")
            print(f"  Mean relative error: {lin_err['mean_rel']:.6f}")
            print(f"  Max  relative error: {lin_err['max_rel']:.6f}")
            print(f"  Pipe-level max: pipe {lin_err['max_pipe']}, q={lin_err['max_q']:.4f}, "
                  f"true={lin_err['max_true']:.4f}, lin={lin_err['max_lin']:.4f}")
            print()
            print("Feasibility check (linearized recourse LP at nominal demand):")
            print(f"  LP status: {feas_report['status']}")
            print(f"  First-stage cost: {feas_report['first_stage']:.4f}")
            print(f"  Recourse cost (nominal): {feas_report['recourse']:.4f}")
            print(f"  Total (1st+recourse): {feas_report['total']:.4f}")
            print(f"  Tank L_Q = H_T - H_T_prev violation: {feas_report['tank_viol']:.2e}")
            print(f"  Flow conservation residual: {feas_report['max_primal_viol']:.2e}")
            print(f"  Total pipe flow: {feas_report['q_total']:.4f}, pump flow: {feas_report['pump_flow']:.4f}")
            print(f"  Total shortage zeta: {feas_report['zeta_total']:.4f}")
        
        return y_dict, self.UB, self.LB, it, total_time, self.iteration_log
    
    def _compute_linearization_error(self, data, q):
        """Compute relative error between true g(q) and linearized B~.q + b~.
        
        Returns dict with mean/max relative errors and max-error pipe details.
        """
        T, num_L = data['T'], data['num_L']
        L_U, L_P, L_V = data['L_U'], data['L_P'], data['L_V']
        
        if '_g_func_ext' in data:
            kU, rP, rV = data['_kappa_U'], data['_r_P'], data['_r_V']
            def g_true(i, q_val):
                return data['_g_func_ext'](i, q_val, kU, rP, rV, L_U, L_P, L_V)
        else:
            return dict(mean_rel=0, max_rel=0, max_pipe=-1, max_q=0, max_true=0, max_lin=0)
        
        rel_errors = []
        max_err, max_p, max_qval, max_tval, max_lval = 0, -1, 0, 0, 0
        
        for t in range(T):
            for i in range(num_L):
                q_val = q[i, t]
                g_lin = data['B_tilde_list'][i, t] * q_val + data['b_tilde_list'][i, t]
                g_tru = g_true(i, q_val)
                denom = max(abs(g_tru), 1e-8)
                err = abs(g_tru - g_lin) / denom
                rel_errors.append(err)
                if err > max_err:
                    max_err = err; max_p = i; max_qval = q_val
                    max_tval = g_tru; max_lval = g_lin
        
        return dict(mean_rel=float(np.mean(rel_errors)), max_rel=float(max_err),
                    max_pipe=max_p, max_q=max_qval, max_true=max_tval, max_lin=max_lval)
    
    def _check_feasibility(self, data, y_dict):
        """Check feasibility of DRO solution under the linearized recourse LP.
        
        Evaluates the recourse LP at the DRO first-stage solution (y)
        under NOMINAL demand to verify:
          1. LP feasibility (constraint satisfaction)
          2. Primal solution values (q, h, zeta)
          3. Tank level constraint check
        """
        d = data
        T = d['T']; num_N = d['num_N']; num_L = d['num_L']
        
        base = WSNBendersBase(d)
        result = base.solve_subproblem_gurobi(y_dict)
        
        if result is None or result[0] is None:
            return dict(status='INFEASIBLE', obj=0, total=0, q_flow=[],
                       tank_check='FAIL', max_primal_viol=0)
        
        sp_obj, dual_sol, status, primal = result
        
        # Tank level constraint check: L_Q[tank,t] == H_T[tank,t] - H_T[tank,t-1]
        H_T_init = d.get('H_T_init', 0.0)
        tank_viol = 0.0
        for i in d['N_T']:
            ht_init_i = float(H_T_init[i] if not np.isscalar(H_T_init) else H_T_init)
            for t in range(T):
                if t == 0:
                    expected = y_dict['H_T'][i, 0] - ht_init_i
                else:
                    expected = y_dict['H_T'][i, t] - y_dict['H_T'][i, t-1]
                actual = y_dict['L_Q'][i, t]
                tank_viol += abs(expected - actual)
        
        # Primal constraint violation (max)
        max_primal_viol = 0.0
        if primal is not None:
            G = d['G']
            A_diag = np.array([-1.0 if i in d['N_R'] else 1.0 for i in range(num_N)])
            for t in range(T):
                q_t = primal['q'][:, t]
                zeta_t = primal['zeta'][:, t]
                lq_t = y_dict['L_Q'][:, t]
                rhs = d['mu'][:, t]
                # Flow conservation residual: G@q + zeta - A@lq - d
                flow_res = G @ q_t + zeta_t - A_diag * lq_t - rhs
                max_primal_viol = max(max_primal_viol, float(np.max(np.abs(flow_res))))
        
        # q flow info
        q_info = []
        if primal is not None:
            q_total = primal['q'].sum()
            pump_q = sum(np.sum(primal['q'][i, :]) for i in d['L_U'])
            pipe_q = sum(np.sum(primal['q'][i, :]) for i in d['L_P'])
            zeta_total = primal['zeta'].sum()
            q_info = [q_total, pump_q, pipe_q, zeta_total]
        
        obj_first = 0.0
        omega_prev = d.get('Omega_M_init', np.zeros(num_L))
        for t in range(T):
            obj_first += (d['cost_c_R'] @ y_dict['L_Q'][:, t]
                         + d['cost_c_T'] @ y_dict['H_T'][:, t]
                         + d['cost_c_M'] @ np.abs(y_dict['Omega_M'][:, t]
                             - (omega_prev if t == 0 else y_dict['Omega_M'][:, t-1])))
        
        return dict(
            status=('OPTIMAL' if status==GRB.OPTIMAL else f'STATUS={status}'),
            obj=float(sp_obj or 0),
            total=float((obj_first+sp_obj) if sp_obj else 0),
            first_stage=float(obj_first),
            recourse=float(sp_obj - obj_first if sp_obj and sp_obj is not None else 0),
            tank_viol=float(tank_viol),
            max_primal_viol=float(max_primal_viol),
            q_total=float(q_info[0]) if q_info else 0,
            pump_flow=float(q_info[1]) if q_info else 0,
            zeta_total=float(q_info[3]) if q_info else 0
        )


# ============================================================
# 4. Experiment Runner
# ============================================================

def run_experiment(data, methods=['classic', 'multicut', 'accelerated'], verbose=1):
    """Run multiple Benders variants on given problem data"""
    results = {}
    
    for method in methods:
        if verbose:
            print(f"\n{'='*60}")
            print(f"Running {method.upper()} Benders on {data['name']} (T={data['T']})")
            print(f"{'='*60}")
        
        if method == 'classic':
            solver = ClassicBenders(data, verbose=verbose, max_iter=200)
        elif method == 'multicut':
            solver = MultiCutBenders(data, verbose=verbose, max_iter=200)
        elif method == 'accelerated':
            solver = AcceleratedBenders(data, verbose=verbose, max_iter=200)
        else:
            continue
        
        try:
            y_sol, ub, lb, n_iter, wall_time, log = solver.solve()
            results[method] = {
                'UB': ub, 'LB': lb, 'iterations': n_iter,
                'time': wall_time, 'converged': n_iter < 200,
                'log': log,
                'y_sol': y_sol
            }
            if verbose:
                print(f"  Result: obj={ub:.4f}, iterations={n_iter}, time={wall_time:.2f}s")
        except Exception as e:
            if verbose:
                print(f"  FAILED: {e}")
            results[method] = {'UB': None, 'error': str(e)}
    
    return results


def print_comparison_table(all_results):
    """Print comparison table across problem instances and methods"""
    print("\n" + "="*100)
    print("BENCHMARK COMPARISON TABLE")
    print("="*100)
    header = f"{'Instance':<20} {'Method':<15} {'Obj':<12} {'Iter':<6} {'Time(s)':<8} {'Zeta_nom':<10} {'Zeta_worst':<12} {'Ratio':<8}"
    print(header)
    print("-"*100)
    
    for instance_name, results in all_results.items():
        first = True
        for method, r in results.items():
            name = instance_name if first else ''
            first = False
            if isinstance(r, str):
                print(f"{name:<20} {'---':<15} {'---':<12} {'---':<6} {'---':<8} {'---':<10} {'---':<12} {'---':<8}")
                continue
            if isinstance(r, dict) and 'ERROR' in r:
                obj_str = str(r['ERROR'])
                iter_str = time_str = zeta_nom = zeta_worst = ratio_str = '---'
            elif isinstance(r, dict):
                obj_str = f"{r['UB']:.2f}" if r.get('UB') is not None else 'FAIL'
                iter_str = str(r.get('iterations', 'N/A'))
                time_str = f"{r.get('time', 0):.2f}" if r.get('time') else 'N/A'
                conv_str = 'OK' if r.get('converged') else 'FAIL'
                # Shortage columns (only for 'dro' method with shortage data)
                if method == 'dro':
                    zeta_n = r.get('dro_shortage_nominal')
                    zeta_w = r.get('dro_shortage_worst')
                    zeta_nom = f"{zeta_n:.4f}" if zeta_n is not None else 'N/A'
                    zeta_worst = f"{zeta_w:.4f}" if zeta_w is not None else 'N/A'
                    ratio_val = r.get('ratio')
                    ratio_str = f"{ratio_val:.4f}" if ratio_val is not None else 'N/A'
                else:
                    # For deterministic methods, use det_shortage if available
                    zsn = r.get('det_shortage') if method == 'classic' else None
                    if method == 'classic' and instance_name in all_results:
                        # Check if there's a 'dro' entry with det_shortage
                        dro_entry = all_results.get(instance_name, {}).get('dro', {})
                        if isinstance(dro_entry, dict):
                            zsn = dro_entry.get('det_shortage')
                    zeta_nom = f"{zsn:.4f}" if zsn is not None else '---'
                    zeta_worst = '---'
                    ratio_str = '---'
            else:
                obj_str = iter_str = time_str = zeta_nom = zeta_worst = ratio_str = '---'
            print(f"{name:<20} {method:<15} {obj_str:<12} {iter_str:<6} {time_str:<8} {zeta_nom:<10} {zeta_worst:<12} {ratio_str:<8}")


# ============================================================
# 4. Main
# ============================================================

if __name__ == '__main__':
    OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results', 'benchmark')
    os.makedirs(OUT_DIR, exist_ok=True)
    
    all_results = {}
    
    # ===== Experiment 1: 4-node WSN, T=2 =====
    print("\n\n>>> Experiment 1: 4-node WSN (T=2)")
    data_4node = build_4node_wsn(T=2)
    results_4node = run_experiment(data_4node, methods=['classic', 'multicut', 'accelerated'], verbose=1)
    all_results['4node_T2'] = results_4node
    
    # Save convergence logs
    for method, r in results_4node.items():
        if 'log' in r and r['log']:
            log = np.array(r['log'])
            np.save(os.path.join(OUT_DIR, f'4node_T2_{method}_convergence.npy'), log)
    
    # ===== Experiment 2: 4-node WSN, T=4 (larger) =====
    print("\n\n>>> Experiment 2: 4-node WSN (T=4)")
    data_4node_T4 = build_4node_wsn(T=4)
    results_4node_T4 = run_experiment(data_4node_T4, methods=['classic', 'multicut', 'accelerated'], verbose=1)
    all_results['4node_T4'] = results_4node_T4
    
    for method, r in results_4node_T4.items():
        if 'log' in r and r['log']:
            log = np.array(r['log'])
            np.save(os.path.join(OUT_DIR, f'4node_T4_{method}_convergence.npy'), log)
    
    # ===== Experiment 3: Anytown benchmark, T=4 =====
    print("\n\n>>> Experiment 3: Anytown benchmark (T=4)")
    try:
        data_anytown = build_anytown_benchmark(T=4)
        results_anytown = run_experiment(data_anytown, methods=['classic', 'multicut', 'accelerated'], verbose=1)
        all_results['Anytown_T4'] = results_anytown
    except Exception as e:
        print(f"Anytown experiment failed: {e}")
        all_results['Anytown_T4'] = {'ERROR': str(e)}
    
    # Helper: run DRO with deterministic warm-start
    def run_dro_with_warmstart(name, build_fn, T, eta_ratio=0.01, d_range=0.001, max_iter=200):
        print(f"\n\n>>> {name}")
        try:
            data_raw = build_fn(T)
            # Deterministic solution for warm-start
            det = run_experiment(data_raw, methods=['classic'], verbose=0)
            y_det = det['classic']['y_sol']
            
            # --- Compute Det shortage at nominal demand ---
            det_base = WSNBendersBase(data_raw)
            det_sp_obj, det_sp_dual, det_sp_status, det_primal = det_base.solve_subproblem_gurobi(y_det)
            det_total_zeta = float(det_primal['zeta'].sum()) if det_primal is not None else None
            
            data_dro = prepare_dro_data(data_raw, eta_ratio=eta_ratio, d_range=d_range)
            y_warm = {'L_Q': y_det['L_Q'].copy(), 'H_T': y_det['H_T'].copy(),
                      'Omega_M': y_det['Omega_M'].copy()}
            dro_solver = DROBenders(data_dro, verbose=1, max_iter=max_iter)
            y_sol, ub, lb, n_iter, wall_time, log = dro_solver.solve(y_init=y_warm)
            det_ub = det['classic']['UB']
            ratio = ub / det_ub if ub else None
            
            # --- Compute DRO shortage ---
            dro_zeta_nominal = None
            dro_zeta_worst = None
            dro_d_opt = None
            
            if y_sol is not None:
                # 1) Shortage at nominal demand
                dro_base = WSNBendersBase(data_dro)
                dro_nom_result = dro_base.solve_subproblem_gurobi(y_sol)
                if dro_nom_result[0] is not None:
                    dro_zeta_nominal = float(dro_nom_result[3]['zeta'].sum())
                
                # 2) Worst-case demand from DRO subproblem
                try:
                    sp_tmp = DROSubproblem(data_dro)
                    zeros = np.zeros((data_dro['num_N'], data_dro['T']))
                    sp_obj_tmp, _, sp_status_tmp = sp_tmp.solve(
                        y_sol['L_Q'], y_sol['H_T'], y_sol['Omega_M'], zeros, zeros
                    )
                    if sp_status_tmp in (GRB.OPTIMAL, GRB.SUBOPTIMAL) and sp_tmp._last_d_opt is not None:
                        dro_d_opt = sp_tmp._last_d_opt.copy()
                        # Solve recourse LP at worst-case demand
                        q_w, h_w, zeta_w = sp_tmp._get_q_from_primal(
                            y_sol['L_Q'], y_sol['H_T'], y_sol['Omega_M'], dro_d_opt
                        )
                        dro_zeta_worst = float(zeta_w.sum())
                except Exception:
                    pass  # worst-case shortage is optional diagnostic output
            
            if ub is not None:
                all_results[name] = {'dro': {
                    'UB': ub, 'LB': lb, 'det_UB': det_ub, 'ratio': ratio,
                    'iterations': n_iter, 'time': wall_time, 'log': log,
                    'det_shortage': det_total_zeta,
                    'dro_shortage_nominal': dro_zeta_nominal,
                    'dro_shortage_worst': dro_zeta_worst,
                }}
                if y_sol is not None:
                    all_results[name]['dro']['y_sol'] = y_sol
                if log:
                    np.save(os.path.join(OUT_DIR, f'{name}_convergence.npy'), np.array(log))
            else:
                all_results[name] = {'dro': {'ERROR': 'DRO solver failed'}}
        except Exception as e:
            print(f"FAILED: {e}")
            import traceback; traceback.print_exc()
            all_results[name] = {'ERROR': str(e)}
    
    # === DRO Experiments ===
    run_dro_with_warmstart('DRO_4node_T2', build_4node_wsn, T=2, eta_ratio=0.01, d_range=0.001, max_iter=200)
    run_dro_with_warmstart('DRO_4node_T4', build_4node_wsn, T=4, eta_ratio=0.01, d_range=0.001, max_iter=200)
    run_dro_with_warmstart('DRO_Anytown_T2', build_anytown_benchmark, T=2, eta_ratio=0.1, d_range=0.2, max_iter=300)
    
    
    # ===== Print comparison table =====
    print_comparison_table(all_results)
    
    # ===== Generate convergence plots =====
    n_plots = sum(1 for r in all_results.values() if isinstance(r, dict) and 'ERROR' not in r and len(r) > 0)
    n_cols = min(3, n_plots)
    n_rows = (n_plots + n_cols - 1) // n_cols
    plt.figure(figsize=(5 * n_cols, 4 * n_rows))
    plot_idx = 1
    
    for instance_name, results in all_results.items():
        if isinstance(results, dict) and 'ERROR' in results:
            continue
        if not isinstance(results, dict) or len(results) == 0:
            continue
        plt.subplot(n_rows, n_cols, plot_idx)
        plot_idx += 1
        
        colors = {'classic': 'red', 'multicut': 'blue', 'accelerated': 'green', 'dro': 'purple'}
        styles = {'classic': '-', 'multicut': '--', 'accelerated': '-.', 'dro': ':'}
        
        for method, r in results.items():
            if not isinstance(r, dict) or 'log' not in r or not r['log']:
                continue
            log = np.array(r['log'])
            iters = log[:, 0]
            ub = log[:, 2]
            lb = log[:, 1]
            
            plt.semilogy(iters, ub, color=colors.get(method, 'black'), 
                        linestyle=styles.get(method, '-'), linewidth=2,
                        label=f'{method} UB')
            plt.semilogy(iters, lb, color=colors.get(method, 'black'),
                        linestyle=':', linewidth=1.5,
                        label=f'{method} LB')
        
        plt.xlabel('Iteration')
        plt.ylabel('Objective value')
        plt.title(f'Convergence: {instance_name}')
        plt.legend()
        plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, 'convergence_comparison.png'), dpi=150)
    print(f"\nConvergence plot saved to {OUT_DIR}/convergence_comparison.png")
    
    # Save results as JSON
    json_results = {}
    for inst, res in all_results.items():
        if isinstance(res, dict):
            json_results[inst] = {}
            for method, r in res.items():
                if isinstance(r, dict):
                    json_results[inst][method] = {
                        k: v for k, v in r.items() if k not in ['log', 'y_sol']
                    }
                else:
                    json_results[inst][method] = str(r)
        else:
            json_results[inst] = str(res)
    with open(os.path.join(OUT_DIR, 'benchmark_results.json'), 'w') as f:
        json.dump(json_results, f, indent=2, default=str)
    
    print(f"\nResults saved to {OUT_DIR}/")
    print("Done!")

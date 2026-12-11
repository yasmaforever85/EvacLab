# -*- coding: utf-8 -*-
"""
═══════════════════════════════════════════════════════════════════════════════
 Evac_Lab.py  —  DETERMINISTIC EVACUATION METAMODEL LABORATORY (Chapter II)
═══════════════════════════════════════════════════════════════════════════════
 A single-file Tkinter laboratory that X-rays, line by line and in real time,
 the two-phase deterministic metamodel of the doctoral thesis:

   Demand f0(h,i) ──Alg I──► I ──P_I^D──► x^F ──Alg II──► Ω ──Alg III──► {Ω_o}
                                            ──Alg IV (DJO) / Monolithic──► P_II^D

   • Algorithm I   : family identifiers           (thesis §2.2, Annex VII)
   • P_I^D         : integer multicommodity flow  (Eqs. 2.3 – 2.15)
   • Algorithm II  : family-route extraction      (§2.4.1)
   • Algorithm III : routes grouped by origin     (§2.4.2)
   • P_II^D        : heterogeneous fleet MIP      (Eqs. 2.18 – 2.34)
   • Post-optimal  : terminal policy ρ_v          (Eqs. 2.20a – 2.20c)
   • Algorithm IV  : Hierarchical Decomposition by Origin, DJO (Eqs. 2.38–2.41,
                     Lemma 2.1, Theorem 2.1, Proposition 2.1)

 Complexity Lab: scaling sweeps, exponential/polynomial fits, computational
 effort thresholds, sensitivity surfaces, bin-packing reduction embedded in
 P_II^D, and numerical verification of Theorem 2.1 / Proposition 2.1.

 Every stage/step is stored as JSON (trace) and every stage renders PNG images.

 Requirements : Python 3.9+, ortools, numpy, matplotlib (Tkinter ships with Python)
 Run          : open in Spyder and press F5 (Run ▸ Configuration per file ▸
                "Execute in a dedicated console" is recommended for Tk apps).
 Author       : Yasmany Fernández-Fernández — Evacuation metamodel, Chapter II
═══════════════════════════════════════════════════════════════════════════════
"""

import os
import sys
import json
import math
import time
import random
import threading
import queue
import inspect
import traceback
import datetime
from collections import defaultdict, OrderedDict
from dataclasses import dataclass, field
from typing import Dict, List, Tuple, Optional, Any

import numpy as np
from ortools.linear_solver import pywraplp

APP_TITLE = "EvacLab · Deterministic Metamodel X-Ray (Chapter II)"
APP_VERSION = "1.0"


# ═══════════════════════════════════════════════════════════════════════════
# 1. DATA STRUCTURES
# ═══════════════════════════════════════════════════════════════════════════
@dataclass
class Node:
    id: str
    kind: str                 # 'A' origin, 'R' transit, 'F' shelter
    x: float                  # layout coordinate in [0, 1]
    y: float
    kx: float = 0.0           # planar km coordinates (lattice instances)
    ky: float = 0.0
    lat: Optional[float] = None
    lon: Optional[float] = None
    name: str = ""


@dataclass
class Vehicle:
    id: str
    cap: int                  # Cap_v (persons / trip)
    speed: float              # v_v^med (km/h)
    cfix: float               # C_v^fix
    depot: str                # node id of the depot (an origin)
    rho: int = 1              # terminal policy ρ_v ∈ {0,1}


@dataclass
class Route:
    rid: int
    seq: Tuple[str, ...]      # σ_r = (n_0, ..., n_L)
    f: int                    # f_r families
    h: int                    # h_r family size
    origin: str               # O(r)
    dest: str                 # D(r)
    d: float                  # d_r = Σ d(n_l, n_l+1)
    id_src: Any = None        # identifier id that generated r

    @property
    def persons(self):
        return self.h * self.f

    @property
    def d_ida(self):
        return self.d

    @property
    def d_reg(self):          # return path D(r)→O(r): symmetric road network
        return self.d

    def label(self):
        return "→".join(self.seq)


@dataclass
class Instance:
    name: str
    nodes: Dict[str, Node]
    arcs: Dict[Tuple[str, str], float]
    alpha: Dict[str, float]
    beta: Dict[str, float]
    gamma: Dict[str, float]
    pi: Dict[str, float]
    Kfix: Dict[str, float]                  # K_j conditioning cost
    f0: Dict[Tuple[int, str], int]          # f0(h, i)
    c_flow: float = 0.36                    # c (P_I^D cost / km / person)
    fleet: List[Vehicle] = field(default_factory=list)
    vehorig: Dict[Tuple[str, str], int] = field(default_factory=dict)
    params: Dict[str, Any] = field(default_factory=dict)
    routes_override: Optional[List[Route]] = None
    meta: Dict[str, Any] = field(default_factory=dict)

    @property
    def NA(self):
        return sorted([n for n, v in self.nodes.items() if v.kind == 'A'], key=natkey)

    @property
    def NR(self):
        return sorted([n for n, v in self.nodes.items() if v.kind == 'R'], key=natkey)

    @property
    def NF(self):
        return sorted([n for n, v in self.nodes.items() if v.kind == 'F'], key=natkey)

    @property
    def H(self):
        return sorted({h for (h, i) in self.f0})

    @property
    def P0(self):                            # Eq. 2.2
        return sum(h * q for (h, i), q in self.f0.items())

    def dist_nodes(self, a, b):
        """Geodesic (Haversine, Eq. 2.1) or planar distance × detour κ."""
        if a == b:
            return 0.0
        na, nb = self.nodes[a], self.nodes[b]
        kappa = self.params.get('kappa', 1.3)
        if na.lat is not None and nb.lat is not None:
            return haversine(na.lat, na.lon, nb.lat, nb.lon) * kappa
        return math.hypot(na.kx - nb.kx, na.ky - nb.ky) * kappa

    def h4_holds(self):
        """(H4) exclusive authorization: each vehicle authorized at exactly one origin."""
        for v in self.fleet:
            if sum(self.vehorig.get((v.id, o), 0) for o in self.NA) != 1:
                return False
        return True

    def summary(self):
        return {
            'name': self.name, '|N_A|': len(self.NA), '|N_R|': len(self.NR),
            '|N_F|': len(self.NF), '|E|': len(self.arcs), 'H': self.H,
            'P0': self.P0, '|V|': len(self.fleet), 'H4': self.h4_holds(),
        }


def natkey(s):
    import re
    return [int(t) if t.isdigit() else t for t in re.split(r'(\d+)', str(s))]


def haversine(lat1, lon1, lat2, lon2):
    """Eq. 2.1: great-circle distance, r = 6371 km."""
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = math.radians(lat2 - lat1), math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * 6371.0 * math.asin(math.sqrt(a))


# ═══════════════════════════════════════════════════════════════════════════
# 2. DEFAULT PARAMETERS & INSTANCE GENERATORS (reticular / lattice networks)
# ═══════════════════════════════════════════════════════════════════════════
DEFAULT_PARAMS = {
    'kappa': 1.3,          # detour factor κ (§2.1.1)
    'Ckm': 0.5,            # C^km  (P_II^D, cost / km)
    'tserv_h': 0.02,       # t^serv hours per person
    'Delta_h': 0.25,       # Δ = 15 min
    'horizon_h': 24.0,     # T_max in hours
    'w_ms': 10.0,          # w_ms
    'eps': 0.001,          # ε
    'Kmax': 0,             # 0 = automatic
    'K_hol': 2,            # K^hol of Alg IV step 3.a
    'djo_exact': False,    # True: k_o = K_max (Theorem 2.1(i) exactness)
    'M_sigma': 1.0e5,
}

DEFAULT_GEN = {
    'rows': 4, 'cols': 5, 'density': 0.65, 'H_max': 5, 'fam_max': 6,
    'zero_prob': 0.25, 'shelter_slack': 1.25, 'transit_ratio': 1.0,
    'fixed_scale': 1.0, 'cell_km': 4.0, 'n_vehicles': 5,
    'multi_prob': 0.0, 'fleet_ratio': 1.0, 'seed': 7,
}

VEHICLE_TYPES = [   # (prefix, capacity, speed km/h, fixed cost)
    ('BUS', 45, 40.0, 150.0),
    ('MINI', 20, 50.0, 80.0),
    ('TRK', 30, 35.0, 110.0),
]


def make_lattice_instance(g=None, p=None, name=None):
    """Reticular evacuation network: column 0 = origins N_A, last column =
    shelters N_F, interior lattice = transit nodes N_R."""
    g = dict(DEFAULT_GEN, **(g or {}))
    p = dict(DEFAULT_PARAMS, **(p or {}))
    rng = random.Random(g['seed'])
    rows, cols = max(1, int(g['rows'])), max(3, int(g['cols']))
    nodes, grid = {}, {}
    ca = cr = cf = 0
    for c in range(cols):
        for r in range(rows):
            if c == 0:
                ca += 1; nid, kind = f"A{ca}", 'A'
            elif c == cols - 1:
                cf += 1; nid, kind = f"F{cf}", 'F'
            else:
                cr += 1; nid, kind = f"R{cr}", 'R'
            x = 0.06 + 0.88 * c / (cols - 1)
            y = 0.5 if rows == 1 else 0.08 + 0.84 * r / (rows - 1)
            jx = rng.uniform(-0.25, 0.25) * g['cell_km']
            jy = rng.uniform(-0.25, 0.25) * g['cell_km']
            nodes[nid] = Node(nid, kind, x, y, c * g['cell_km'] + jx, r * g['cell_km'] + jy)
            grid[(r, c)] = nid
    arcs = {}

    def add(a, b):
        if a != b and (a, b) not in arcs and (b, a) not in arcs:
            na, nb = nodes[a], nodes[b]
            d = math.hypot(na.kx - nb.kx, na.ky - nb.ky) * p['kappa'] * rng.uniform(0.9, 1.1)
            arcs[(a, b)] = round(max(0.3, d), 2)

    dens = g['density']
    for c in range(cols - 1):
        for r in range(rows):
            add(grid[(r, c)], grid[(r, c + 1)])                       # always: guarantees paths
            for dr in (-1, 1):
                if 0 <= r + dr < rows and rng.random() < dens * 0.6:
                    add(grid[(r, c)], grid[(r + dr, c + 1)])          # diagonals
    for c in range(1, cols - 1):                                       # vertical transit links
        for r in range(rows - 1):
            if rng.random() < dens * 0.5:
                a, b = grid[(r, c)], grid[(r + 1, c)]
                add(a, b) if rng.random() < 0.5 else add(b, a)
    if cols >= 3:                                                      # collector corridor (both ways):
        cc = cols - 2                                                  # every origin reaches every shelter
        for r in range(rows - 1):
            for a, b in ((grid[(r, cc)], grid[(r + 1, cc)]), (grid[(r + 1, cc)], grid[(r, cc)])):
                if (a, b) not in arcs:
                    na, nb = nodes[a], nodes[b]
                    arcs[(a, b)] = round(max(0.3, math.hypot(na.kx - nb.kx, na.ky - nb.ky) * p['kappa']), 2)
    for r in range(rows - 1):                                          # shelter pass-through
        if rng.random() < dens * 0.35:
            add(grid[(r, cols - 1)], grid[(r + 1, cols - 1)])
    inst_nodes = nodes
    NA = [n for n in nodes if nodes[n].kind == 'A']
    NR = [n for n in nodes if nodes[n].kind == 'R']
    NF = [n for n in nodes if nodes[n].kind == 'F']
    f0 = {}
    H = list(range(1, int(g['H_max']) + 1))
    for i in NA:
        for h in H:
            if rng.random() > g['zero_prob']:
                f0[(h, i)] = rng.randint(1, int(g['fam_max']))
    if not f0:
        f0[(H[0], NA[0])] = 1
    P = sum(h * q for (h, i), q in f0.items())
    alpha = {i: P for i in NA}
    beta = {j: max(int(g['H_max']), math.ceil(P * g['transit_ratio'])) for j in NR}
    gamma = {k: P for k in NF}
    w = [rng.uniform(0.6, 1.4) for _ in NF]
    tot = math.ceil(P * g['shelter_slack'])
    pi = {k: max(int(g['H_max']), math.ceil(tot * wk / sum(w))) for k, wk in zip(NF, w)}
    Kfix = {}
    for j in NR:
        Kfix[j] = round(rng.uniform(5, 20) * g['fixed_scale'], 1)
    for k in NF:
        Kfix[k] = round(rng.uniform(20, 60) * g['fixed_scale'], 1)
    inst = Instance(name or f"Lattice {rows}×{cols} (seed {g['seed']})", inst_nodes, arcs,
                    alpha, beta, gamma, pi, Kfix, f0, 0.36, params=p,
                    meta={'generator': 'lattice', 'gen': g})
    make_fleet(inst, g, rng)
    return inst


def make_fleet(inst, g, rng=None):
    rng = rng or random.Random(g.get('seed', 0))
    NA = inst.NA
    n = max(1, int(g['n_vehicles']))
    fleet, vo = [], {}
    for idx in range(n):
        pre, cap, spd, cf = VEHICLE_TYPES[idx % len(VEHICLE_TYPES)]
        depot = NA[idx % len(NA)]
        v = Vehicle(f"{pre}{idx + 1}", cap, spd, cf, depot, rho=1 if idx % 2 == 0 else 0)
        fleet.append(v)
        for o in NA:
            vo[(v.id, o)] = 1 if o == depot else (1 if rng.random() < g.get('multi_prob', 0) else 0)
    inst.fleet, inst.vehorig = fleet, vo
    return inst


def _manual_instance(name, spec_nodes, arcs, f0, pi, beta=None, gamma=None, Kfix=None,
                     fleet=None, vehorig=None, params=None, meta=None, routes=None):
    nodes = {n: Node(n, k, x, y, x * 10, y * 10) for n, k, x, y in spec_nodes}
    P = sum(h * q for (h, i), q in f0.items()) or 1
    NA = [n for n, k, *_ in spec_nodes if k == 'A']
    NR = [n for n, k, *_ in spec_nodes if k == 'R']
    NF = [n for n, k, *_ in spec_nodes if k == 'F']
    inst = Instance(name, nodes, arcs, {i: P for i in NA},
                    beta or {j: P for j in NR}, gamma or {k: P for k in NF},
                    pi, Kfix or {j: (5.0 if j in NR else 20.0) for j in NR + NF}, f0,
                    params=dict(DEFAULT_PARAMS, **(params or {})), meta=meta or {})
    inst.fleet = fleet or []
    inst.vehorig = vehorig or {}
    inst.routes_override = routes
    if not inst.fleet:
        make_fleet(inst, {'n_vehicles': max(2, len(NA)), 'seed': 1})
    return inst


def preset_example_21():
    """Example 2.1 demand (H={1,2,5}) on a small reticular network."""
    spec = [('A1', 'A', 0.06, 0.25), ('A2', 'A', 0.06, 0.75),
            ('R1', 'R', 0.5, 0.25), ('R2', 'R', 0.5, 0.75),
            ('F1', 'F', 0.94, 0.25), ('F2', 'F', 0.94, 0.75)]
    arcs = {('A1', 'R1'): 3.0, ('A1', 'R2'): 4.5, ('A2', 'R2'): 2.5, ('A2', 'R1'): 5.0,
            ('R1', 'F1'): 3.5, ('R2', 'F2'): 3.0, ('R2', 'R1'): 2.0, ('F1', 'F2'): 2.5}
    f0 = {(1, 'A1'): 3, (2, 'A1'): 2, (5, 'A1'): 1, (1, 'A2'): 4}
    return _manual_instance("Thesis Example 2.1 (H={1,2,5}, P0=16)", spec, arcs, f0,
                            {'F1': 10, 'F2': 10}, meta={'ref': 'Example 2.1'})


def preset_example_22A():
    """Example 2.2 Case A: two paths merging on one arc before the shelter."""
    spec = [('A', 'A', 0.06, 0.5), ('B1', 'R', 0.35, 0.2), ('B2', 'R', 0.35, 0.8),
            ('C', 'R', 0.65, 0.5), ('F', 'F', 0.94, 0.5)]
    arcs = {('A', 'B1'): 2.0, ('A', 'B2'): 2.0, ('B1', 'C'): 2.0, ('B2', 'C'): 2.0, ('C', 'F'): 2.0}
    f0 = {(1, 'A'): 2}
    return _manual_instance("Thesis Example 2.2 · Case A (merging paths)", spec, arcs, f0,
                            {'F': 5}, beta={'B1': 1, 'B2': 1, 'C': 5},
                            meta={'ref': 'Example 2.2 A'})


def preset_example_22B():
    """Example 2.2 Case B: a shelter lets part of the flow pass to another one."""
    spec = [('A', 'A', 0.06, 0.5), ('F1', 'F', 0.5, 0.5), ('F2', 'F', 0.94, 0.5)]
    arcs = {('A', 'F1'): 2.0, ('F1', 'F2'): 2.0}
    f0 = {(1, 'A'): 3}
    return _manual_instance("Thesis Example 2.2 · Case B (pass-through shelter)", spec, arcs, f0,
                            {'F1': 2, 'F2': 5}, meta={'ref': 'Example 2.2 B'})


def preset_havana():
    """Georeferenced La Habana case (A1,A2 → R1 → F1,F2), Haversine × κ."""
    pts = [('A1', 'A', 'Vedado', 23.1367, -82.4047), ('A2', 'A', 'Miramar (Playa)', 23.1165, -82.4318),
           ('R1', 'R', 'Plaza de la Revolución', 23.1174, -82.4118),
           ('F1', 'F', 'Cotorro', 23.0280, -82.2791), ('F2', 'F', 'San José de las Lajas', 22.9614, -82.1514)]
    lats = [p[3] for p in pts]; lons = [p[4] for p in pts]
    nodes = {}
    for nid, k, nm, la, lo in pts:
        x = 0.06 + 0.88 * (lo - min(lons)) / (max(lons) - min(lons))
        y = 0.08 + 0.84 * (max(lats) - la) / (max(lats) - min(lats))
        nodes[nid] = Node(nid, k, x, y, lat=la, lon=lo, name=nm)
    tmp = Instance("tmp", nodes, {}, {}, {}, {}, {}, {}, {}, params=dict(DEFAULT_PARAMS))
    arcs = {}
    for a, b in [('A1', 'R1'), ('A2', 'R1'), ('R1', 'F1'), ('R1', 'F2')]:
        arcs[(a, b)] = round(tmp.dist_nodes(a, b), 2)
    f0 = {(5, 'A1'): 2, (3, 'A1'): 2, (4, 'A1'): 1, (5, 'A2'): 4, (4, 'A2'): 5}
    P = 60
    inst = Instance("La Habana (georeferenced, Haversine × κ)", nodes, arcs,
                    {'A1': P, 'A2': P}, {'R1': 75}, {'F1': 75, 'F2': 75},
                    {'F1': 37, 'F2': 38}, {'R1': 1.0, 'F1': 1.0, 'F2': 1.0}, f0,
                    params=dict(DEFAULT_PARAMS), meta={'ref': 'PI_Plan_Flujo · caso georeferenciado'})
    make_fleet(inst, {'n_vehicles': 4, 'seed': 3})
    return inst


def preset_example_24():
    """Example 2.4 (DJO): Dem_oa=120, Dem_ob=80, Cap=50, |K|=4, c_a=18, c_b=34.
    Expected optimum (w_ms=0, no fixed cost): 3·c_a + 2·c_b = 122; binaries 60 vs 32."""
    spec = [('oa', 'A', 0.06, 0.3), ('ob', 'A', 0.06, 0.75),
            ('Fa1', 'F', 0.94, 0.08), ('Fa2', 'F', 0.94, 0.28), ('Fa3', 'F', 0.94, 0.48),
            ('Fb1', 'F', 0.94, 0.7), ('Fb2', 'F', 0.94, 0.92)]
    arcs = {('oa', 'Fa1'): 9.0, ('oa', 'Fa2'): 9.0, ('oa', 'Fa3'): 9.0,
            ('ob', 'Fb1'): 17.0, ('ob', 'Fb2'): 17.0}
    routes = [Route(1, ('oa', 'Fa1'), 10, 4, 'oa', 'Fa1', 9.0), Route(2, ('oa', 'Fa2'), 10, 4, 'oa', 'Fa2', 9.0),
              Route(3, ('oa', 'Fa3'), 10, 4, 'oa', 'Fa3', 9.0), Route(4, ('ob', 'Fb1'), 10, 4, 'ob', 'Fb1', 17.0),
              Route(5, ('ob', 'Fb2'), 10, 4, 'ob', 'Fb2', 17.0)]
    fleet = [Vehicle('b1', 50, 60.0, 0.0, 'oa', 1), Vehicle('b2', 50, 60.0, 0.0, 'oa', 1),
             Vehicle('b3', 50, 60.0, 0.0, 'ob', 1)]
    vo = {('b1', 'oa'): 1, ('b1', 'ob'): 0, ('b2', 'oa'): 1, ('b2', 'ob'): 0,
          ('b3', 'oa'): 0, ('b3', 'ob'): 1}
    f0 = {(4, 'oa'): 30, (4, 'ob'): 20}
    return _manual_instance("Thesis Example 2.4 (DJO, Z*=122, 60→32 binaries)", spec, arcs, f0,
                            {k: 200 for k in ['Fa1', 'Fa2', 'Fa3', 'Fb1', 'Fb2']},
                            fleet=fleet, vehorig=vo, routes=routes,
                            params={'Ckm': 1.0, 'w_ms': 0.0, 'eps': 0.0, 'Kmax': 4,
                                    'tserv_h': 0.0, 'horizon_h': 48.0, 'djo_exact': True},
                            meta={'ref': 'Example 2.4', 'expected_Z': 122})


def make_binpacking_instance(n_items=8, C=20, seed=1):
    """Bin packing embedded in P_II^D (§2.6): one origin, one shelter, every route
    carries ONE indivisible family of size s_i; all routes share σ (mutual
    containment), one vehicle with Cap = C; objective = ε·Σ Q (active trips).
    Hence min P_II^D = min number of bins."""
    rng = random.Random(seed)
    sizes = []
    while len(sizes) < n_items:                           # hard 'triplet-like' items
        sizes.append(rng.randint(int(C * 0.22), int(C * 0.55)))
    spec = [('A', 'A', 0.06, 0.5), ('F', 'F', 0.94, 0.5)]
    arcs = {('A', 'F'): 1.0}
    routes = [Route(i + 1, ('A', 'F'), 1, s, 'A', 'F', 1.0) for i, s in enumerate(sizes)]
    fleet = [Vehicle('BIN', C, 60.0, 0.0, 'A', 1)]
    f0 = defaultdict(int)
    for s in sizes:
        f0[(s, 'A')] += 1
    inst = _manual_instance(f"Bin-packing reduction (n={n_items}, C={C})", spec, arcs, dict(f0),
                            {'F': 10 ** 6}, fleet=fleet, vehorig={('BIN', 'A'): 1}, routes=routes,
                            params={'Ckm': 0.0, 'w_ms': 0.0, 'eps': 1.0, 'Kmax': n_items,
                                    'tserv_h': 0.0, 'horizon_h': 1000.0, 'djo_exact': True},
                            meta={'ref': 'bin packing ⊂ P_II^D', 'sizes': sizes, 'C': C})
    return inst


def ffd_bins(sizes, C):
    bins = []
    for s in sorted(sizes, reverse=True):
        for b in bins:
            if b[0] + s <= C:
                b[0] += s; break
        else:
            bins.append([s])
    return len(bins)


PRESETS = OrderedDict([
    ("Lattice 3×4 (small)", lambda: make_lattice_instance({'rows': 3, 'cols': 4, 'n_vehicles': 4, 'fam_max': 4})),
    ("Lattice 4×5 (default)", lambda: make_lattice_instance({})),
    ("Lattice 5×6 (medium)", lambda: make_lattice_instance({'rows': 5, 'cols': 6, 'n_vehicles': 6})),
    ("Thesis Example 2.1", preset_example_21),
    ("Thesis Example 2.2 · Case A", preset_example_22A),
    ("Thesis Example 2.2 · Case B", preset_example_22B),
    ("Thesis Example 2.4 · DJO", preset_example_24),
    ("La Habana (georeferenced)", preset_havana),
    ("Bin-packing reduction (n=8)", lambda: make_binpacking_instance(8, 20, 1)),
])


# ═══════════════════════════════════════════════════════════════════════════
# 3. TRACING INFRASTRUCTURE  (generators that yield Steps → X-ray)
# ═══════════════════════════════════════════════════════════════════════════
class Step:
    """One observable event of the metamodel. `algo` selects the pseudocode,
    `pline` the highlighted pseudocode line (0-based), `viz` visual commands."""
    __slots__ = ('algo', 'pline', 'stage', 'msg', 'data', 'kind', 'viz')

    def __init__(self, algo, pline, stage, msg, data=None, kind='step', viz=None):
        self.algo, self.pline, self.stage, self.msg = algo, pline, stage, msg
        self.data, self.kind, self.viz = data or {}, kind, viz or {}


class SolveRequest:
    """Yielded by a generator when an external MIP solve must run (in a worker
    thread in live mode). The driver sends the result back with gen.send()."""

    def __init__(self, fn, label, rec=None):
        self.fn, self.label, self.rec = fn, label, rec


def run_fast(gen):
    """Consume a traced generator without visualization (used by experiments)."""
    val = None
    while True:
        try:
            ev = gen.send(val)
        except StopIteration as e:
            return e.value
        val = ev.fn() if isinstance(ev, SolveRequest) else None


STATUS_NAMES = {pywraplp.Solver.OPTIMAL: 'OPTIMAL', pywraplp.Solver.FEASIBLE: 'FEASIBLE',
                pywraplp.Solver.INFEASIBLE: 'INFEASIBLE', pywraplp.Solver.UNBOUNDED: 'UNBOUNDED',
                pywraplp.Solver.ABNORMAL: 'ABNORMAL', pywraplp.Solver.NOT_SOLVED: 'NOT_SOLVED'}


class ModelRecorder:
    """Thin wrapper over pywraplp that records, family by family, every row
    and column so that the constraint matrix A can be X-rayed (sparsity)."""

    def __init__(self, backend='SCIP', relax=False, record=True, name=''):
        self.backend = backend
        self.solver = pywraplp.Solver.CreateSolver(backend)
        if self.solver is None:
            self.backend = 'CBC'
            self.solver = pywraplp.Solver.CreateSolver('CBC')
        self.relax, self.record, self.name = relax, record, name
        self.families = OrderedDict()      # eq → {'rows','nnz','desc'}
        self.vfam = OrderedDict()          # var family → {'n','type'}
        self.row_cols = []                 # [(row, [cols], fam)] for sparsity
        self.n_bin = self.n_int = self.n_cont = 0
        self.nnz = 0
        self.inf = self.solver.infinity()

    def var(self, kind, lb, ub, name, fam):
        s = self.solver
        if kind == 'B' and not self.relax:
            v = s.IntVar(0, 1, name); self.n_bin += 1
        elif kind == 'I' and not self.relax:
            v = s.IntVar(lb, ub, name); self.n_int += 1
        else:
            v = s.NumVar(lb, ub, name); self.n_cont += 1
        d = self.vfam.setdefault(fam, {'n': 0, 'type': kind})
        d['n'] += 1
        return v

    def add(self, terms, lb, ub, fam, desc=''):
        ct = self.solver.Constraint(lb, ub)
        cols = []
        for var, coef in terms:
            if coef != 0:
                ct.SetCoefficient(var, ct.GetCoefficient(var) + coef)
                cols.append(var.index())
        d = self.families.setdefault(fam, {'rows': 0, 'nnz': 0, 'desc': desc})
        d['rows'] += 1
        d['nnz'] += len(cols)
        self.nnz += len(cols)
        if self.record:
            self.row_cols.append((ct.index(), cols, fam))
        return ct

    def dims(self):
        return {'rows': self.solver.NumConstraints(), 'cols': self.solver.NumVariables(),
                'binaries': self.n_bin, 'integers': self.n_int, 'continuous': self.n_cont,
                'nnz': self.nnz}

    def solve(self, time_limit=60.0, threads=1):
        s = self.solver
        s.SetTimeLimit(int(max(0.1, time_limit) * 1000))
        if self.backend == 'SCIP' and threads > 1:
            try:
                s.SetNumThreads(int(threads))
            except Exception:
                pass
        t0 = time.perf_counter()
        st = s.Solve()
        t = time.perf_counter() - t0
        res = {'status': STATUS_NAMES.get(st, str(st)), 'time': t, 'backend': self.backend}
        res.update(self.dims())
        ok = st in (pywraplp.Solver.OPTIMAL, pywraplp.Solver.FEASIBLE)
        res['ok'] = ok
        res['obj'] = s.Objective().Value() if ok else None
        try:
            res['bound'] = s.Objective().BestBound() if ok else None
        except Exception:
            res['bound'] = None
        try:
            res['nodes'] = int(s.nodes())
        except Exception:
            res['nodes'] = None
        try:
            res['iterations'] = int(s.iterations())
        except Exception:
            res['iterations'] = None
        if ok and res['bound'] is not None and res['obj'] not in (None, 0):
            res['gap'] = abs(res['obj'] - res['bound']) / max(1e-9, abs(res['obj']))
        else:
            res['gap'] = None
        res['timeout'] = (st != pywraplp.Solver.OPTIMAL and st != pywraplp.Solver.INFEASIBLE
                          and t >= 0.9 * time_limit)
        return res


# ═══════════════════════════════════════════════════════════════════════════
# 4. THESIS PSEUDOCODE (Annex VII / Chapter II), shown in the X-ray panel
# ═══════════════════════════════════════════════════════════════════════════
PSEUDO = OrderedDict()
PSEUDO['DATA'] = [
    "Network G = (N, E, D),  N = N_A ∪ N_R ∪ N_F             (§2.1.1)",
    "d(i,j) = κ · d_ij  (Haversine Eq. 2.1 or planar, κ ≥ 1)",
    "Capacities α_i (i∈N_A), β_j (j∈N_R), γ_k, π_k (k∈N_F)",
    "Demand f0(h,i), h ∈ H, i ∈ N_A",
    "P0 = Σ_i Σ_h h · f0(h,i)                                  (Eq. 2.2)",
]
PSEUDO['ALG1'] = [
    "Algorithm I — Family identifiers",
    "Input: N_A ; H ; f0(h,i).   Output: I ; h_id, o_id, q_id",
    "1.  I ← ∅",
    "2.  for each origin i ∈ N_A:",
    "2.1     for each h ∈ H such that f0(h,i) > 0:",
    "(a)         create id ← (h, i)",
    "(b)         add id to I",
    "(c)         h_id ← h ;  o_id ← i ;  q_id ← f0(h,i)",
    "(d)         register id ≡ (h, i)  (bijection)",
    "3.  return I = {id_1,…,id_|I|} and h_id, o_id, q_id      O(|N_A|·|H|)",
]
PSEUDO['PI'] = [
    "Problem I deterministic  P_I^D  (§2.3)",
    "x_id,i,j ∈ {0,…,q_id}  ∀ id ∈ I, (i,j) ∈ E                (2.14)",
    "y_j ∈ {0,1}  ∀ j ∈ N_R ∪ N_F                              (2.15)",
    "min Σ_id Σ_(i,j) c·d_ij·h_id·x_id,i,j + Σ_j K_j·y_j        (2.3)",
    "Σ_j x_id,i,j − Σ_j x_id,j,i = q_id·[i = o_id]   ∀id, i∈N_A  (2.4)",
    "Σ_j x_id,i,j − Σ_j x_id,j,i = 0                 ∀id, i∈N_R  (2.5)",
    "Σ_id Σ_j h_id·x_id,i,j ≤ α_i                    ∀ i ∈ N_A  (2.6)",
    "Σ_id Σ_i h_id·x_id,i,j ≤ β_j                    ∀ j ∈ N_R  (2.7)",
    "Σ_id Σ_j h_id·x_id,j,k ≤ γ_k                    ∀ k ∈ N_F  (2.8)",
    "Σ_id h_id(Σ_j x_id,j,k − Σ_j x_id,k,j) ≤ π_k    ∀ k ∈ N_F  (2.9)",
    "Δ_id(N_A) + Δ_id(N_F) = 0                       ∀ id  (2.10–2.11)",
    "Δ_id({k}) ≤ 0                                   ∀id, k∈N_F (2.12)",
    "Σ_id Σ_i x_id,i,j ≤ M_j·y_j                     ∀ j  (2.13)",
    "SOLVE  min {cᵀx : Ax ≤ b, x ∈ X}  (branch-and-bound)",
    "return x^F*, y*",
]
PSEUDO['ALG2'] = [
    "Algorithm II — Family-route extraction from P_I^D",
    "Input: x^F, I (h_id, o_id, q_id), G.   Output: Ω",
    "1.  Ω ← ∅",
    "2.  for each id ∈ I:",
    "2.1     E_id ← {(i,j): x_id,i,j > 0};  residual g[i][j] ← x_id,i,j",
    "2.2     for each k ∈ N_F: a_id,k ← Σ_j x_id,j,k − Σ_j x_id,k,j ;  if a>0: g[k][T] ← a_id,k",
    "2.3     while ∃ path σ = ⟨o_id,…,T⟩ with g > 0 on all arcs:",
    "(a)         f ← min_(i,j)∈σ g[i][j]         (bottleneck)",
    "(b)         σ' ← σ without T ;  Ω ← Ω ∪ {(σ', f, h_id)}",
    "(c)         for each (i,j) ∈ σ:  g[i][j] ← g[i][j] − f",
    "3.  return Ω          O(|I|·|E|·(|N|+|E|))  — class P",
]
PSEUDO['ALG3'] = [
    "Algorithm III — Routes grouped by origin",
    "Input: x^F, I, G.   Output: Ω = ⊔_o Ω_o,  Ω_o = {r : O(r) = o}",
    "1.  Ω ← ∅ and Ω_o ← ∅ for all o ∈ N_A",
    "2.  group identifiers by origin: add id to block of o_id",
    "3.  for each origin o in canonical order o_1 < o_2 < …:",
    "3.1     for each id of the block of o:",
    "(b)         extract its routes (Alg. II steps 2.1–2.3)",
    "(c)         add each route to Ω_o",
    "4.  return Ω  (partition check + order invariance, Example 2.3)",
]
PSEUDO['PII'] = [
    "Problem II deterministic  P_II^D  (§2.5–2.6)",
    "τ_v,r = ⌈((d_r^ida + d_r^reg)/v_v + h_r f_r t^serv)/Δ⌉      (2.18–2.19)",
    "Contr_r = {r' : σ_r' ⊇ σ_r prefix, r' ≠ r}                (containment)",
    "W_v,r,k, U_v, Q_v,k ∈ {0,1};  F_v,r,k, T^ini, T^fin, T_o^ms ∈ Z+;  μ_r   (2.34)",
    "min Σ C^fix U + Σ c^W W + w_ms Σ_o T_o^ms + ε Σ Q + M_μ Σ h_r μ_r   (2.21)",
    "Σ_v Σ_k F_v,r,k + μ_r = f_r                                 (2.22)",
    "F_v,r,k ≤ f_r (W_v,r,k + Σ_{r'∈Contr_r} W_v,r',k)           (2.23a)",
    "W_v,r,k ≤ F_v,r,k                                          (2.23b)",
    "Σ_r h_r F_v,r,k ≤ Cap_v                                    (2.24)",
    "W_v,r,k ≤ VehOrig_v,O(r)                                   (2.25)",
    "T^fin_v,k ≥ T^ini_v,k + τ_v,r W_v,r,k                       (2.26)",
    "T^ini_v,k ≥ T^fin_v,k−1                                    (2.27)",
    "T^fin_v,k ≤ T_max                                         (2.28)",
    "W_v,r1,k + W_v,r2,k ≤ 1  (r1, r2 not in containment)        (2.29)",
    "Σ_r W_v,r,1 ≤ |Ω|·U_v                                     (2.30)",
    "Σ_r W_v,r,k+1 ≤ Σ_r W_v,r,k                               (2.31)",
    "T_o^ms ≥ T^fin_v,k − T_max(1 − W_v,r,k),  r ∈ Ω_o           (2.32)",
    "Q_v,k ≥ W_v,r,k ;  Q_v,k ≤ Σ_r W_v,r,k                    (2.33)",
    "SOLVE MIP  (bin packing inside ⇒ NP-hard)",
    "Post-optimal: k*_v (2.20a), ρ^ret_v,k (2.20b), τ^op (2.20c)",
]
PSEUDO['ALG4'] = [
    "Algorithm IV — Hierarchical Decomposition by Origin (DJO)",
    "Input: Ω (σ_r, f_r, h_r, O, D), fleet V, N_A, Ω_o, K",
    "1.  Dem_o ← Σ_{r∈Ω_o} h_r f_r   for each o",
    "2.  Phase 1 — master (Eqs. 2.38–2.41):",
    "      min Σ_v Σ_o (C^km d^ida_v,o + w_ms τ̂_v,o ⌈Dem_o/Cap_v⌉) Y_v,o + M_σ Σ σ_o",
    "      Σ_o Y_v,o ≤ 1 ;  Σ_v K_max Cap_v Y_v,o + σ_o ≥ Dem_o ;  Y_v,o ≤ VehOrig_v,o",
    "      V_o ← {v : VehOrig_v,o = 1} under (H4),  else  V_o ← {v : Y*_v,o = 1}",
    "3.  Phase 2 — for each o with V_o ≠ ∅:",
    "3.a     k_o ← min{K_max, ⌈Dem_o / Σ_{V_o} Cap_v⌉ + K^hol}",
    "3.b     build P_II,o^D on V_o × Ω_o × K_o  (Eqs. 2.21–2.34)",
    "3.c     solve P_II,o^D",
    "4.  aggregate:  x* = ⊔_o x_o*,   T^ms* = max_o T_o^ms*",
    "5.  return solution;  N_DJO = Σ_o |V_o||Ω_o||K_o| ≤ |V||Ω||K|   (Thm 2.1)",
]
PSEUDO['POST'] = [
    "Post-optimal operational evaluation (§2.5.3)",
    "k*_v = max{k : Σ_r W_v,r,k ≥ 1}                            (2.20a)",
    "ρ^ret_v,k = 1 if k < k*_v ;  ρ_v if k = k*_v ;  0 if idle   (2.20b)",
    "τ^op_v,r,k = ρ^ret τ^ret_v,r + (1 − ρ^ret) τ^nr_v,r          (2.20c)",
    "report costs, makespan T^ms = max_o T_o^ms, coverage",
]


# ═══════════════════════════════════════════════════════════════════════════
# 5. TRACED ALGORITHMS & MODELS
# ═══════════════════════════════════════════════════════════════════════════
def gen_data(inst):
    S = 'Data'
    yield Step('DATA', 0, S, f"Network G=(N,E,D): |N_A|={len(inst.NA)}, |N_R|={len(inst.NR)}, "
               f"|N_F|={len(inst.NF)}, |E|={len(inst.arcs)}", inst.summary(), viz={'stage': S})
    yield Step('DATA', 1, S, f"Arc lengths d(i,j) with detour κ={inst.params.get('kappa', 1.3)}",
               {'arcs': len(inst.arcs)})
    yield Step('DATA', 2, S, "Node capacities α, β, γ, π loaded",
               {'pi': dict(inst.pi), 'beta': dict(inst.beta)})
    for (h, i), q in sorted(inst.f0.items(), key=lambda t: (natkey(t[0][1]), t[0][0])):
        yield Step('DATA', 3, S, f"f0(h={h}, {i}) = {q}", {'h': h, 'i': i, 'q': q},
                   kind='micro', viz={'node_pulse': i})
    yield Step('DATA', 4, S, f"P0 = {inst.P0} persons to evacuate (Eq. 2.2)", {'P0': inst.P0})
    return inst.P0


def gen_alg1(inst):
    """Algorithm I — family identifiers (Annex VII)."""
    S = 'Alg I'
    I = OrderedDict()
    yield Step('ALG1', 2, S, "I ← ∅", {'|I|': 0}, viz={'stage': S})
    n = 0
    for i in inst.NA:
        yield Step('ALG1', 3, S, f"origin i = {i}", {'i': i}, viz={'node_pulse': i})
        for h in inst.H:
            q = inst.f0.get((h, i), 0)
            if q <= 0:
                yield Step('ALG1', 4, S, f"f0({h},{i}) = 0 → pair discarded", {'h': h, 'i': i}, kind='micro')
                continue
            n += 1
            yield Step('ALG1', 5, S, f"create id{n} ← (h={h}, {i})", {'id': n, 'h': h, 'i': i}, kind='micro')
            I[n] = {'h': h, 'o': i, 'q': q}
            yield Step('ALG1', 6, S, f"add id{n} to I (|I| = {len(I)})", {'|I|': len(I)}, kind='micro')
            yield Step('ALG1', 7, S, f"h_id{n}={h}, o_id{n}={i}, q_id{n}={q}",
                       {'id': n, 'h': h, 'o': i, 'q': q}, viz={'node_pulse': i})
            yield Step('ALG1', 8, S, f"id{n} ≡ ({h}, {i})", kind='micro')
    P = sum(v['h'] * v['q'] for v in I.values())
    yield Step('ALG1', 9, S, f"|I| = {len(I)} of |H|·|N_A| = {len(inst.H) * len(inst.NA)} pairs; "
               f"Σ h_id q_id = {P} = P0 ✓" if P == inst.P0 else "P0 mismatch!",
               {'I': {str(k): v for k, v in I.items()}, 'P0': P})
    return I


def gen_PI(inst, I, opts):
    """P_I^D — Eqs. 2.3–2.15, built family by family (X-ray of A)."""
    S = 'P_I^D'
    rec = ModelRecorder(opts.get('backend', 'SCIP'), relax=opts.get('relax', False),
                        record=opts.get('record', True), name='P_I^D')
    NA, NR, NF = inst.NA, inst.NR, inst.NF
    E = sorted(inst.arcs, key=lambda a: (natkey(a[0]), natkey(a[1])))
    out_arcs, in_arcs = defaultdict(list), defaultdict(list)
    for (i, j) in E:
        out_arcs[i].append((i, j)); in_arcs[j].append((i, j))
    micro = opts.get('micro_rows', True)
    yield Step('PI', 0, S, f"Building P_I^D on |I|={len(I)}, |E|={len(E)}", viz={'stage': S})
    x = {}
    for idn, d in I.items():
        for (i, j) in E:
            x[(idn, i, j)] = rec.var('I', 0, d['q'], f"x_{idn}_{i}_{j}", 'x (2.14)')
    yield Step('PI', 1, S, f"x_id,i,j: {len(x)} integer flow variables", {'n_x': len(x)},
               viz={'model': rec})
    y = {j: rec.var('B', 0, 1, f"y_{j}", 'y (2.15)') for j in NR + NF}
    yield Step('PI', 2, S, f"y_j: {len(y)} binary activation variables", {'n_y': len(y)}, viz={'model': rec})
    obj = rec.solver.Objective()
    for (idn, i, j), v in x.items():
        obj.SetCoefficient(v, inst.c_flow * inst.arcs[(i, j)] * I[idn]['h'])
    for j, v in y.items():
        obj.SetCoefficient(v, inst.Kfix.get(j, 1.0))
    obj.SetMinimization()
    yield Step('PI', 3, S, f"Objective (2.3): c={inst.c_flow}, Σ K_j over {len(y)} nodes", viz={'model': rec})
    inf = rec.inf

    def flow_bal(idn, i):
        return [(x[(idn, *a)], 1) for a in out_arcs[i]] + [(x[(idn, *a)], -1) for a in in_arcs[i]]

    # 2.4
    for idn, d in I.items():
        for i in NA:
            rhs = d['q'] if i == d['o'] else 0
            rec.add(flow_bal(idn, i), rhs, rhs, '2.4', 'origin balance')
            if micro:
                yield Step('PI', 4, S, f"(2.4) id{idn} @ {i}: out − in = {rhs}", kind='micro', viz={'node_pulse': i})
    yield Step('PI', 4, S, f"(2.4) origin balance: {rec.families['2.4']['rows']} rows", viz={'model': rec})
    # 2.5
    for idn in I:
        for i in NR:
            rec.add(flow_bal(idn, i), 0, 0, '2.5', 'transit conservation')
            if micro:
                yield Step('PI', 5, S, f"(2.5) id{idn} @ {i}: out − in = 0", kind='micro', viz={'node_pulse': i})
    if NR:
        yield Step('PI', 5, S, f"(2.5) transit conservation: {rec.families['2.5']['rows']} rows", viz={'model': rec})
    # 2.6 – 2.9
    for i in NA:
        rec.add([(x[(idn, *a)], I[idn]['h']) for idn in I for a in out_arcs[i]], -inf, inst.alpha.get(i, inf), '2.6', 'origin capacity α')
    yield Step('PI', 6, S, f"(2.6) α_i caps on {len(NA)} origins", viz={'model': rec})
    for j in NR:
        rec.add([(x[(idn, *a)], I[idn]['h']) for idn in I for a in in_arcs[j]], -inf, inst.beta.get(j, inf), '2.7', 'transit capacity β')
    if NR:
        yield Step('PI', 7, S, f"(2.7) β_j caps on {len(NR)} transit nodes", viz={'model': rec})
    for k in NF:
        rec.add([(x[(idn, *a)], I[idn]['h']) for idn in I for a in in_arcs[k]], -inf, inst.gamma.get(k, inf), '2.8', 'arrival rate γ')
    yield Step('PI', 8, S, f"(2.8) γ_k arrival-rate caps on {len(NF)} shelters", viz={'model': rec})
    for k in NF:
        terms = [(x[(idn, *a)], I[idn]['h']) for idn in I for a in in_arcs[k]]
        terms += [(x[(idn, *a)], -I[idn]['h']) for idn in I for a in out_arcs[k]]
        rec.add(terms, -inf, inst.pi.get(k, inf), '2.9', 'shelter net capacity π')
        yield Step('PI', 9, S, f"(2.9) π_{k} = {inst.pi.get(k)}", kind='micro', viz={'node_pulse': k})
    yield Step('PI', 9, S, f"(2.9) net lodging caps π_k on {len(NF)} shelters", viz={'model': rec})
    # 2.10–2.11
    SA, SF = set(NA), set(NF)

    def delta(idn, Sset):
        t = []
        for (i, j) in E:
            if i in Sset and j not in Sset:
                t.append((x[(idn, i, j)], 1))
            elif i not in Sset and j in Sset:
                t.append((x[(idn, i, j)], -1))
        return t

    for idn in I:
        rec.add(delta(idn, SA) + delta(idn, SF), 0, 0, '2.11', 'global balance')
    yield Step('PI', 10, S, f"(2.11) Δ_id(N_A)+Δ_id(N_F)=0 for {len(I)} ids", viz={'model': rec})
    for idn in I:
        for k in NF:
            rec.add(delta(idn, {k}), -inf, 0, '2.12', 'sink condition')
    yield Step('PI', 11, S, f"(2.12) sink condition: {rec.families['2.12']['rows']} rows", viz={'model': rec})
    Mj = sum(d['q'] for d in I.values())
    for j in NR + NF:
        rec.add([(x[(idn, *a)], 1) for idn in I for a in in_arcs[j]] + [(y[j], -Mj)], -inf, 0, '2.13', 'activation')
    yield Step('PI', 12, S, f"(2.13) activation with M_j = Σ q_id = {Mj}", {'M_j': Mj},
               viz={'model': rec, 'sparsity': rec})
    tl, th = opts.get('time_limit', 60), opts.get('threads', 1)

    def _solve():
        r = rec.solve(tl, th)
        if r['ok']:
            r['X'] = {k: int(round(v.solution_value())) for k, v in x.items() if v.solution_value() > 0.5}
            r['Y'] = {j: int(round(v.solution_value())) for j, v in y.items()}
            ctr = sum(inst.c_flow * inst.arcs[(i, j)] * I[idn]['h'] * q for (idn, i, j), q in r['X'].items())
            r['cost_transport'] = ctr
            r['cost_fixed'] = sum(inst.Kfix.get(j, 1.0) * yy for j, yy in r['Y'].items())
        return r

    res = yield SolveRequest(_solve, 'P_I^D', rec)
    res['dims'] = rec.dims()
    res['families'] = {k: dict(v) for k, v in rec.families.items()}
    if not res['ok']:
        yield Step('PI', 13, S, f"P_I^D status {res['status']} — no flow plan", res, kind='error')
        return res
    flows = defaultdict(int)
    flows_mix = defaultdict(lambda: defaultdict(int))     # arc → {h: families}  (multicommodity view)
    for (idn, i, j), q in res['X'].items():
        flows[(i, j)] += q * I[idn]['h']
        flows_mix[(i, j)][I[idn]['h']] += q
    flows_mix = {a: dict(m) for a, m in flows_mix.items()}
    act = [j for j, v in res['Y'].items() if v]
    yield Step('PI', 13, S, f"{res['status']}  Z_I = {res['obj']:.2f}  "
               f"(transport {res['cost_transport']:.2f} + fixed {res['cost_fixed']:.2f}) "
               f"in {res['time']:.3f}s, B&B nodes = {res['nodes']}",
               {k: res[k] for k in ('status', 'obj', 'bound', 'time', 'nodes', 'iterations', 'dims')},
               viz={'flows': dict(flows), 'flows_mix': flows_mix, 'node_on': act})
    for (i, j), m in sorted(flows_mix.items(), key=lambda t: (natkey(t[0][0]), natkey(t[0][1]))):
        yield Step('PI', 14, S, f"arc {i}→{j}: {mix_label(m)}", {'arc': f"{i}->{j}", 'mix': m},
                   kind='micro', viz={'node_pulse': j})
    yield Step('PI', 14, S, f"x^F*: {len(res['X'])} positive flows; activated nodes {act}",
               {'X': {f"{k}": v for k, v in res['X'].items()},
                'arc_mix': {f"{a}->{b}": mix_label(m) for (a, b), m in flows_mix.items()}})
    res['flows'] = dict(flows)
    res['flows_mix'] = flows_mix
    return res


def _dfs_path(g, src, T):
    """Deterministic DFS over the positive residual graph (Alg II step 2.3)."""
    stack, seen = [(src, [src])], {src}
    visit = []
    while stack:
        u, path = stack.pop()
        visit.append(u)
        if u == T:
            return path, visit
        for w in sorted(g[u], key=natkey, reverse=True):
            if g[u][w] > 0 and w not in seen:
                seen.add(w)
                stack.append((w, path + [w]))
    return None, visit


def gen_extract_id(inst, idn, d, X, Omega, algo, base_line, S, rid0):
    """Steps 2.1–2.3 of Algorithm II for one identifier (shared by Alg III)."""
    g = defaultdict(dict)
    for (k_id, i, j), q in X.items():
        if k_id == idn and q > 0:
            g[i][j] = q
    yield Step(algo, base_line, S, f"id{idn} (h={d['h']}, o={d['o']}, q={d['q']}): "
               f"E_id has {sum(len(v) for v in g.values())} arcs",
               {'E_id': {f"{i}->{j}": q for i in g for j, q in g[i].items()}},
               viz={'residual': {(i, j): q for i in g for j, q in g[i].items()}, 'residual_h': d['h'],
                    'node_pulse': d['o']})
    T = '⊤'
    absorb = {}
    for k in inst.NF:
        a = sum(g[i].get(k, 0) for i in list(g)) - sum(g[k].values()) if k in g or any(k in g[i] for i in g) else 0
        if a > 0:
            g[k][T] = a
            absorb[k] = a
            yield Step(algo, base_line + 1, S, f"a_id{idn},{k} = {a} → virtual arc {k}→T", {'k': k, 'a': a},
                       kind='micro', viz={'node_pulse': k})
    yield Step(algo, base_line + 1, S, f"absorptions a_id,k = {absorb}", {'a': absorb})
    count = 0
    while True:
        path, visit = _dfs_path(g, d['o'], T)
        for u in visit[:40]:
            if u != T:
                yield Step(algo, base_line + 2, S, f"DFS visits {u}", kind='micro', viz={'node_pulse': u})
        if path is None:
            break
        arcs = list(zip(path[:-1], path[1:]))
        f = min(g[i][j] for i, j in arcs)
        bn = min(arcs, key=lambda a: g[a[0]][a[1]])
        real = path[:-1]
        yield Step(algo, base_line + 3, S, f"path {'→'.join(path)} ; bottleneck f = {f} on {bn[0]}→{bn[1]}  "
                   f"[{f}×h{d['h']} = {f * d['h']}p]",
                   {'path': path, 'f': f}, viz={'path': real, 'bottleneck': bn if bn[1] != T else None})
        rid = rid0 + len(Omega) + 1
        dist = sum(inst.arcs.get((a, b), 0.0) for a, b in zip(real[:-1], real[1:]))
        r = Route(rid, tuple(real), int(f), d['h'], d['o'], real[-1], round(dist, 3), idn)
        Omega.append(r)
        count += 1
        yield Step(algo, base_line + 4, S, f"Ω ← Ω ∪ {{r{rid}: {r.label()}, f={f}, h={d['h']}}}  "
                   f"({f} famil{'y' if f == 1 else 'ies'} of size {d['h']} = {f * d['h']} persons)",
                   {'rid': rid, 'seq': list(real), 'f': f, 'h': d['h'], 'd': dist},
                   viz={'route_add': r})
        for i, j in arcs:
            g[i][j] -= f
        yield Step(algo, base_line + 5, S, f"residual decreased by {f}",
                   viz={'residual': {(i, j): q for i in g for j, q in g[i].items() if j != T},
                        'residual_h': d['h']}, kind='micro')
    return count


def gen_alg2(inst, I, X):
    """Algorithm II — Annex VII."""
    S = 'Alg II'
    Omega = []
    yield Step('ALG2', 2, S, "Ω ← ∅  (ledger: every family still at its origin, shelters empty)",
               viz={'stage': S, 'clear_routes': True, 'ledger_reset': True})
    for idn, d in I.items():
        yield Step('ALG2', 3, S, f"identifier id{idn}", {'id': idn})
        n = yield from gen_extract_id(inst, idn, d, X, Omega, 'ALG2', 4, S, 0)
        got = sum(r.f for r in Omega if r.id_src == idn)
        ok = got == d['q']
        yield Step('ALG2', 6, S, f"id{idn}: {n} routes, Σ f_r = {got} {'= q_id ✓' if ok else '≠ q_id ✗'}",
                   {'id': idn, 'routes': n, 'sum_f': got, 'q': d['q'], 'conserved': ok},
                   kind='step' if ok else 'error')
    yield Step('ALG2', 10, S, f"|Ω| = {len(Omega)} family routes; Σ_r h_r f_r = "
               f"{sum(r.persons for r in Omega)}", {'Omega': [route_dict(r) for r in Omega]},
               viz={'routes': list(Omega), 'path': None})
    return Omega


def route_dict(r):
    return {'rid': r.rid, 'seq': list(r.seq), 'f': r.f, 'h': r.h, 'origin': r.origin,
            'dest': r.dest, 'd': r.d, 'persons': r.persons, 'id': r.id_src}


def gen_alg3(inst, I, X, Omega_ref=None):
    """Algorithm III — routes partitioned by origin + order-invariance check."""
    S = 'Alg III'
    yield Step('ALG3', 2, S, "Ω ← ∅ ; Ω_o ← ∅ for all o  (ledger refilled origin by origin)",
               viz={'stage': S, 'ledger_reset': True, 'clear_routes': True})
    blocks = OrderedDict((o, []) for o in inst.NA)
    for idn, d in I.items():
        blocks[d['o']].append(idn)
        yield Step('ALG3', 3, S, f"id{idn} → block of {d['o']}", kind='micro', viz={'node_pulse': d['o']})
    yield Step('ALG3', 3, S, "blocks: " + ", ".join(f"{o}:{len(v)} ids" for o, v in blocks.items()))
    Omega, Omega_o = [], OrderedDict((o, []) for o in inst.NA)
    for o, ids in blocks.items():
        yield Step('ALG3', 4, S, f"origin {o} (canonical order)", viz={'node_pulse': o})
        for idn in ids:
            before = len(Omega)
            yield Step('ALG3', 5, S, f"id{idn} of block {o}", kind='micro')
            yield from gen_extract_id(inst, idn, I[idn], X, Omega, 'ALG3', 6, S, 0)
            for r in Omega[before:]:
                Omega_o[o].append(r)
            yield Step('ALG3', 7, S, f"Ω_{o} now has {len(Omega_o[o])} routes", kind='micro')
    # order invariance (Example 2.3): reverse the canonical order
    rev = []
    for o in reversed(list(blocks)):
        for idn in blocks[o]:
            run_fast(gen_extract_id(inst, idn, I[idn], X, rev, 'ALG3', 6, S, 0))
    canon = lambda L: sorted((r.seq, r.f, r.h) for r in L)
    inv = all(canon([r for r in rev if r.origin == o]) == canon(Omega_o[o]) for o in blocks)
    part = sum(len(v) for v in Omega_o.values()) == len(Omega)
    dem_ok = all(sum(r.f for r in Omega if r.id_src == i) == d['q'] for i, d in I.items())
    same = Omega_ref is None or canon(Omega_ref) == canon(Omega)
    yield Step('ALG3', 8, S, f"Ω = ⊔_o Ω_o {'✓' if part else '✗'} ; order invariance {'✓' if inv else '✗'} ; "
               f"demand recovered {'✓' if dem_ok else '✗'} ; equals Alg II {'✓' if same else '✗'}",
               {'partition': part, 'order_invariant': inv, 'demand_ok': dem_ok, 'equals_alg2': same,
                'Omega_o': {o: [route_dict(r) for r in L] for o, L in Omega_o.items()}},
               viz={'routes': list(Omega)})
    return Omega, Omega_o


# ── P_II^D helpers ─────────────────────────────────────────────────────────
def pii_params(inst, routes, V):
    p = inst.params
    Ckm, ts, Dh = p['Ckm'], p['tserv_h'], p['Delta_h']
    Tmax = int(round(p['horizon_h'] / Dh))
    tau, tau_nr, cW = {}, {}, {}
    for v in V:
        for r in routes:
            hours = (r.d_ida + r.d_reg) / v.speed + r.h * r.f * ts            # Eq. 2.18
            tau[(v.id, r.rid)] = int(math.ceil(hours / Dh - 1e-9))           # Eq. 2.19
            tau_nr[(v.id, r.rid)] = int(math.ceil((r.d_ida / v.speed + r.h * r.f * ts) / Dh - 1e-9))
            cW[(v.id, r.rid)] = Ckm * (r.d_ida + r.d_reg)
    contr = {r.rid: [] for r in routes}
    for a in routes:
        for b in routes:
            if a.rid != b.rid and len(b.seq) >= len(a.seq) and b.seq[:len(a.seq)] == a.seq:
                contr[a.rid].append(b.rid)                                   # b ⊃ a
    maxcW = max(cW.values()) if cW else 0
    maxCf = max((v.cfix for v in V), default=0)
    Mmu = maxcW + maxCf + p['eps'] + p['w_ms'] * Tmax + 1.0                # §2.5.2
    return {'tau': tau, 'tau_nr': tau_nr, 'cW': cW, 'contr': contr, 'Tmax': Tmax, 'Mmu': Mmu}


def auto_Kmax(inst, routes, V):
    if inst.params.get('Kmax', 0):
        return int(inst.params['Kmax'])
    dem = sum(r.persons for r in routes)
    cap = sum(v.cap for v in V) or 1
    return max(2, int(math.ceil(dem / cap)) + int(inst.params.get('K_hol', 2)))


def gen_PII(inst, routes, V, K, origins, opts, tag='mono'):
    """P_II^D — Eqs. 2.21–2.34 on V × Ω × K (monolithic or one DJO block)."""
    S = 'P_II^D'
    algo = 'PII'
    rec = ModelRecorder(opts.get('backend', 'SCIP'), relax=opts.get('relax', False),
                        record=opts.get('record', True), name=f"P_II^D[{tag}]")
    pp = pii_params(inst, routes, V)
    if opts.get('Mmu') is not None:          # DJO: one global M_μ so that Z = Σ_o Z_o (Thm 2.1)
        pp['Mmu'] = opts['Mmu']
    tau, cW, contr, Tmax, Mmu = pp['tau'], pp['cW'], pp['contr'], pp['Tmax'], pp['Mmu']
    p = inst.params
    Ks = list(range(1, K + 1))
    R = {r.rid: r for r in routes}
    micro = opts.get('micro_rows', True) and len(V) * len(routes) * K <= 400
    yield Step(algo, 1, S, f"[{tag}] τ_v,r and c^W for |V|={len(V)} × |Ω|={len(routes)}; T_max={Tmax} units, "
               f"M_μ={Mmu:.1f}", {'tau': {f"{a}|r{b}": t for (a, b), t in pp['tau'].items()}},
               viz={'stage': S})
    ncont = sum(len(c) for c in contr.values())
    yield Step(algo, 2, S, f"[{tag}] containment relations Σ|Contr_r| = {ncont}",
               {'contr': {f"r{k}": v for k, v in contr.items() if v}})
    W, F = {}, {}
    for v in V:
        for r in routes:
            for k in Ks:
                W[(v.id, r.rid, k)] = rec.var('B', 0, 1, f"W_{v.id}_{r.rid}_{k}", 'W')
                F[(v.id, r.rid, k)] = rec.var('I', 0, r.f, f"F_{v.id}_{r.rid}_{k}", 'F')
    Ti = {(v.id, k): rec.var('I', 0, Tmax, f"Ti_{v.id}_{k}", 'T^ini') for v in V for k in Ks}
    Tf = {(v.id, k): rec.var('I', 0, Tmax, f"Tf_{v.id}_{k}", 'T^fin') for v in V for k in Ks}
    U = {v.id: rec.var('B', 0, 1, f"U_{v.id}", 'U') for v in V}
    Q = {(v.id, k): rec.var('B', 0, 1, f"Q_{v.id}_{k}", 'Q') for v in V for k in Ks}
    Tms = {o: rec.var('I', 0, Tmax, f"Tms_{o}", 'T^ms') for o in origins}
    mu = {r.rid: rec.var('I', 0, r.f, f"mu_{r.rid}", 'μ') for r in routes}
    yield Step(algo, 3, S, f"[{tag}] variables: {len(W)} W (binary), {len(F)} F, {len(Q)} Q, "
               f"{len(U)} U, {len(Tms)} T^ms, {len(mu)} μ  →  |V||Ω||K| = {len(W)}",
               {'n_W': len(W), 'dims': rec.dims()}, viz={'model': rec})
    obj = rec.solver.Objective()
    for v in V:
        obj.SetCoefficient(U[v.id], v.cfix)
    for (vid, rid, k), w in W.items():
        obj.SetCoefficient(w, cW[(vid, rid)])
    for o in origins:
        obj.SetCoefficient(Tms[o], p['w_ms'])
    for q in Q.values():
        obj.SetCoefficient(q, p['eps'])
    for rid, m in mu.items():
        obj.SetCoefficient(m, Mmu * R[rid].h)
    obj.SetMinimization()
    yield Step(algo, 4, S, f"[{tag}] objective (2.21) assembled", viz={'model': rec})
    inf = rec.inf
    for r in routes:                                                   # 2.22
        rec.add([(F[(v.id, r.rid, k)], 1) for v in V for k in Ks] + [(mu[r.rid], 1)], r.f, r.f, '2.22', 'coverage')
    yield Step(algo, 5, S, f"(2.22) coverage: {len(routes)} rows", viz={'model': rec})
    for v in V:                                                        # 2.23a/b
        for r in routes:
            for k in Ks:
                t = [(F[(v.id, r.rid, k)], 1), (W[(v.id, r.rid, k)], -r.f)]
                t += [(W[(v.id, rc, k)], -r.f) for rc in contr[r.rid]]
                rec.add(t, -inf, 0, '2.23a', 'consolidation')
                rec.add([(W[(v.id, r.rid, k)], 1), (F[(v.id, r.rid, k)], -1)], -inf, 0, '2.23b', 'link')
                if micro:
                    yield Step(algo, 6, S, f"(2.23a) F[{v.id},r{r.rid},{k}] ≤ {r.f}(W + {len(contr[r.rid])} containers)",
                               kind='micro')
    yield Step(algo, 6, S, f"(2.23a) consolidation: {rec.families['2.23a']['rows']} rows", viz={'model': rec})
    yield Step(algo, 7, S, f"(2.23b) W ≤ F: {rec.families['2.23b']['rows']} rows", viz={'model': rec})
    for v in V:                                                        # 2.24
        for k in Ks:
            rec.add([(F[(v.id, r.rid, k)], r.h) for r in routes], -inf, v.cap, '2.24', 'vehicle capacity')
    yield Step(algo, 8, S, f"(2.24) capacity Cap_v: {rec.families['2.24']['rows']} rows", viz={'model': rec})
    for v in V:                                                        # 2.25
        for r in routes:
            for k in Ks:
                rec.add([(W[(v.id, r.rid, k)], 1)], -inf, inst.vehorig.get((v.id, r.origin), 0), '2.25', 'compatibility')
    yield Step(algo, 9, S, f"(2.25) VehOrig compatibility: {rec.families['2.25']['rows']} rows", viz={'model': rec})
    for v in V:                                                        # 2.26
        for r in routes:
            for k in Ks:
                rec.add([(Tf[(v.id, k)], 1), (Ti[(v.id, k)], -1), (W[(v.id, r.rid, k)], -tau[(v.id, r.rid)])],
                        0, inf, '2.26', 'duration')
    yield Step(algo, 10, S, f"(2.26) durations τ_v,r: {rec.families['2.26']['rows']} rows", viz={'model': rec})
    for v in V:                                                        # 2.27
        for k in Ks[1:]:
            rec.add([(Ti[(v.id, k)], 1), (Tf[(v.id, k - 1)], -1)], 0, inf, '2.27', 'sequencing')
    if K > 1:
        yield Step(algo, 11, S, f"(2.27) sequencing: {rec.families['2.27']['rows']} rows", viz={'model': rec})
    for v in V:                                                        # 2.28
        for k in Ks:
            rec.add([(Tf[(v.id, k)], 1)], -inf, Tmax, '2.28', 'horizon')
    yield Step(algo, 12, S, f"(2.28) horizon T_max={Tmax}", viz={'model': rec})
    n29 = 0                                                            # 2.29
    rl = list(routes)
    for v in V:
        for k in Ks:
            for a in range(len(rl)):
                r1 = rl[a]
                for b in range(a + 1, len(rl)):
                    r2 = rl[b]
                    if r1.rid in contr[r2.rid] or r2.rid in contr[r1.rid]:
                        continue
                    if not (inst.vehorig.get((v.id, r1.origin), 0) and inst.vehorig.get((v.id, r2.origin), 0)):
                        continue        # both W already fixed to 0 by (2.25): row would be redundant
                    rec.add([(W[(v.id, r1.rid, k)], 1), (W[(v.id, r2.rid, k)], 1)], -inf, 1, '2.29', 'packing')
                    n29 += 1
        if n29 and micro:
            yield Step(algo, 13, S, f"(2.29) packing rows so far {n29}", kind='micro')
    yield Step(algo, 13, S, f"(2.29) packing incompatibilities: {n29} rows  (O(|V||K||Ω|²))",
               viz={'model': rec})
    for v in V:                                                        # 2.30
        rec.add([(W[(v.id, r.rid, 1)], 1) for r in routes] + [(U[v.id], -len(routes))], -inf, 0, '2.30', 'activation')
    yield Step(algo, 14, S, f"(2.30) vehicle activation: {len(V)} rows", viz={'model': rec})
    for v in V:                                                        # 2.31
        for k in Ks[:-1]:
            rec.add([(W[(v.id, r.rid, k + 1)], 1) for r in routes] + [(W[(v.id, r.rid, k)], -1) for r in routes],
                    -inf, 0, '2.31', 'continuity')
    if K > 1:
        yield Step(algo, 15, S, f"(2.31) trip continuity: {rec.families['2.31']['rows']} rows", viz={'model': rec})
    for o in origins:                                                  # 2.32
        for r in routes:
            if r.origin != o:
                continue
            for v in V:
                for k in Ks:
                    rec.add([(Tms[o], 1), (Tf[(v.id, k)], -1), (W[(v.id, r.rid, k)], -Tmax)], -Tmax, inf, '2.32', 'makespan')
    yield Step(algo, 16, S, f"(2.32) makespan by origin: {rec.families.get('2.32', {}).get('rows', 0)} rows",
               viz={'model': rec})
    for v in V:                                                        # 2.33
        for k in Ks:
            for r in routes:
                rec.add([(Q[(v.id, k)], 1), (W[(v.id, r.rid, k)], -1)], 0, inf, '2.33', 'active trip')
            rec.add([(Q[(v.id, k)], 1)] + [(W[(v.id, r.rid, k)], -1) for r in routes], -inf, 0, '2.33', 'active trip')
    yield Step(algo, 17, S, f"(2.33) active-trip indicators: {rec.families['2.33']['rows']} rows",
               {'dims': rec.dims()}, viz={'model': rec, 'sparsity': rec})
    tl, th = opts.get('time_limit', 60), opts.get('threads', 1)

    def _solve():
        res = rec.solve(tl, th)
        if res['ok']:
            res['W'] = [k for k, w in W.items() if w.solution_value() > 0.5]
            res['F'] = {k: int(round(f.solution_value())) for k, f in F.items() if f.solution_value() > 0.5}
            res['Ti'] = {k: int(round(t.solution_value())) for k, t in Ti.items()}
            res['Tf'] = {k: int(round(t.solution_value())) for k, t in Tf.items()}
            res['U'] = {k: int(round(u.solution_value())) for k, u in U.items()}
            res['Q'] = [k for k, q in Q.items() if q.solution_value() > 0.5]
            res['mu'] = {k: int(round(m.solution_value())) for k, m in mu.items() if m.solution_value() > 0.5}
            res['Tms'] = {o: int(round(t.solution_value())) for o, t in Tms.items()}
        return res

    res = yield SolveRequest(_solve, f"P_II^D [{tag}]", rec)
    res['dims'] = rec.dims()
    res['families'] = {k: dict(v) for k, v in rec.families.items()}
    res['K'] = K
    res['tag'] = tag
    if not res['ok']:
        yield Step(algo, 18, S, f"[{tag}] status {res['status']}", res, kind='error')
        return res
    res['trips'] = build_trips(inst, routes, V, Ks, res, pp)
    res['breakdown'] = {
        'fixed': sum(v.cfix * res['U'][v.id] for v in V),
        'variable': sum(cW[(a, b)] for (a, b, k) in res['W']),
        'makespan': p['w_ms'] * sum(res['Tms'].values()),
        'eps_trips': p['eps'] * len(res['Q']),
        'uncovered': sum(Mmu * R[rid].h * m for rid, m in res['mu'].items()),
    }
    unc = sum(R[rid].h * m for rid, m in res['mu'].items())
    yield Step(algo, 18, S, f"[{tag}] {res['status']}  Z_II = {res['obj']:.3f}, trips = {len(res['trips'])}, "
               f"uncovered persons = {unc}, {res['time']:.3f}s, nodes = {res['nodes']}",
               {k: res.get(k) for k in ('status', 'obj', 'bound', 'gap', 'time', 'nodes', 'iterations',
                                        'dims', 'breakdown', 'Tms')},
               viz={'fleet': res['trips']})
    return res


def build_trips(inst, routes, V, Ks, res, pp):
    R = {r.rid: r for r in routes}
    trips = []
    Wset = set(res['W'])
    for v in V:
        for k in Ks:
            main = [rid for (vid, rid, kk) in Wset if vid == v.id and kk == k]
            if not main:
                continue
            fam = {rid: res['F'].get((v.id, rid, k), 0) for rid in R if res['F'].get((v.id, rid, k), 0) > 0}
            cons = {rid: f for rid, f in fam.items() if rid not in main}
            rmain = max(main, key=lambda rid: (len(R[rid].seq), R[rid].d))
            persons = sum(R[rid].h * f for rid, f in fam.items())
            mix = defaultdict(int)
            for rid, f in fam.items():
                mix[R[rid].h] += f
            trips.append({'vehicle': v.id, 'k': k, 'routes': sorted(main), 'main': rmain,
                          'seq': list(R[rmain].seq), 'consolidated': cons, 'families': sum(fam.values()),
                          'persons': persons, 'mix': dict(mix), 'Tini': res['Ti'][(v.id, k)], 'Tfin': res['Tf'][(v.id, k)],
                          'tau': max(pp['tau'][(v.id, rid)] for rid in main),
                          'tau_nr': max(pp['tau_nr'][(v.id, rid)] for rid in main),
                          'origin': R[rmain].origin, 'cap': v.cap, 'rho': v.rho})
    return trips


def gen_post(inst, trips, label='solution'):
    """Eqs. 2.20a–2.20c."""
    S = 'Post-opt'
    yield Step('POST', 0, S, f"Operational evaluation of {label}", viz={'stage': S})
    byv = defaultdict(list)
    for t in trips:
        byv[t['vehicle']].append(t)
    Ckm = inst.params['Ckm']
    tot_mip = tot_op = 0.0
    Dh = inst.params['Delta_h']
    for vid, L in byv.items():
        L.sort(key=lambda t: t['k'])
        kstar = max(t['k'] for t in L)
        yield Step('POST', 1, S, f"{vid}: k* = {kstar}", {'vehicle': vid, 'k*': kstar}, kind='micro')
        for t in L:
            rret = 1 if t['k'] < kstar else t['rho']
            t['rho_ret'] = rret
            t['tau_op'] = rret * t['tau'] + (1 - rret) * t['tau_nr']
            d = max(_route_len(inst, t['seq']), 0.0)
            t['cost_mip'] = Ckm * 2 * d
            t['cost_op'] = Ckm * (2 * d if rret else d)
            tot_mip += t['cost_mip']; tot_op += t['cost_op']
            yield Step('POST', 2, S, f"{vid} k={t['k']}: ρ^ret={rret} → τ^op = {t['tau_op']} "
                       f"(τ^ret={t['tau']}, τ^nr={t['tau_nr']})", kind='micro')
    yield Step('POST', 3, S, f"τ^op computed for {len(trips)} trips; variable cost MIP {tot_mip:.2f} → "
               f"operational {tot_op:.2f}", {'cost_mip': tot_mip, 'cost_op': tot_op})
    ms = max([t['Tini'] + t['tau_op'] for t in trips], default=0)
    yield Step('POST', 4, S, f"Operational makespan ≈ {ms} units = {ms * Dh:.2f} h",
               {'makespan_op_units': ms})
    return {'cost_mip_var': tot_mip, 'cost_op_var': tot_op, 'makespan_op': ms}


def _route_len(inst, seq):
    return sum(inst.arcs.get((a, b), inst.arcs.get((b, a), 0.0)) for a, b in zip(seq[:-1], seq[1:]))


def gen_master(inst, routes, V, Dem, opts):
    """DJO Phase 1 — Eqs. 2.38–2.41."""
    S = 'P_II^D'
    rec = ModelRecorder(opts.get('backend', 'SCIP'), record=opts.get('record', True), name='Master')
    p = inst.params
    pp = pii_params(inst, routes, V)
    Kmax = opts['Kmax']
    O = [o for o in inst.NA if Dem.get(o, 0) > 0]
    Y = {(v.id, o): rec.var('B', 0, 1, f"Y_{v.id}_{o}", 'Y') for v in V for o in O}
    sig = {o: rec.var('I', 0, Dem[o], f"sigma_{o}", 'σ') for o in O}
    obj = rec.solver.Objective()
    for v in V:
        for o in O:
            tauhat = max([pp['tau'][(v.id, r.rid)] for r in routes if r.origin == o], default=0)
            c = p['Ckm'] * inst.dist_nodes(v.depot, o) + p['w_ms'] * tauhat * math.ceil(Dem[o] / v.cap)
            obj.SetCoefficient(Y[(v.id, o)], c)
    for o in O:
        obj.SetCoefficient(sig[o], p.get('M_sigma', 1e5))
    obj.SetMinimization()
    inf = rec.inf
    for v in V:
        rec.add([(Y[(v.id, o)], 1) for o in O], -inf, 1, '2.39', 'one origin per vehicle')
    for o in O:
        rec.add([(Y[(v.id, o)], Kmax * v.cap) for v in V] + [(sig[o], 1)], Dem[o], inf, '2.40', 'demand cover')
    for v in V:
        for o in O:
            rec.add([(Y[(v.id, o)], 1)], -inf, inst.vehorig.get((v.id, o), 0), '2.41', 'compatibility')
    yield Step('ALG4', 5, S, f"master built: {len(Y)} Y binaries, rows {rec.dims()['rows']}",
               {'dims': rec.dims()}, viz={'model': rec, 'sparsity': rec})
    res = yield SolveRequest(lambda: _solve_master(rec, Y, sig, opts), 'Master (2.38–2.41)', rec)
    return res


def _solve_master(rec, Y, sig, opts):
    r = rec.solve(opts.get('time_limit', 60), opts.get('threads', 1))
    if r['ok']:
        r['Y'] = [k for k, y in Y.items() if y.solution_value() > 0.5]
        r['sigma'] = {o: s.solution_value() for o, s in sig.items() if s.solution_value() > 0.5}
    return r


def gen_DJO(inst, routes, opts):
    """Algorithm IV — Hierarchical Decomposition by Origin."""
    S = 'P_II^D'
    V = inst.fleet
    t0 = time.perf_counter()
    Kmax = opts['Kmax']
    Dem = defaultdict(int)
    for r in routes:
        Dem[r.origin] += r.persons
    yield Step('ALG4', 2, S, "Dem_o = " + ", ".join(f"{o}:{d}" for o, d in Dem.items()),
               {'Dem': dict(Dem)}, viz={'stage': S})
    h4 = inst.h4_holds()
    opts = dict(opts, Mmu=pii_params(inst, routes, V)['Mmu'])   # objective (2.21) coefficients are global
    master = None
    if h4 and not opts.get('force_master', False):
        Vo = {o: [v for v in V if inst.vehorig.get((v.id, o), 0)] for o in inst.NA}
        yield Step('ALG4', 6, S, "(H4) holds → V_o from VehOrig (Lemma 2.1: confined solutions)",
                   {o: [v.id for v in L] for o, L in Vo.items()})
    else:
        yield Step('ALG4', 3, S, "(H4) does not hold → solve master problem" if not h4 else "master forced")
        master = yield from gen_master(inst, routes, V, Dem, opts)
        if not master['ok']:
            yield Step('ALG4', 6, S, f"master status {master['status']}", kind='error')
            return {'ok': False, 'status': master['status']}
        Vo = defaultdict(list)
        for (vid, o) in master['Y']:
            Vo[o].append(next(v for v in V if v.id == vid))
        yield Step('ALG4', 6, S, "V_o ← {v : Y*=1}: " + ", ".join(f"{o}:{[v.id for v in L]}" for o, L in Vo.items()),
                   {'Y': master['Y'], 'sigma': master.get('sigma')})
    subs, N_djo, trips, Z, ok = OrderedDict(), 0, [], 0.0, True
    for o in inst.NA:
        Ro = [r for r in routes if r.origin == o]
        Vo_ = Vo.get(o, [])
        if not Ro:
            continue
        yield Step('ALG4', 7, S, f"origin {o}: |V_o|={len(Vo_)}, |Ω_o|={len(Ro)}", viz={'node_pulse': o})
        if not Vo_:
            yield Step('ALG4', 7, S, f"origin {o}: V_o = ∅ → demand uncovered", kind='error')
            ok = False
            continue
        if opts.get('djo_exact') or inst.params.get('djo_exact'):
            ko = Kmax
        else:
            ko = min(Kmax, math.ceil(Dem[o] / sum(v.cap for v in Vo_)) + int(inst.params.get('K_hol', 2)))
        yield Step('ALG4', 8, S, f"k_{o} = {ko}  (K_max = {Kmax})", {'k_o': ko})
        yield Step('ALG4', 9, S, f"building P_II,{o}^D on {len(Vo_)}×{len(Ro)}×{ko} = {len(Vo_) * len(Ro) * ko} W")
        res = yield from gen_PII(inst, Ro, Vo_, ko, [o], opts, tag=f"DJO:{o}")
        yield Step('ALG4', 10, S, f"P_II,{o}^D → {res['status']} Z_o = {res.get('obj')}")
        subs[o] = res
        N_djo += len(Vo_) * len(Ro) * ko
        if res['ok']:
            Z += res['obj']
            trips += res['trips']
        else:
            ok = False
    Tms = max([max(s['Tms'].values()) for s in subs.values() if s.get('ok') and s.get('Tms')], default=0)
    N_mono = len(V) * len(routes) * Kmax
    elapsed = time.perf_counter() - t0
    out = {'ok': ok, 'status': 'OPTIMAL' if ok and all(s['status'] == 'OPTIMAL' for s in subs.values()) else
           ('FEASIBLE' if ok else 'PARTIAL'), 'obj': Z, 'trips': trips, 'subs': subs, 'N_djo': N_djo,
           'N_mono': N_mono, 'Tms': Tms, 'master': master, 'h4': h4,
           'time': sum(s.get('time', 0) for s in subs.values()) + (master['time'] if master else 0),
           'nodes': sum((s.get('nodes') or 0) for s in subs.values()), 'wall': elapsed,
           'dims': {'binaries': sum(s['dims']['binaries'] for s in subs.values()),
                    'rows': sum(s['dims']['rows'] for s in subs.values()),
                    'cols': sum(s['dims']['cols'] for s in subs.values())}}
    red = 100 * (1 - N_djo / N_mono) if N_mono else 0
    yield Step('ALG4', 11, S, f"aggregation: Z_DJO = Σ_o Z_o = {Z:.3f}; T^ms = max_o T_o^ms = {Tms}",
               {'Z': Z, 'Tms': Tms}, viz={'fleet': trips})
    yield Step('ALG4', 12, S, f"N_DJO = {N_djo} vs |V||Ω||K| = {N_mono} binaries  (↓{red:.1f}%)",
               {'N_djo': N_djo, 'N_mono': N_mono, 'reduction_pct': red})
    return out


def gen_pipeline(inst, opts):
    """Full chain of Figure 2.2."""
    results = OrderedDict()
    results['instance'] = inst.summary()
    yield from gen_data(inst)
    if inst.routes_override is not None:
        Omega = list(inst.routes_override)
        yield Step('ALG3', 8, 'Alg III', f"Ω given by the instance ({len(Omega)} routes) — "
                   "P_I^D stage skipped for this P_II^D benchmark", {'Omega': [route_dict(r) for r in Omega]},
                   viz={'stage': 'Alg III', 'routes': Omega, 'ledger_fill': True})
        results['Omega'] = [route_dict(r) for r in Omega]
    else:
        I = yield from gen_alg1(inst)
        results['I'] = {str(k): v for k, v in I.items()}
        pi = yield from gen_PI(inst, I, opts)
        results['PI'] = _strip(pi)
        if not pi['ok']:
            return results
        Omega = yield from gen_alg2(inst, I, pi['X'])
        Omega3, Omega_o = yield from gen_alg3(inst, I, pi['X'], Omega)
        results['Omega'] = [route_dict(r) for r in Omega]
    mode = opts.get('pii_mode', 'DJO')
    if not opts.get('run_pii', True) or not inst.fleet:
        return results
    Kmax = auto_Kmax(inst, Omega, inst.fleet)
    opts = dict(opts, Kmax=Kmax)
    final_trips = None
    if mode in ('Monolithic', 'Both'):
        mono = yield from gen_PII(inst, Omega, inst.fleet, Kmax, inst.NA, opts, tag='mono')
        results['PII_mono'] = _strip(mono)
        if mono.get('ok'):
            final_trips = mono['trips']
    if mode in ('DJO', 'Both'):
        djo = yield from gen_DJO(inst, Omega, opts)
        results['PII_djo'] = _strip(djo)
        if djo.get('ok'):
            final_trips = djo['trips']
        if mode == 'Both' and results.get('PII_mono', {}).get('ok') and djo.get('ok'):
            zm, zd = results['PII_mono']['obj'], djo['obj']
            yield Step('ALG4', 12, 'P_II^D',
                       f"Monolithic Z = {zm:.3f} vs DJO Z = {zd:.3f}  →  "
                       + ("Theorem 2.1(i): equal ✓" if abs(zm - zd) <= 1e-6 * max(1, abs(zm)) + 1e-3
                          else ("Proposition 2.1: Z_mono ≤ Z_DJO ✓" if zm <= zd + 1e-6 else "Z_DJO < Z_mono (time limit?)")),
                       {'Z_mono': zm, 'Z_djo': zd, 'H4': inst.h4_holds()})
    if final_trips:
        post = yield from gen_post(inst, final_trips)
        results['post'] = post
        results['trips'] = final_trips
    yield Step('POST', 4, 'Report', "Pipeline finished — trace and images stored", viz={'stage': 'Report'})
    return results


def _strip(res):
    """JSON-safe summary of a solver result."""
    out = {}
    for k, v in (res or {}).items():
        if k in ('X',):
            out[k] = {f"id{a}|{b}->{c}": q for (a, b, c), q in v.items()}
        elif k in ('F', 'Ti', 'Tf', 'mu', 'U', 'Y', 'Tms'):
            if isinstance(v, dict):
                out[k] = {str(kk): vv for kk, vv in v.items()}
            elif isinstance(v, (list, tuple, set)):
                out[k] = [str(x) for x in v]
            else:
                out[k] = v
        elif k in ('W', 'Q'):
            out[k] = [str(x) for x in v]
        elif k == 'flows':
            out[k] = {f"{a}->{b}": q for (a, b), q in v.items()}
        elif k == 'flows_mix':
            out[k] = {f"{a}->{b}": {str(h): q for h, q in m.items()} for (a, b), m in v.items()}
        elif k == 'subs':
            out[k] = {o: _strip(s) for o, s in v.items()}
        elif k == 'master':
            out[k] = _strip(v) if v else None
        else:
            out[k] = v
    return out


def mix_label(mix, persons=True, short=False):
    """Multicommodity label: {h: families} → '2×h3 + 1×h5 = 11p'
    (q×hX = q families of size X; families are indivisible commodities)."""
    items = sorted(((int(h), int(q)) for h, q in (mix or {}).items() if int(q) > 0))
    if not items:
        return ''
    body = (" + " if not short else "+").join(f"{q}×h{h}" for h, q in items)
    if persons:
        body += f" = {sum(h * q for h, q in items)}p"
    return body


def json_safe(o):
    if isinstance(o, dict):
        return {str(k): json_safe(v) for k, v in o.items()}
    if isinstance(o, (list, tuple, set)):
        return [json_safe(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, Route):
        return route_dict(o)
    if isinstance(o, (int, float, str, bool)) or o is None:
        if isinstance(o, float) and (math.isnan(o) or math.isinf(o)):
            return None
        return o
    if isinstance(o, ModelRecorder):
        return o.dims()
    return str(o)


# ═══════════════════════════════════════════════════════════════════════════
# 6. GUI — THEME, HELPERS
# ═══════════════════════════════════════════════════════════════════════════
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import tkinter.font as tkfont
import matplotlib
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.patches import Polygon as MplPolygon, Rectangle as MplRect
from matplotlib.lines import Line2D

C = {
    'bg': '#0e131f', 'panel': '#151c2c', 'card': '#1b2438', 'card2': '#222d45', 'line': '#2c3a57',
    'fg': '#e6edf7', 'muted': '#8b9bb4', 'accent': '#4cc9f0', 'accent2': '#b388ff',
    'A': '#4895ef', 'R': '#9aa5b1', 'F': '#2ec4b6', 'flow': '#f72585', 'path': '#ffd166',
    'bottle': '#ef476f', 'ok': '#06d6a0', 'warn': '#ffd166', 'err': '#ef476f', 'arc': '#3d4b6b',
    'hl': '#33415f', 'src_hl': '#3a2f12',
}
ORIGIN_PALETTE = ['#4cc9f0', '#f72585', '#ffd166', '#06d6a0', '#b388ff', '#ff8c42', '#90be6d',
                  '#f94144', '#577590', '#43aa8b', '#f9c74f', '#9b5de5']
H_PALETTE = ['#ffffff', '#ffd166', '#06d6a0', '#4cc9f0', '#ff8c42', '#b388ff', '#f94144', '#90be6d',
             '#f9c74f', '#43aa8b', '#ff99c8', '#a0c4ff']


def h_color(h):
    """Colour of the commodity 'families of size h'."""
    return H_PALETTE[(int(h) - 1) % len(H_PALETTE)]


STAGES = ["Data", "Alg I", "P_I^D", "Alg II", "Alg III", "P_II^D", "Post-opt", "Report"]
STAGE_SUB = ["G=(N,E,D), f0", "identifiers I", "flow x^F", "routes Ω", "blocks Ω_o",
             "fleet W,F,T", "ρ^ret, τ^op", "JSON + PNG"]


def pick_font(cands, size, weight='normal'):
    try:
        fams = set(tkfont.families())
    except Exception:
        fams = set()
    for c in cands:
        if c in fams:
            return (c, size, weight)
    return (cands[-1], size, weight)


def style_axes(ax, title=None):
    ax.set_facecolor(C['card'])
    for s in ax.spines.values():
        s.set_color(C['line'])
    ax.tick_params(colors=C['muted'], labelsize=8)
    ax.xaxis.label.set_color(C['muted'])
    ax.yaxis.label.set_color(C['muted'])
    ax.grid(True, color=C['line'], alpha=0.45, lw=0.6)
    if title:
        ax.set_title(title, color=C['fg'], fontsize=10, loc='left', pad=6)


def new_figure(w=8, h=5):
    fig = Figure(figsize=(w, h), dpi=100, facecolor=C['panel'])
    return fig


def origin_color(inst, o):
    NA = inst.NA
    return ORIGIN_PALETTE[NA.index(o) % len(ORIGIN_PALETTE)] if o in NA else C['accent']


def lerp_color(c1, c2, t):
    t = max(0.0, min(1.0, t))
    a = [int(c1[i:i + 2], 16) for i in (1, 3, 5)]
    b = [int(c2[i:i + 2], 16) for i in (1, 3, 5)]
    return '#%02x%02x%02x' % tuple(int(a[i] + (b[i] - a[i]) * t) for i in range(3))


class ToolTip:
    def __init__(self, widget, text):
        self.w, self.text, self.tip = widget, text, None
        widget.bind('<Enter>', self.show, add='+')
        widget.bind('<Leave>', self.hide, add='+')

    def show(self, _=None):
        if self.tip or not self.text:
            return
        x, y = self.w.winfo_rootx() + 12, self.w.winfo_rooty() + self.w.winfo_height() + 4
        self.tip = tk.Toplevel(self.w)
        self.tip.wm_overrideredirect(True)
        self.tip.wm_geometry(f"+{x}+{y}")
        tk.Label(self.tip, text=self.text, bg='#fff8dc', fg='#111', relief='solid', bd=1,
                 justify='left', font=('TkDefaultFont', 9), wraplength=380).pack(ipadx=4, ipady=2)

    def hide(self, _=None):
        if self.tip:
            self.tip.destroy()
            self.tip = None


# ═══════════════════════════════════════════════════════════════════════════
# 7. NETWORK CANVAS — live reticular structure
# ═══════════════════════════════════════════════════════════════════════════
class NetworkCanvas(tk.Canvas):
    def __init__(self, master, app, **kw):
        super().__init__(master, bg=C['bg'], highlightthickness=0, **kw)
        self.app = app
        self.inst = None
        self.arc_items, self.node_items, self.node_rings = {}, {}, {}
        self.flows, self.node_on, self.residual = {}, set(), {}
        self.flows_mix, self.residual_h = {}, None
        self.path, self.bottleneck, self.routes = None, None, []
        self.trips, self.tnow = [], None
        self.pulses = {}
        self.tokens_on = True
        self.show_mix = True
        self.ledger = None          # live accounting: families left at origins / lodged at shelters
        self.show_ledger = True
        self.flowplay = None        # animated playback of x^F route by route
        self.show_dist = True
        self._phase = 0.0
        self.bind('<Configure>', lambda e: self.redraw())
        self.after(60, self._animate)

    # geometry ------------------------------------------------------------
    def px(self, n):
        node = self.inst.nodes[n]
        W, H = max(200, self.winfo_width()), max(160, self.winfo_height())
        mx = 108 if self.show_ledger else 40          # side margins leave room for the ledger chips
        return mx + node.x * (W - 2 * mx), 34 + node.y * (H - 82)

    def set_instance(self, inst):
        self.inst = inst
        self.reset_state()
        self.ledger_init()
        self.redraw()

    # ── live ledger (origins → shelters) ─────────────────────────────────
    def ledger_init(self):
        if not self.inst:
            return
        tot = defaultdict(dict)
        for (h, i), q in self.inst.f0.items():
            if q > 0:
                tot[i][h] = tot[i].get(h, 0) + q
        self.ledger = {'tot': {i: dict(m) for i, m in tot.items()},
                       'left': {i: dict(m) for i, m in tot.items()},
                       'moving': {i: {} for i in tot},
                       'shel': {k: {} for k in self.inst.NF}}

    def ledger_depart(self, r):
        L = self.ledger
        if not L or r.origin not in L['left']:
            return
        L['left'][r.origin][r.h] = L['left'][r.origin].get(r.h, 0) - r.f

    def ledger_arrive(self, r):
        L = self.ledger
        if not L:
            return
        sh = L['shel'].setdefault(r.dest, {})
        sh[r.h] = sh.get(r.h, 0) + r.f

    def lodged(self, k):
        return sum(h * q for h, q in (self.ledger or {}).get('shel', {}).get(k, {}).items())

    def play_flow(self, routes):
        """Cinematic playback of x^F: each family route leaves its origin, travels σ_r and is lodged at D(r)."""
        if not routes:
            return False
        self.ledger_init()
        by_o = defaultdict(list)
        for r in routes:
            by_o[r.origin].append(r)
        items, end = [], 0
        for o, L in by_o.items():
            for k, r in enumerate(sorted(L, key=lambda r: (r.h, r.rid))):
                pts = [self.px(n) for n in r.seq if n in self.inst.nodes]
                plen = sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(pts[:-1], pts[1:]))
                start = 10 + k * 22
                dur = max(30, int(plen / 5))
                items.append({'r': r, 'start': start, 'dur': dur, 'state': 0})
                end = max(end, start + dur)
        self.flowplay = {'t': 0, 'items': items, 'end': end}
        self.refresh_dynamic()
        return True

    def _draw_ledger(self):
        L = self.ledger
        if not (self.show_ledger and L and self.inst):
            return
        r = self._node_r()
        f7, f7b = ('TkDefaultFont', 7), ('TkDefaultFont', 7, 'bold')
        for i, tot in L['tot'].items():                         # origins: families still waiting
            if i not in self.inst.nodes:
                continue
            x, y = self.px(i)
            hs = sorted(tot)
            hgt = 10 * len(hs) + 14
            cw = 84
            xr = x - r - 6                                   # chip to the LEFT of the origin
            xl = max(2, xr - cw)
            y0 = y - hgt / 2 + 6
            self.create_rectangle(xl, y0 - 6, xr, y0 + hgt - 4, fill='#0b0f19', outline=C['A'], tags='dyn')
            yy = y0
            pleft = 0
            for h in hs:
                left, t = max(0, L['left'][i].get(h, 0)), tot[h]
                pleft += left * h
                self.create_text(xl + 3, yy, text=f"h{h} {left}/{t}", fill=h_color(h), anchor='w', font=f7b, tags='dyn')
                self.create_rectangle(xr - 30, yy - 3, xr - 4, yy + 3, fill='#202a40', outline='', tags='dyn')
                if t:
                    self.create_rectangle(xr - 30, yy - 3, xr - 30 + 26 * left / t, yy + 3, fill=h_color(h),
                                          outline='', tags='dyn')
                yy += 10
            txt, col = (f"{pleft}p waiting", C['warn']) if pleft else ("✓ all departed", C['ok'])
            self.create_text((xl + xr) / 2, yy + 1, text=txt, fill=col, font=f7b, tags='dyn')
        for k in self.inst.NF:                                   # shelters: lodged / π_k
            if k not in self.inst.nodes:
                continue
            x, y = self.px(k)
            cap = self.inst.pi.get(k, 0) or 1
            lod = self.lodged(k)
            frac = min(1.0, lod / cap)
            col = C['ok'] if frac < 0.7 else (C['warn'] if frac < 0.999 else C['err'])
            mix = sorted((L['shel'].get(k) or {}).items())
            hgt = 16 + 10 * len(mix)
            cw = 84
            xl = x + r * 1.15 + 6                            # chip to the RIGHT of the shelter
            xl = min(xl, max(200, self.winfo_width()) - cw - 12)
            cx = xl + cw / 2
            y0 = y - hgt / 2 + 8
            self.create_rectangle(xl, y0 - 8, xl + cw, y0 + hgt - 2, fill='#0b0f19', outline=C['F'], tags='dyn')
            self.create_rectangle(xl + 3, y0 - 5, xl + cw - 3, y0 + 5, fill='#202a40', outline='', tags='dyn')
            self.create_rectangle(xl + 3, y0 - 5, xl + 3 + (cw - 6) * frac, y0 + 5, fill=col, outline='', tags='dyn')
            self.create_text(cx, y0, text=f"{lod}/{int(cap)}" + ("  FULL" if frac >= 0.999 else ""),
                             fill='#0b0f19' if frac > 0.45 else C['fg'], font=f7b, tags='dyn')
            yy = y0 + 12
            for h, q in mix:
                self.create_text(xl + 4, yy, text=f"{q}×h{h} = {q * h}p", fill=h_color(h), anchor='w', font=f7,
                                 tags='dyn')
                yy += 10

    def reset_state(self):
        self.flows, self.node_on, self.residual = {}, set(), {}
        self.flows_mix, self.residual_h = {}, None
        self.flowplay = None
        self.path, self.bottleneck, self.routes = None, None, []
        self.trips, self.tnow = [], None
        self.pulses = {}

    def redraw(self):
        self.delete('all')
        self.arc_items, self.node_items = {}, {}
        if not self.inst:
            return
        W, H = self.winfo_width(), self.winfo_height()
        for gx in range(0, max(W, 1), 40):                          # faint lattice background
            self.create_line(gx, 0, gx, H, fill='#121a2a', tags='bg')
        for gy in range(0, max(H, 1), 40):
            self.create_line(0, gy, W, gy, fill='#121a2a', tags='bg')
        r = self._node_r()
        for (i, j), d in self.inst.arcs.items():
            (x1, y1), (x2, y2) = self.px(i), self.px(j)
            L = math.hypot(x2 - x1, y2 - y1) or 1
            ux, uy = (x2 - x1) / L, (y2 - y1) / L
            it = self.create_line(x1 + ux * r, y1 + uy * r, x2 - ux * (r + 2), y2 - uy * (r + 2),
                                  fill=C['arc'], width=1.6, arrow=tk.LAST, arrowshape=(9, 11, 4),
                                  tags=('arc',))
            self.arc_items[(i, j)] = it
            if self.show_dist and len(self.inst.arcs) <= 90:
                self.create_text((x1 + x2) / 2 + uy * 9, (y1 + y2) / 2 - ux * 9, text=f"{d:g}",
                                 fill='#5c6c8c', font=('TkDefaultFont', 7), tags='dist')
        for n, node in self.inst.nodes.items():
            x, y = self.px(n)
            col = C[node.kind]
            if node.kind == 'A':
                it = self.create_oval(x - r, y - r, x + r, y + r, fill=C['card'], outline=col, width=2.5)
            elif node.kind == 'R':
                it = self.create_rectangle(x - r * .85, y - r * .85, x + r * .85, y + r * .85,
                                           fill=C['card'], outline=col, width=2)
            else:
                it = self.create_polygon(x, y - r * 1.15, x + r * 1.15, y, x, y + r * 1.15, x - r * 1.15, y,
                                         fill=C['card'], outline=col, width=2.5)
            self.node_items[n] = it
            self.create_text(x, y, text=n, fill=C['fg'], font=('TkDefaultFont', 8, 'bold'))
            sub = self._node_sub(n)
            if sub:
                self.create_text(x, y + r + 9, text=sub, fill=C['muted'], font=('TkDefaultFont', 7))
        self._legend()
        self.refresh_dynamic()

    def _node_r(self):
        n = len(self.inst.nodes) if self.inst else 10
        return max(9, min(19, int(220 / math.sqrt(n + 4))))

    def _node_sub(self, n):
        k = self.inst.nodes[n].kind
        if k == 'A':
            q = sum(h * c for (h, i), c in self.inst.f0.items() if i == n)
            nf = sum(c for (h, i), c in self.inst.f0.items() if i == n)
            return f"{nf} fam · {q}p"
        if k == 'F':
            return f"π={self.inst.pi.get(n, '-')}"
        if k == 'R' and self.inst.beta.get(n, 0) < self.inst.P0:
            return f"β={self.inst.beta.get(n)}"
        return ""

    def _legend(self):
        x, y = 10, self.winfo_height() - 14
        items = [('○ origin N_A', C['A']), ('□ transit N_R', C['R']), ('◇ shelter N_F', C['F']),
                 ('━ flow x^F', C['flow']), ('━ path σ', C['path']), ('┅ bottleneck', C['bottle'])]
        for t, c in items:
            self.create_text(x, y, text=t, fill=c, anchor='w', font=('TkDefaultFont', 8))
            x += 8 + 7 * len(t)
        x, y = 10, self.winfo_height() - 30                      # commodities = family sizes
        self.create_text(x, y, text="commodities  q×h = q families of size h:", fill=C['muted'], anchor='w',
                         font=('TkDefaultFont', 8))
        x += 245
        for h in self.inst.H[:12]:
            self.create_oval(x, y - 4, x + 8, y + 4, fill=h_color(h), outline='')
            self.create_text(x + 11, y, text=f"h={h}", fill=h_color(h), anchor='w', font=('TkDefaultFont', 8, 'bold'))
            x += 46

    # dynamic layer -------------------------------------------------------
    def apply_viz(self, viz):
        if not viz or not self.inst:
            return
        if 'flows' in viz:
            self.flows = dict(viz['flows'])
        if 'flows_mix' in viz:
            self.flows_mix = {a: dict(m) for a, m in viz['flows_mix'].items()}
        if 'residual_h' in viz:
            self.residual_h = viz['residual_h']
        if 'node_on' in viz:
            self.node_on = set(viz['node_on'])
        if 'residual' in viz:
            self.residual = dict(viz['residual'])
        if 'path' in viz:
            self.path = viz['path']
            self.bottleneck = viz.get('bottleneck')
        if viz.get('clear_routes'):
            self.routes = []
        if viz.get('ledger_reset'):
            self.ledger_init()
        if 'route_add' in viz:
            self.routes.append(viz['route_add'])
            self.ledger_depart(viz['route_add'])               # families leave the origin …
            self.ledger_arrive(viz['route_add'])               # … and are lodged at D(r)
        if 'routes' in viz:
            self.routes = list(viz['routes'])
            if viz.get('ledger_fill'):
                self.ledger_init()
                for rr in self.routes:
                    self.ledger_depart(rr)
                    self.ledger_arrive(rr)
            self.residual = {}
            self.residual_h = None
            self.path, self.bottleneck = None, None
        if 'fleet' in viz:
            self.trips = viz['fleet']
        if 'node_pulse' in viz and viz['node_pulse'] in self.inst.nodes:
            self.pulses[viz['node_pulse']] = 8
        self.refresh_dynamic()

    def refresh_dynamic(self):
        self.delete('dyn')
        if not self.inst:
            return
        mx = max(self.flows.values()) if self.flows else 1
        for a, it in self.arc_items.items():
            f = self.flows.get(a, 0)
            if f > 0:
                self.itemconfig(it, fill=lerp_color('#7a2a5a', C['flow'], f / mx), width=2 + 6 * f / mx)
            else:
                self.itemconfig(it, fill=C['arc'], width=1.6)
        r = self._node_r()
        for n, it in self.node_items.items():
            k = self.inst.nodes[n].kind
            if n in self.node_on:
                self.itemconfig(it, fill=lerp_color(C['card'], C[k], 0.35), width=3.5)
            else:
                self.itemconfig(it, fill=C['card'], width=2.5 if k != 'R' else 2)
        # routes overlay (offset polylines, coloured by origin)
        if self.routes and not self.path:
            by_seq = defaultdict(int)
            for idx, rt in enumerate(self.routes[-40:]):
                pts = [self.px(n) for n in rt.seq]
                off = (by_seq[rt.seq] - 1) * 3
                by_seq[rt.seq] += 1
                flat = []
                for (x, y) in pts:
                    flat += [x + off, y + off]
                if len(flat) >= 4:
                    self.create_line(*flat, fill=origin_color(self.inst, rt.origin), width=2, dash=(6, 3),
                                     tags='dyn', smooth=False)
        # residual labels
        for (i, j), q in self.residual.items():
            if q > 0 and i in self.inst.nodes and j in self.inst.nodes:
                (x1, y1), (x2, y2) = self.px(i), self.px(j)
                txt = f"{q}×h{self.residual_h}" if self.residual_h else str(q)
                hw = 4 + 3.4 * len(txt)
                col = h_color(self.residual_h) if self.residual_h else C['accent']
                self.create_rectangle((x1 + x2) / 2 - hw, (y1 + y2) / 2 - 7, (x1 + x2) / 2 + hw, (y1 + y2) / 2 + 7,
                                      fill=C['card2'], outline=col, tags='dyn')
                self.create_text((x1 + x2) / 2, (y1 + y2) / 2, text=txt, fill=col,
                                 font=('TkDefaultFont', 8, 'bold'), tags='dyn')
        # multicommodity labels on arcs: q×h (families of size h) = persons
        if self.show_mix and self.flows_mix and not self.residual and self.tnow is None \
                and len(self.flows_mix) <= 60:
            for (i, j), m in self.flows_mix.items():
                if i not in self.inst.nodes or j not in self.inst.nodes:
                    continue
                (x1, y1), (x2, y2) = self.px(i), self.px(j)
                L = math.hypot(x2 - x1, y2 - y1) or 1
                ux, uy = (x2 - x1) / L, (y2 - y1) / L
                cx, cy = (x1 + x2) / 2 - uy * 13, (y1 + y2) / 2 + ux * 13
                items = sorted(m.items())
                parts = [(f"{q}×h{h}", h_color(h)) for h, q in items]
                tot = f"= {sum(h * q for h, q in items)}p"
                widths = [6.2 * len(t) for t, _ in parts] + [6.2 * len(tot)]
                W = sum(widths) + 6 * len(widths)
                if W <= 0.8 * L:                                     # one line: 2×h3 1×h5 = 11p
                    x = cx - W / 2
                    self.create_rectangle(x - 3, cy - 8, x + W + 1, cy + 8, fill='#0b0f19', outline='#5a1a40',
                                          tags='dyn')
                    for (t, col), w in zip(parts, widths):
                        self.create_text(x, cy, text=t, fill=col, anchor='w', font=('TkDefaultFont', 8, 'bold'),
                                         tags='dyn')
                        x += w + 6
                    self.create_text(x, cy, text=tot, fill='#ffe3f1', anchor='w', font=('TkDefaultFont', 8), tags='dyn')
                else:                                                # stacked chip: one row per family size
                    rows = parts + [(tot.replace('= ', 'Σ '), '#ffe3f1')]
                    bw = max(6.2 * len(t) for t, _ in rows) + 8
                    bh = 11 * len(rows) + 4
                    sx = cx + (-uy) * (bh / 2 - 6) if abs(ux) > abs(uy) else cx
                    sy = cy + (ux) * (bh / 2 - 6) if abs(ux) > abs(uy) else cy
                    x0, y0 = sx - bw / 2, sy - bh / 2
                    self.create_rectangle(x0, y0, x0 + bw, y0 + bh, fill='#0b0f19', outline='#5a1a40', tags='dyn')
                    for k, (t, col) in enumerate(rows):
                        self.create_text(x0 + 4, y0 + 8 + 11 * k, text=t, fill=col, anchor='w',
                                         font=('TkDefaultFont', 7, 'bold'), tags='dyn')
        # current path σ and bottleneck
        if self.path and len(self.path) >= 2:
            flat = []
            for n in self.path:
                flat += list(self.px(n))
            self.create_line(*flat, fill=C['path'], width=6, capstyle='round', joinstyle='round', tags='dyn')
            for n in self.path:
                x, y = self.px(n)
                self.create_oval(x - 4, y - 4, x + 4, y + 4, fill=C['path'], outline='', tags='dyn')
        if self.bottleneck and all(b in self.inst.nodes for b in self.bottleneck):
            (x1, y1), (x2, y2) = self.px(self.bottleneck[0]), self.px(self.bottleneck[1])
            self.create_line(x1, y1, x2, y2, fill=C['bottle'], width=4, dash=(5, 3), tags='dyn')
        self._draw_ledger()
        self.tag_raise('dyn')
        self.tag_raise('tok')

    def set_time(self, t):
        self.tnow = t

    def _vehicle_positions(self):
        out = []
        if self.tnow is None:
            return out
        for tr in self.trips:
            dur = tr.get('tau_op', tr['tau']) or 1
            if not (tr['Tini'] <= self.tnow <= tr['Tini'] + dur):
                continue
            s = (self.tnow - tr['Tini']) / dur
            pts = [self.px(n) for n in tr['seq'] if n in self.inst.nodes]
            if len(pts) < 2:
                continue
            if tr.get('rho_ret', 1):
                s = 2 * s if s <= 0.5 else 2 * (1 - s)
            out.append((tr, self._along(pts, s)))
        return out

    @staticmethod
    def _along(pts, s):
        seg = [math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(pts[:-1], pts[1:])]
        tot = sum(seg) or 1
        d = s * tot
        for (a, b), L in zip(zip(pts[:-1], pts[1:]), seg):
            if d <= L:
                t = d / L if L else 0
                return a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t
            d -= L
        return pts[-1]

    def _animate(self):
        try:
            self.delete('tok')
            if self.inst:
                self._phase = (self._phase + 0.025) % 1.0
                r = self._node_r()
                for n in list(self.pulses):                                  # pulses
                    k = self.pulses[n]
                    x, y = self.px(n)
                    rr = r + (8 - k) * 2.5
                    self.create_oval(x - rr, y - rr, x + rr, y + rr, outline=C['accent'],
                                     width=2, tags='tok')
                    self.pulses[n] -= 1
                    if self.pulses[n] <= 0:
                        del self.pulses[n]
                fp = self.flowplay
                if fp:                                                         # x^F playback, route by route
                    fp['t'] += 1
                    changed = False
                    for it in fp['items']:
                        rr = it['r']
                        if it['state'] == 0 and fp['t'] >= it['start']:
                            self.ledger_depart(rr); it['state'] = 1; changed = True
                        if it['state'] == 1 and fp['t'] >= it['start'] + it['dur']:
                            self.ledger_arrive(rr); it['state'] = 2; changed = True
                            self.pulses[rr.dest] = 8
                        if it['state'] == 1:
                            pts = [self.px(n) for n in rr.seq if n in self.inst.nodes]
                            if len(pts) >= 2:
                                x, y = self._along(pts, (fp['t'] - it['start']) / it['dur'])
                                rad = 4 + min(rr.h, 8) * 0.7
                                self.create_oval(x - rad, y - rad, x + rad, y + rad, fill=h_color(rr.h),
                                                 outline='#0b0f19', width=1.5, tags='tok')
                                self.create_text(x, y - rad - 7, text=f"{rr.f}×h{rr.h}", fill=h_color(rr.h),
                                                 font=('TkDefaultFont', 8, 'bold'), tags='tok')
                    if changed:
                        self.refresh_dynamic()
                    P0 = self.inst.P0 or 1
                    tot_l = sum(self.lodged(k) for k in self.inst.NF)
                    self.create_text(12, 14, anchor='w', fill=C['warn'], font=('TkDefaultFont', 10, 'bold'),
                                     text=f"x^F playback · lodged {tot_l}/{P0} persons ({100 * tot_l / P0:.0f}%)",
                                     tags='tok')
                    if fp['t'] > fp['end'] + 25:
                        self.flowplay = None
                if self.tokens_on and self.flows and self.tnow is None and not fp:   # flowing families
                    for (i, j), f in self.flows.items():
                        if i not in self.inst.nodes or j not in self.inst.nodes:
                            continue
                        (x1, y1), (x2, y2) = self.px(i), self.px(j)
                        L = math.hypot(x2 - x1, y2 - y1) or 1
                        nx_, ny_ = -(y2 - y1) / L, (x2 - x1) / L
                        mix = sorted((self.flows_mix.get((i, j)) or {0: 1}).items())
                        nlane = len(mix)
                        for lane, (h, q) in enumerate(mix):                  # one stream per commodity h
                            off = (lane - (nlane - 1) / 2) * 5
                            nt = min(int(q), 4) if h else 2
                            r = 2.2 + (min(int(h), 6) * 0.45 if h else 1)     # bigger dot = bigger family
                            col = h_color(h) if h else '#ffe3f1'
                            for t in range(max(1, nt)):
                                s = (self._phase + t / max(1, nt) + lane * 0.13) % 1.0
                                x = x1 + (x2 - x1) * s + nx_ * off
                                y = y1 + (y2 - y1) * s + ny_ * off
                                self.create_oval(x - r, y - r, x + r, y + r, fill=col, outline='#0b0f19',
                                                 tags='tok')
                for tr, (x, y) in self._vehicle_positions():                  # fleet playback
                    col = origin_color(self.inst, tr['origin'])
                    self.create_rectangle(x - 15, y - 8, x + 15, y + 8, fill=col, outline='white', tags='tok')
                    self.create_text(x, y, text=tr['vehicle'], fill='#0b0f19',
                                     font=('TkDefaultFont', 7, 'bold'), tags='tok')
                    lab = mix_label(tr.get('mix'), short=True) or f"{tr['persons']}p"
                    self.create_text(x, y - 15, text=lab, fill=col, font=('TkDefaultFont', 8, 'bold'), tags='tok')
                if self.tnow is not None:
                    self.create_text(self.winfo_width() - 10, 14, anchor='e', fill=C['warn'],
                                     text=f"t = {self.tnow:.1f} units", font=('TkDefaultFont', 10, 'bold'),
                                     tags='tok')
        except tk.TclError:
            return
        self.after(45, self._animate)


# ═══════════════════════════════════════════════════════════════════════════
# 8. PIPELINE BAR  (Figure 2.2 as a live strip)
# ═══════════════════════════════════════════════════════════════════════════
class PipelineBar(tk.Canvas):
    def __init__(self, master, **kw):
        super().__init__(master, bg=C['panel'], height=58, highlightthickness=0, **kw)
        self.state = {s: 'todo' for s in STAGES}
        self.times = {}
        self.bind('<Configure>', lambda e: self.draw())

    def reset(self):
        self.state = {s: 'todo' for s in STAGES}
        self.times = {}
        self.draw()

    def set_stage(self, s):
        if s not in self.state:
            return
        idx = STAGES.index(s)
        for k, st in enumerate(STAGES):
            if k < idx and self.state[st] != 'skip':
                self.state[st] = 'done'
        self.state[s] = 'run'
        self.draw()

    def finish(self):
        for s in STAGES:
            if self.state[s] == 'run':
                self.state[s] = 'done'
        self.draw()

    def draw(self):
        self.delete('all')
        W = max(400, self.winfo_width())
        n = len(STAGES)
        bw = (W - 20) / n
        for k, s in enumerate(STAGES):
            x0 = 10 + k * bw
            st = self.state[s]
            fill = {'todo': C['card'], 'run': '#5a4500', 'done': '#0d4a3d', 'skip': '#1a1f2b'}[st]
            out = {'todo': C['line'], 'run': C['warn'], 'done': C['ok'], 'skip': C['line']}[st]
            self.create_rectangle(x0 + 3, 6, x0 + bw - 10, 44, fill=fill, outline=out, width=2)
            self.create_text(x0 + (bw - 7) / 2, 19, text=s, fill=C['fg'], font=('TkDefaultFont', 9, 'bold'))
            sub = STAGE_SUB[k] + (f"  {self.times[s]:.2f}s" if s in self.times else "")
            self.create_text(x0 + (bw - 7) / 2, 34, text=sub, fill=C['muted'], font=('TkDefaultFont', 7))
            if k < n - 1:
                self.create_line(x0 + bw - 10, 25, x0 + bw + 3, 25, fill=C['muted'], arrow=tk.LAST)


# ═══════════════════════════════════════════════════════════════════════════
# 9. CODE X-RAY  (thesis pseudocode + live Python source with hit counts)
# ═══════════════════════════════════════════════════════════════════════════
class CodeXRay(ttk.Frame):
    def __init__(self, master, mono):
        super().__init__(master, style='Panel.TFrame')
        self.mono = mono
        hdr = ttk.Frame(self, style='Panel.TFrame')
        hdr.pack(fill='x')
        self.lbl_algo = ttk.Label(hdr, text="Code X-Ray", style='H2.TLabel')
        self.lbl_algo.pack(side='left', padx=6, pady=3)
        self.lbl_line = ttk.Label(hdr, text="", style='Muted.TLabel')
        self.lbl_line.pack(side='right', padx=6)
        self.nb = ttk.Notebook(self)
        self.nb.pack(fill='both', expand=True)
        self.txt_pseudo = self._mk_text(self.nb)
        self.nb.add(self.txt_pseudo.master, text="Thesis pseudocode (Annex VII / Ch. II)")
        src_frame = ttk.Frame(self.nb, style='Panel.TFrame')
        self.gutter = tk.Text(src_frame, width=9, bg='#10172a', fg=C['muted'], font=mono, bd=0,
                              highlightthickness=0, state='disabled', cursor='arrow')
        self.gutter.pack(side='left', fill='y')
        self.txt_src = tk.Text(src_frame, bg=C['card'], fg=C['fg'], font=mono, bd=0, wrap='none',
                               highlightthickness=0, insertbackground=C['fg'])
        sb = ttk.Scrollbar(src_frame, command=self._yview)
        self.txt_src.configure(yscrollcommand=lambda *a: (sb.set(*a), self.gutter.yview_moveto(a[0])))
        sb.pack(side='right', fill='y')
        self.txt_src.pack(side='left', fill='both', expand=True)
        self.nb.add(src_frame, text="Live Python source (line-by-line)")
        for t in (self.txt_pseudo, self.txt_src):
            t.tag_configure('cur', background='#5a4500', foreground='#fff3c4')
            t.tag_configure('seen', foreground='#b6f5df')
            t.tag_configure('eq', foreground=C['accent'])
            t.tag_configure('kw', foreground='#c792ea')
            t.tag_configure('cm', foreground='#6a7a99')
        self.gutter.tag_configure('hot', foreground=C['warn'])
        self.algo = None
        self.code = None
        self.hits = defaultdict(int)
        self.src_start = 0
        self.src_len = 0
        self.seen_pseudo = set()
        self._src_cache = {}

    def _yview(self, *a):
        self.txt_src.yview(*a)
        self.gutter.yview(*a)

    def _mk_text(self, parent):
        fr = ttk.Frame(parent, style='Panel.TFrame')
        t = tk.Text(fr, bg=C['card'], fg=C['fg'], font=self.mono, bd=0, wrap='word', highlightthickness=0,
                    spacing1=3, spacing3=3, padx=8)
        sb = ttk.Scrollbar(fr, command=t.yview)
        t.configure(yscrollcommand=sb.set)
        sb.pack(side='right', fill='y')
        t.pack(fill='both', expand=True)
        return t

    def show_pseudo(self, algo, pline):
        t = self.txt_pseudo
        if algo != self.algo:
            self.algo = algo
            self.seen_pseudo = set()
            t.configure(state='normal')
            t.delete('1.0', 'end')
            for k, line in enumerate(PSEUDO.get(algo, [])):
                t.insert('end', f"{k:>2} │ {line}\n", 'eq' if '(2.' in line or 'Eq' in line else ())
            t.configure(state='disabled')
            self.lbl_algo.configure(text={'DATA': 'Data & network G', 'ALG1': 'Algorithm I', 'PI': 'Model P_I^D',
                                          'ALG2': 'Algorithm II', 'ALG3': 'Algorithm III', 'PII': 'Model P_II^D',
                                          'ALG4': 'Algorithm IV (DJO)', 'POST': 'Post-optimal (2.20)'}.get(algo, algo))
        t.tag_remove('cur', '1.0', 'end')
        if self.seen_pseudo:
            pass
        ln = pline + 1
        t.tag_add('seen', f"{ln}.0", f"{ln}.end")
        t.tag_add('cur', f"{ln}.0", f"{ln}.end+1c")
        self.seen_pseudo.add(pline)
        t.see(f"{ln}.0")

    def show_source(self, frame):
        if frame is None:
            return
        code = frame.f_code
        lineno = frame.f_lineno
        if code is not self.code:
            self.code = code
            try:
                if code not in self._src_cache:
                    self._src_cache[code] = inspect.getsourcelines(code)
                lines, start = self._src_cache[code]
            except (OSError, TypeError):
                lines, start = ["# source not available (run the .py file directly)\n"], 1
            self.src_start, self.src_len = start, len(lines)
            for w in (self.txt_src, self.gutter):
                w.configure(state='normal')
                w.delete('1.0', 'end')
            for k, line in enumerate(lines):
                s = line.rstrip('\n')
                tag = 'cm' if s.strip().startswith('#') else ('kw' if s.strip().startswith(('def ', 'for ', 'while ', 'if ', 'yield', 'return')) else ())
                self.txt_src.insert('end', s + "\n", tag)
                h = self.hits.get((code, start + k), 0)
                self.gutter.insert('end', f"{start + k:>5} {self._hfmt(h)}\n")
            self.gutter.configure(state='disabled')
        rel = lineno - self.src_start + 1
        if 1 <= rel <= self.src_len:
            self.hits[(code, lineno)] += 1
            g = self.gutter
            g.configure(state='normal')
            g.delete(f"{rel}.0", f"{rel}.end")
            g.insert(f"{rel}.0", f"{lineno:>5} {self._hfmt(self.hits[(code, lineno)])}", 'hot')
            g.configure(state='disabled')
            self.txt_src.tag_remove('cur', '1.0', 'end')
            self.txt_src.tag_add('cur', f"{rel}.0", f"{rel}.end+1c")
            self.txt_src.see(f"{rel}.0")
            self.gutter.yview_moveto(self.txt_src.yview()[0])
        self.lbl_line.configure(text=f"{code.co_name}()  ·  line {lineno}")

    @staticmethod
    def _hfmt(h):
        return f"×{h}" if h < 1000 else f"×{h / 1000:.1f}k"

    def reset(self):
        self.hits.clear()
        self.algo = None
        self.code = None


# ═══════════════════════════════════════════════════════════════════════════
# 10. MODEL PANEL  (equation families, matrix A radiography, solver monitor)
# ═══════════════════════════════════════════════════════════════════════════
EQ_DESC = {
    '2.4': 'origin balance', '2.5': 'transit conservation', '2.6': 'origin capacity α',
    '2.7': 'transit capacity β', '2.8': 'arrival rate γ', '2.9': 'net capacity π',
    '2.11': 'global balance Δ', '2.12': 'sink condition', '2.13': 'activation M_j y_j',
    '2.22': 'coverage + μ', '2.23a': 'consolidation', '2.23b': 'W ≤ F', '2.24': 'capacity Cap_v',
    '2.25': 'VehOrig', '2.26': 'duration τ', '2.27': 'sequencing', '2.28': 'horizon',
    '2.29': 'packing', '2.30': 'vehicle activation', '2.31': 'continuity', '2.32': 'makespan',
    '2.33': 'active trip Q', '2.39': 'one origin / vehicle', '2.40': 'demand cover', '2.41': 'compatibility',
}


class ModelPanel(ttk.Frame):
    def __init__(self, master, mono):
        super().__init__(master, style='Panel.TFrame')
        top = ttk.Frame(self, style='Panel.TFrame')
        top.pack(fill='x')
        self.lbl = ttk.Label(top, text="No model yet", style='H2.TLabel')
        self.lbl.pack(side='left', padx=6, pady=3)
        self.pb = ttk.Progressbar(top, mode='indeterminate', length=140)
        self.pb.pack(side='right', padx=6)
        self.lbl_solver = ttk.Label(top, text="solver idle", style='Muted.TLabel')
        self.lbl_solver.pack(side='right', padx=6)
        pw = ttk.PanedWindow(self, orient='horizontal')
        pw.pack(fill='both', expand=True)
        left = ttk.Frame(pw, style='Panel.TFrame')
        self.tv = ttk.Treeview(left, columns=('desc', 'rows', 'nnz'), show='tree headings', height=9)
        self.tv.heading('#0', text='Eq.')
        self.tv.heading('desc', text='Family')
        self.tv.heading('rows', text='Rows')
        self.tv.heading('nnz', text='Non-zeros')
        self.tv.column('#0', width=62)
        self.tv.column('desc', width=150)
        self.tv.column('rows', width=60, anchor='e')
        self.tv.column('nnz', width=70, anchor='e')
        self.tv.pack(fill='both', expand=True)
        self.tvv = ttk.Treeview(left, columns=('type', 'n'), show='tree headings', height=6)
        self.tvv.heading('#0', text='Variables')
        self.tvv.heading('type', text='Type')
        self.tvv.heading('n', text='Count')
        self.tvv.column('#0', width=90)
        self.tvv.column('type', width=60)
        self.tvv.column('n', width=70, anchor='e')
        self.tvv.pack(fill='x')
        pw.add(left, weight=1)
        right = ttk.Frame(pw, style='Panel.TFrame')
        self.fig = new_figure(4.2, 3.2)
        self.ax = self.fig.add_subplot(111)
        style_axes(self.ax, "Constraint matrix A (radiography)")
        self.fig.subplots_adjust(left=0.13, right=0.97, top=0.9, bottom=0.12)
        self.canvas = FigureCanvasTkAgg(self.fig, master=right)
        self.canvas.get_tk_widget().pack(fill='both', expand=True)
        pw.add(right, weight=1)
        self.rec = None

    def set_recorder(self, rec):
        self.rec = rec
        self.refresh()

    def refresh(self):
        rec = self.rec
        if rec is None:
            return
        d = rec.dims()
        self.lbl.configure(text=f"{rec.name}:  {d['rows']} rows × {d['cols']} cols  ·  {d['binaries']} binary, "
                                f"{d['integers']} integer  ·  nnz {d['nnz']}")
        self.tv.delete(*self.tv.get_children())
        for fam, v in rec.families.items():
            self.tv.insert('', 'end', text=f"({fam})", values=(v.get('desc') or EQ_DESC.get(fam, ''), v['rows'], v['nnz']))
        self.tvv.delete(*self.tvv.get_children())
        for fam, v in rec.vfam.items():
            self.tvv.insert('', 'end', text=fam, values=({'B': 'binary', 'I': 'integer', 'C': 'continuous'}[v['type']], v['n']))

    def draw_sparsity(self, rec):
        self.rec = rec
        self.refresh()
        ax = self.ax
        ax.clear()
        style_axes(ax, f"Matrix A of {rec.name}: {rec.dims()['rows']}×{rec.dims()['cols']}")
        if not rec.row_cols:
            self.canvas.draw_idle()
            return
        fams = list(OrderedDict.fromkeys(f for _, _, f in rec.row_cols))
        cmap = {f: ORIGIN_PALETTE[k % len(ORIGIN_PALETTE)] for k, f in enumerate(fams)}
        xs, ys, cs = [], [], []
        total = sum(len(c) for _, c, _ in rec.row_cols)
        stride = max(1, total // 40000)
        cnt = 0
        for r, cols, fam in rec.row_cols:
            for c in cols:
                cnt += 1
                if cnt % stride == 0:
                    xs.append(c); ys.append(r); cs.append(cmap[fam])
        ms = 6 if len(xs) < 2000 else (2 if len(xs) < 15000 else 0.6)
        ax.scatter(xs, ys, s=ms, c=cs, marker='s', linewidths=0)
        ax.invert_yaxis()
        ax.set_xlabel("columns (variables)")
        ax.set_ylabel("rows (constraints)")
        handles = [Line2D([0], [0], marker='s', ls='', color=cmap[f], label=f"({f})") for f in fams[:12]]
        ax.legend(handles=handles, fontsize=6, ncol=2, loc='lower left', facecolor=C['card2'],
                  labelcolor=C['fg'], framealpha=0.8)
        self.canvas.draw_idle()

    def solver_start(self, label):
        self.lbl_solver.configure(text=f"⚙ solving {label} …")
        self.pb.start(12)

    def solver_tick(self, label, elapsed):
        self.lbl_solver.configure(text=f"⚙ {label}: {elapsed:.1f}s")

    def solver_stop(self, res):
        self.pb.stop()
        if res:
            self.lbl_solver.configure(text=f"{res['status']} · obj={res.get('obj') if res.get('obj') is None else round(res['obj'], 3)}"
                                           f" · {res['time']:.3f}s · nodes={res.get('nodes')} · iters={res.get('iterations')}")


class WatchPanel(ttk.Frame):
    def __init__(self, master):
        super().__init__(master, style='Panel.TFrame')
        ttk.Label(self, text="Live variables of the running generator frame (locals)", style='Muted.TLabel').pack(anchor='w', padx=4)
        self.tv = ttk.Treeview(self, columns=('val',), show='tree headings')
        self.tv.heading('#0', text='name')
        self.tv.heading('val', text='value')
        self.tv.column('#0', width=120)
        self.tv.column('val', width=420)
        self.tv.pack(fill='both', expand=True)

    def show(self, frame, step):
        self.tv.delete(*self.tv.get_children())
        self.tv.insert('', 'end', text='▸ step', values=(step.msg[:160],))
        for k, v in (step.data or {}).items():
            if isinstance(v, (int, float, str, bool)):
                self.tv.insert('', 'end', text=f"data.{k}", values=(str(v)[:160],))
        if frame is None:
            return
        for k, v in list(frame.f_locals.items())[:60]:
            if k.startswith('_') or k in ('inst', 'opts', 'rec', 'self'):
                continue
            if isinstance(v, (int, float, str, bool)) or v is None:
                s = repr(v)
            elif isinstance(v, (list, tuple, set, dict)):
                s = f"{type(v).__name__}[{len(v)}]"
                if len(v) <= 6:
                    try:
                        s += " " + repr(v)[:120]
                    except Exception:
                        pass
            elif isinstance(v, Route):
                s = f"Route r{v.rid}: {v.label()} f={v.f} h={v.h}"
            else:
                s = type(v).__name__
            self.tv.insert('', 'end', text=k, values=(s[:200],))


class LogPanel(ttk.Frame):
    def __init__(self, master, mono):
        super().__init__(master, style='Panel.TFrame')
        self.t = tk.Text(self, bg=C['card'], fg=C['fg'], font=mono, bd=0, highlightthickness=0, wrap='word')
        sb = ttk.Scrollbar(self, command=self.t.yview)
        self.t.configure(yscrollcommand=sb.set)
        sb.pack(side='right', fill='y')
        self.t.pack(fill='both', expand=True)
        for k, c in [('step', C['fg']), ('micro', C['muted']), ('error', C['err']), ('solve', C['warn']),
                     ('stage', C['accent']), ('ok', C['ok'])]:
            self.t.tag_configure(k, foreground=c)
        self.n = 0

    def add(self, text, tag='step'):
        self.t.insert('end', text + "\n", tag)
        self.n += 1
        if self.n > 4000:
            self.t.delete('1.0', '500.0')
            self.n -= 500
        self.t.see('end')

    def clear(self):
        self.t.delete('1.0', 'end')
        self.n = 0


# ═══════════════════════════════════════════════════════════════════════════
# 11. TRACE STORE (JSON) & MATPLOTLIB RENDERERS (images per stage)
# ═══════════════════════════════════════════════════════════════════════════
def base_dir():
    try:
        d = os.path.dirname(os.path.abspath(__file__))
    except NameError:
        d = os.getcwd()
    out = os.path.join(d, "EvacLab_runs")
    os.makedirs(out, exist_ok=True)
    return out


class TraceStore:
    def __init__(self):
        self.reset(None)

    def reset(self, meta):
        self.t0 = time.perf_counter()
        self.events = []
        self.meta = meta or {}
        self.stage_times = OrderedDict()
        self.results = {}
        self.images = []
        self.run_dir = None

    def add(self, step, src_line=None, func=None, compute_dt=0.0):
        self.events.append({
            'n': len(self.events) + 1, 't': round(time.perf_counter() - self.t0, 5),
            'stage': step.stage, 'algo': step.algo, 'pseudo_line': step.pline,
            'pseudo': (PSEUDO.get(step.algo, [''] * (step.pline + 1)) + [''])[step.pline]
            if step.pline < len(PSEUDO.get(step.algo, [])) else '',
            'source_line': src_line, 'function': func, 'kind': step.kind, 'msg': step.msg,
            'compute_s': round(compute_dt, 6), 'data': json_safe(step.data) if step.kind != 'micro' else None,
        })

    def add_solve(self, label, res):
        self.events.append({'n': len(self.events) + 1, 't': round(time.perf_counter() - self.t0, 5),
                            'stage': 'SOLVER', 'algo': 'MIP', 'kind': 'solve', 'msg': label,
                            'data': json_safe({k: v for k, v in res.items()
                                               if k in ('status', 'obj', 'bound', 'gap', 'time', 'nodes',
                                                        'iterations', 'rows', 'cols', 'binaries', 'integers', 'nnz',
                                                        'timeout')})})

    def ensure_dir(self):
        if not self.run_dir:
            ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            self.run_dir = os.path.join(base_dir(), f"run_{ts}")
            os.makedirs(self.run_dir, exist_ok=True)
        return self.run_dir

    def save(self, path=None):
        d = self.ensure_dir()
        path = path or os.path.join(d, "trace.json")
        payload = {'app': APP_TITLE, 'version': APP_VERSION,
                   'created': datetime.datetime.now().isoformat(timespec='seconds'),
                   'meta': json_safe(self.meta), 'stage_compute_seconds': json_safe(self.stage_times),
                   'n_events': len(self.events), 'events': self.events,
                   'results': json_safe(self.results), 'images': self.images}
        with open(path, 'w', encoding='utf-8') as fh:
            json.dump(payload, fh, indent=1, ensure_ascii=False)
        return path


def draw_network_mpl(ax, inst, flows=None, routes=None, active=None, title=None, trips=None, flows_mix=None):
    style_axes(ax, title)
    ax.grid(False)
    ax.set_xticks([]); ax.set_yticks([])
    P = {n: (v.x, 1 - v.y) for n, v in inst.nodes.items()}
    mx = max(flows.values()) if flows else 1
    for (i, j), d in inst.arcs.items():
        f = (flows or {}).get((i, j), 0)
        col = C['flow'] if f else C['arc']
        lw = 1.0 + 6 * f / mx if f else 1.0
        ax.annotate("", xy=P[j], xytext=P[i], arrowprops=dict(arrowstyle='-|>', color=col, lw=lw,
                                                               shrinkA=11, shrinkB=11, alpha=0.9))
        if f:
            xm, ym = (P[i][0] + P[j][0]) / 2, (P[i][1] + P[j][1]) / 2
            m = (flows_mix or {}).get((i, j))
            lab = mix_label(m, short=True) if m else f"{f}p"
            ax.text(xm, ym, lab, color='white', fontsize=6.5, ha='center', va='center',
                    bbox=dict(boxstyle='round,pad=0.15', fc='#5a1a40', ec='none'))
    if routes:
        seen = defaultdict(int)
        for r in routes:
            off = seen[r.seq] * 0.008
            seen[r.seq] += 1
            xs = [P[n][0] + off for n in r.seq]
            ys = [P[n][1] + off for n in r.seq]
            ax.plot(xs, ys, color=origin_color(inst, r.origin), lw=2, ls='--', alpha=0.85)
    for n, (x, y) in P.items():
        k = inst.nodes[n].kind
        on = active and n in active
        mk = {'A': 'o', 'R': 's', 'F': 'D'}[k]
        ax.scatter([x], [y], s=520 if on else 420, marker=mk, c=C['card2'] if not on else C[k],
                   edgecolors=C[k], linewidths=2.5, zorder=3)
        ax.text(x, y, n, color='white' if not on else '#0b0f19', fontsize=7, ha='center', va='center',
                zorder=4, fontweight='bold')
    ax.set_xlim(-0.03, 1.03); ax.set_ylim(-0.05, 1.05)


def draw_gantt(ax, inst, trips, title="Fleet schedule (Gantt)"):
    style_axes(ax, title)
    if not trips:
        ax.text(0.5, 0.5, "no trips", color=C['muted'], ha='center', transform=ax.transAxes)
        return
    vids = sorted({t['vehicle'] for t in trips}, key=natkey)
    Dh = inst.params['Delta_h']
    for t in trips:
        y = vids.index(t['vehicle'])
        col = origin_color(inst, t['origin'])
        dur = t['Tfin'] - t['Tini']
        ax.barh(y, dur * Dh, left=t['Tini'] * Dh, color=col, edgecolor='white', alpha=0.85,
                hatch='//' if t['consolidated'] else None, height=0.6)
        if t.get('tau_op') is not None and t.get('rho_ret', 1) == 0:
            ax.barh(y, t['tau_op'] * Dh, left=t['Tini'] * Dh, color='none', edgecolor=C['warn'], lw=2, height=0.6)
        lab = mix_label(t.get('mix'), short=True) or f"{t['persons']}p"
        ax.text((t['Tini'] + dur / 2) * Dh, y, f"k{t['k']}: {lab}", ha='center', va='center',
                fontsize=7, color='#0b0f19', fontweight='bold')
    ax.set_yticks(range(len(vids)))
    ax.set_yticklabels(vids, color=C['fg'])
    ax.set_xlabel("time (h)  ·  q×h = q families of size h  ·  hatched = consolidation  ·  "
                  "yellow frame = last trip without return (ρ_v=0)")


def save_figure(fig, path):
    FigureCanvasAgg(fig)
    fig.savefig(path, dpi=130, facecolor=fig.get_facecolor())
    return path


# ═══════════════════════════════════════════════════════════════════════════
# 12. ADVANCED TEST CONFIGURATION DIALOG
# ═══════════════════════════════════════════════════════════════════════════
GEN_FIELDS = [
    ('rows', 'Lattice rows', int, 'Number of rows of the reticular network (origins per column).'),
    ('cols', 'Lattice columns', int, 'Columns: 0 = origins N_A, last = shelters N_F, interior = N_R.'),
    ('density', 'Arc density', float, 'Probability scale for diagonal/vertical arcs (0–1).'),
    ('H_max', 'Max family size |H|', int, 'H = {1, …, H_max}.'),
    ('fam_max', 'Max families per (h,i)', int, 'f0(h,i) ~ U{1..fam_max}.'),
    ('zero_prob', 'P[f0(h,i)=0]', float, 'Probability that a (h,i) pair has no demand (Alg I discards it).'),
    ('shelter_slack', 'Shelter slack Σπ/P0', float, '≥1 keeps P_I^D feasible; close to 1 = tight (harder).'),
    ('transit_ratio', 'Transit cap β/P0', float, '<1 makes transit nodes binding.'),
    ('fixed_scale', 'Fixed-cost scale K_j', float, 'Scales conditioning costs K_j (fixed-charge hardness).'),
    ('cell_km', 'Cell size (km)', float, 'Lattice spacing before detour factor κ.'),
    ('n_vehicles', 'Fleet size |V|', int, 'Heterogeneous fleet: BUS 45p, MINI 20p, TRK 30p (cyclic).'),
    ('multi_prob', 'Multi-compatibility prob.', float, '0 ⇒ (H4) exclusive authorization; >0 breaks (H4).'),
    ('seed', 'Random seed', int, 'Reproducibility seed.'),
]
PARAM_FIELDS = [
    ('kappa', 'Detour factor κ', float, 'd(i,j) = κ·d_ij  (§2.1.1).'),
    ('Ckm', 'C^km (P_II^D)', float, 'Cost per km of the fleet.'),
    ('tserv_h', 't^serv (h/person)', float, 'Service time per person (Eq. 2.18).'),
    ('Delta_h', 'Δ (h per unit)', float, 'Time discretisation (Eq. 2.19).'),
    ('horizon_h', 'Horizon (h)', float, 'T_max = horizon/Δ units.'),
    ('w_ms', 'w_ms', float, 'Makespan weight (Eq. 2.21).'),
    ('eps', 'ε', float, 'Penalty per active trip.'),
    ('Kmax', 'K_max (0 = auto)', int, 'Trips per vehicle; auto = ⌈P/ΣCap⌉ + K^hol.'),
    ('K_hol', 'K^hol', int, 'Slack of Alg IV step 3.a.'),
    ('djo_exact', 'DJO exact (k_o = K_max)', bool, 'Theorem 2.1(i) exactness; off = adaptive k_o.'),
]


class ConfigDialog(tk.Toplevel):
    def __init__(self, app):
        super().__init__(app)
        self.app = app
        self.title("Advanced Test Configuration")
        self.configure(bg=C['panel'])
        self.geometry("640x620")
        self.transient(app)
        nb = ttk.Notebook(self)
        nb.pack(fill='both', expand=True, padx=8, pady=8)
        self.vars = {}
        for title, fields, src in [("Instance generator (lattice)", GEN_FIELDS, app.cfg_gen),
                                   ("Model parameters (Ch. II)", PARAM_FIELDS, app.cfg_params)]:
            fr = ttk.Frame(nb, style='Panel.TFrame')
            nb.add(fr, text=title)
            for r, (key, lab, typ, tip) in enumerate(fields):
                l = ttk.Label(fr, text=lab, style='Panel.TLabel')
                l.grid(row=r, column=0, sticky='w', padx=8, pady=3)
                ToolTip(l, tip)
                if typ is bool:
                    v = tk.BooleanVar(value=bool(src.get(key)))
                    ttk.Checkbutton(fr, variable=v).grid(row=r, column=1, sticky='w')
                else:
                    v = tk.StringVar(value=str(src.get(key)))
                    ttk.Entry(fr, textvariable=v, width=14).grid(row=r, column=1, sticky='w')
                ttk.Label(fr, text=tip, style='Muted.TLabel', wraplength=330).grid(row=r, column=2, sticky='w', padx=6)
                self.vars[(id(src), key)] = (v, typ, src)
        fr = ttk.Frame(nb, style='Panel.TFrame')
        nb.add(fr, text="Solver & visualization")
        so = app.cfg_solver
        rows = [('backend', 'MIP backend', ['SCIP', 'CBC']), ('time_limit', 'Time limit per MIP (s)', None),
                ('threads', 'Threads (SCIP)', None), ('pii_mode', 'P_II^D mode', ['DJO', 'Monolithic', 'Both']),
                ('micro_rows', 'Record row-level micro steps', bool), ('force_master', 'Force DJO master problem', bool),
                ('autosave', 'Auto-save JSON + PNG per run', bool)]
        for r, (key, lab, kind) in enumerate(rows):
            ttk.Label(fr, text=lab, style='Panel.TLabel').grid(row=r, column=0, sticky='w', padx=8, pady=4)
            if kind is bool:
                v = tk.BooleanVar(value=bool(so.get(key)))
                ttk.Checkbutton(fr, variable=v).grid(row=r, column=1, sticky='w')
                typ = bool
            elif isinstance(kind, list):
                v = tk.StringVar(value=str(so.get(key)))
                ttk.Combobox(fr, textvariable=v, values=kind, state='readonly', width=14).grid(row=r, column=1, sticky='w')
                typ = str
            else:
                v = tk.StringVar(value=str(so.get(key)))
                ttk.Entry(fr, textvariable=v, width=14).grid(row=r, column=1, sticky='w')
                typ = float if key == 'time_limit' else int
            self.vars[(id(so), key)] = (v, typ, so)
        bar = ttk.Frame(self, style='Panel.TFrame')
        bar.pack(fill='x', padx=8, pady=6)
        ttk.Button(bar, text="Apply & regenerate lattice", style='Accent.TButton',
                   command=lambda: self.apply(True)).pack(side='left', padx=3)
        ttk.Button(bar, text="Apply (keep instance)", command=lambda: self.apply(False)).pack(side='left', padx=3)
        ttk.Button(bar, text="Defaults", command=self.defaults).pack(side='left', padx=3)
        ttk.Button(bar, text="Save config…", command=self.save).pack(side='left', padx=3)
        ttk.Button(bar, text="Load config…", command=self.load).pack(side='left', padx=3)
        ttk.Button(bar, text="Close", command=self.destroy).pack(side='right', padx=3)

    def _collect(self):
        for (_, key), (v, typ, src) in self.vars.items():
            try:
                src[key] = typ(v.get()) if typ is not bool else bool(v.get())
            except ValueError:
                messagebox.showerror("Invalid value", f"{key}: '{v.get()}' is not {typ.__name__}", parent=self)
                return False
        return True

    def apply(self, regen):
        if not self._collect():
            return
        if regen:
            self.app.load_instance(make_lattice_instance(self.app.cfg_gen, self.app.cfg_params))
        elif self.app.inst is not None:
            self.app.inst.params.update(self.app.cfg_params)
            self.app.log.add("Model parameters updated on the current instance", 'stage')

    def defaults(self):
        for (_, key), (v, typ, src) in self.vars.items():
            dv = DEFAULT_GEN.get(key, DEFAULT_PARAMS.get(key, self.app.DEFAULT_SOLVER.get(key)))
            if src is self.app.cfg_gen:
                dv = DEFAULT_GEN.get(key)
            elif src is self.app.cfg_params:
                dv = DEFAULT_PARAMS.get(key)
            else:
                dv = self.app.DEFAULT_SOLVER.get(key)
            v.set(dv if typ is bool else str(dv))

    def save(self):
        if not self._collect():
            return
        p = filedialog.asksaveasfilename(parent=self, defaultextension='.json', initialdir=base_dir(),
                                         filetypes=[('JSON', '*.json')])
        if p:
            with open(p, 'w', encoding='utf-8') as fh:
                json.dump({'generator': self.app.cfg_gen, 'params': self.app.cfg_params,
                           'solver': self.app.cfg_solver}, fh, indent=2)

    def load(self):
        p = filedialog.askopenfilename(parent=self, initialdir=base_dir(), filetypes=[('JSON', '*.json')])
        if p:
            with open(p, encoding='utf-8') as fh:
                d = json.load(fh)
            self.app.cfg_gen.update(d.get('generator', {}))
            self.app.cfg_params.update(d.get('params', {}))
            self.app.cfg_solver.update(d.get('solver', {}))
            self.destroy()
            ConfigDialog(self.app)


# ═══════════════════════════════════════════════════════════════════════════
# 13. COMPLEXITY LAB — NP-hardness made visible, effort thresholds
# ═══════════════════════════════════════════════════════════════════════════
SWEEPS = OrderedDict([
    ('Lattice side n  (n × (n+1))', 'side'),
    ('Lattice columns (rows fixed)', 'cols'),
    ('Family sizes |H|', 'H'),
    ('Fleet size |V|', 'V'),
    ('Max trips K_max', 'K'),
    ('Bin-packing items n  (⊂ P_II^D)', 'bin'),
])
TARGETS = ['P_I^D', 'P_II^D monolithic', 'P_II^D DJO', 'P_II^D mono vs DJO']
SURF_PARAMS = OrderedDict([
    ('Shelter slack Σπ/P0', ('gen', 'shelter_slack')),
    ('Fixed-cost scale K_j', ('gen', 'fixed_scale')),
    ('Transit cap β/P0', ('gen', 'transit_ratio')),
    ('Arc density', ('gen', 'density')),
    ('Fleet capacity factor', ('cap', None)),
    ('Makespan weight w_ms', ('par', 'w_ms')),
])


def fit_growth(ns, ts):
    """Least squares in log space: exponential ln t = a + b n, polynomial ln t = a + b ln n."""
    ns, ts = np.asarray(ns, float), np.asarray(ts, float)
    m = (ts > 0) & np.isfinite(ts)
    ns, ts = ns[m], ts[m]
    out = {}
    if len(ns) < 3 or len(set(ns)) < 3:
        return out
    y = np.log(ts)
    for kind, X in (('exp', ns), ('poly', np.log(ns))):
        A = np.vstack([np.ones_like(X), X]).T
        coef, *_ = np.linalg.lstsq(A, y, rcond=None)
        yhat = A @ coef
        ss = np.sum((y - yhat) ** 2)
        st = np.sum((y - y.mean()) ** 2) or 1e-12
        k = len(y)
        out[kind] = {'a': float(coef[0]), 'b': float(coef[1]), 'R2': float(1 - ss / st),
                     'AIC': float(k * np.log(ss / k + 1e-12) + 4)}
    return out


def logistic_fit(ns, ys):
    """1-D logistic regression P(timeout | n) by Newton iterations; returns (b0, b1, n50)."""
    x = np.asarray(ns, float); y = np.asarray(ys, float)
    if y.min() == y.max():
        return None
    xm, xs = x.mean(), x.std() or 1
    z = (x - xm) / xs
    b = np.zeros(2)
    for _ in range(50):
        p = 1 / (1 + np.exp(-(b[0] + b[1] * z)))
        Wd = p * (1 - p) + 1e-9
        X = np.vstack([np.ones_like(z), z]).T
        H = X.T @ (X * Wd[:, None]) + 1e-6 * np.eye(2)
        g = X.T @ (y - p)
        b = b + np.linalg.solve(H, g)
    b1 = b[1] / xs
    b0 = b[0] - b[1] * xm / xs
    n50 = -b0 / b1 if abs(b1) > 1e-12 else None
    return b0, b1, n50


class ScrollFrame(ttk.Frame):
    """Vertically scrollable container (canvas + inner frame) with mouse-wheel support
    (Windows/macOS <MouseWheel>, Linux <Button-4/5>)."""

    def __init__(self, master, width=330):
        super().__init__(master, style='Panel.TFrame')
        self.canvas = tk.Canvas(self, bg=C['panel'], highlightthickness=0, width=width)
        self.vsb = ttk.Scrollbar(self, orient='vertical', command=self.canvas.yview)
        self.canvas.configure(yscrollcommand=self.vsb.set)
        self.vsb.pack(side='right', fill='y')
        self.canvas.pack(side='left', fill='both', expand=True)
        self.inner = ttk.Frame(self.canvas, style='Panel.TFrame')
        self._win = self.canvas.create_window((0, 0), window=self.inner, anchor='nw')
        self.inner.bind('<Configure>', lambda e: self.canvas.configure(scrollregion=self.canvas.bbox('all')))
        self.canvas.bind('<Configure>', lambda e: self.canvas.itemconfigure(self._win, width=e.width))
        for w in (self.canvas, self.inner):
            w.bind('<Enter>', self._bind_wheel)
            w.bind('<Leave>', self._unbind_wheel)

    def _bind_wheel(self, _=None):
        self.canvas.bind_all('<MouseWheel>', self._on_wheel)
        self.canvas.bind_all('<Button-4>', lambda e: self.canvas.yview_scroll(-3, 'units'))
        self.canvas.bind_all('<Button-5>', lambda e: self.canvas.yview_scroll(3, 'units'))

    def _unbind_wheel(self, _=None):
        self.canvas.unbind_all('<MouseWheel>')
        self.canvas.unbind_all('<Button-4>')
        self.canvas.unbind_all('<Button-5>')

    def _on_wheel(self, e):
        step = -1 * int(e.delta / 120) if abs(e.delta) >= 120 else (-1 if e.delta > 0 else 1)
        self.canvas.yview_scroll(step * 3, 'units')


class ComplexityLab(ttk.Frame):
    def __init__(self, master, app):
        super().__init__(master, style='Panel.TFrame')
        self.app = app
        self.q = queue.Queue()
        self.stop_flag = threading.Event()
        self.worker = None
        self.records = []
        self.surface = None
        self.thm_rows = []
        self.exp_meta = {}
        pw = ttk.PanedWindow(self, orient='horizontal')
        pw.pack(fill='both', expand=True)
        left = ScrollFrame(pw)                       # scrollable: all buttons reachable on small screens
        pw.add(left, weight=0)
        right = ttk.Frame(pw, style='Panel.TFrame')
        pw.add(right, weight=1)
        self._build_controls(left.inner)
        self.nb = ttk.Notebook(right)
        self.nb.pack(fill='both', expand=True)
        self.fig = new_figure(11, 7)
        self.canvas = self._add_fig_tab(self.fig, "Scaling & thresholds (live)")
        self.fig2 = new_figure(11, 7)
        self.canvas2 = self._add_fig_tab(self.fig2, "Sensitivity surface")
        self.fig3 = new_figure(11, 7)
        self.canvas3 = self._add_fig_tab(self.fig3, "Theorem 2.1 / Prop. 2.1")
        fr = ttk.Frame(self.nb, style='Panel.TFrame')
        self.nb.add(fr, text="Findings (text)")
        self.txt = tk.Text(fr, bg=C['card'], fg=C['fg'], font=app.mono, bd=0, wrap='word')
        self.txt.pack(fill='both', expand=True)
        self._draw_empty()
        self.after(150, self._poll)

    def _add_fig_tab(self, fig, title):
        fr = ttk.Frame(self.nb, style='Panel.TFrame')
        self.nb.add(fr, text=title)
        cv = FigureCanvasTkAgg(fig, master=fr)
        tb = NavigationToolbar2Tk(cv, fr, pack_toolbar=False)
        tb.update()
        tb.pack(side='bottom', fill='x')
        cv.get_tk_widget().pack(fill='both', expand=True)
        return cv

    def _build_controls(self, f):
        ttk.Label(f, text="Computational effort experiments", style='H2.TLabel').pack(anchor='w', padx=8, pady=(8, 2))
        ttk.Label(f, text="Sweep a size parameter, solve repeatedly, fit growth laws and locate the effort "
                          "threshold n* where solve time crosses the budget.", style='Muted.TLabel',
                  wraplength=300).pack(anchor='w', padx=8)
        g = ttk.Frame(f, style='Panel.TFrame')
        g.pack(fill='x', padx=8, pady=6)
        self.v_target = tk.StringVar(value=TARGETS[0])
        self.v_sweep = tk.StringVar(value=list(SWEEPS)[0])
        self.v_from, self.v_to, self.v_step = tk.StringVar(value='2'), tk.StringVar(value='6'), tk.StringVar(value='1')
        self.v_reps = tk.StringVar(value='3')
        self.v_tl = tk.StringVar(value='20')
        self.v_budget = tk.StringVar(value='5')
        self.v_lp = tk.BooleanVar(value=True)
        rows = [("Target problem", ttk.Combobox(g, textvariable=self.v_target, values=TARGETS, state='readonly', width=24)),
                ("Sweep variable", ttk.Combobox(g, textvariable=self.v_sweep, values=list(SWEEPS), state='readonly', width=24)),
                ("From", ttk.Entry(g, textvariable=self.v_from, width=8)),
                ("To", ttk.Entry(g, textvariable=self.v_to, width=8)),
                ("Step", ttk.Entry(g, textvariable=self.v_step, width=8)),
                ("Replicates / point", ttk.Entry(g, textvariable=self.v_reps, width=8)),
                ("Time limit per MIP (s)", ttk.Entry(g, textvariable=self.v_tl, width=8)),
                ("Effort budget B (s)", ttk.Entry(g, textvariable=self.v_budget, width=8)),
                ("Integrality gap (solve LP too)", ttk.Checkbutton(g, variable=self.v_lp))]
        for r, (lab, w) in enumerate(rows):
            ttk.Label(g, text=lab, style='Panel.TLabel').grid(row=r, column=0, sticky='w', pady=2)
            w.grid(row=r, column=1, sticky='w', pady=2)
        b = ttk.Frame(f, style='Panel.TFrame')
        b.pack(fill='x', padx=8, pady=4)
        ttk.Button(b, text="▶ Run scaling sweep", style='Accent.TButton', command=self.run_sweep).pack(fill='x', pady=2)
        ttk.Separator(f).pack(fill='x', padx=8, pady=6)
        ttk.Label(f, text="Sensitivity surface (2-D)", style='H2.TLabel').pack(anchor='w', padx=8)
        g2 = ttk.Frame(f, style='Panel.TFrame')
        g2.pack(fill='x', padx=8)
        self.v_surf = tk.StringVar(value=list(SURF_PARAMS)[0])
        self.v_surf_vals = tk.StringVar(value='1.02, 1.1, 1.3, 1.6, 2.0')
        ttk.Label(g2, text="Y parameter", style='Panel.TLabel').grid(row=0, column=0, sticky='w')
        ttk.Combobox(g2, textvariable=self.v_surf, values=list(SURF_PARAMS), state='readonly', width=24).grid(row=0, column=1)
        ttk.Label(g2, text="Y values", style='Panel.TLabel').grid(row=1, column=0, sticky='w')
        ttk.Entry(g2, textvariable=self.v_surf_vals, width=26).grid(row=1, column=1)
        ttk.Button(f, text="▦ Run sensitivity surface", command=self.run_surface).pack(fill='x', padx=8, pady=4)
        ttk.Separator(f).pack(fill='x', padx=8, pady=6)
        ttk.Label(f, text="Validation tests", style='H2.TLabel').pack(anchor='w', padx=8)
        self.v_thm_n = tk.StringVar(value='6')
        g3 = ttk.Frame(f, style='Panel.TFrame')
        g3.pack(fill='x', padx=8)
        ttk.Label(g3, text="Random instances", style='Panel.TLabel').grid(row=0, column=0, sticky='w')
        ttk.Entry(g3, textvariable=self.v_thm_n, width=8).grid(row=0, column=1, sticky='w')
        ttk.Button(f, text="✓ Verify Theorem 2.1 & Prop. 2.1", command=self.run_theorem).pack(fill='x', padx=8, pady=2)
        ttk.Button(f, text="⬚ Bin-packing reduction sweep", command=self.preset_binpacking).pack(fill='x', padx=8, pady=2)
        ttk.Separator(f).pack(fill='x', padx=8, pady=6)
        bb = ttk.Frame(f, style='Panel.TFrame')
        bb.pack(fill='x', padx=8)
        ttk.Button(bb, text="■ Stop", command=self.stop).pack(side='left', expand=True, fill='x', padx=1)
        ttk.Button(bb, text="💾 Save JSON + PNG", command=self.save).pack(side='left', expand=True, fill='x', padx=1)
        self.pb = ttk.Progressbar(f, mode='determinate')
        self.pb.pack(fill='x', padx=8, pady=6)
        self.lbl = ttk.Label(f, text="idle", style='Muted.TLabel', wraplength=300)
        self.lbl.pack(anchor='w', padx=8)

    # ── instance factory for an experiment point ─────────────────────────
    def make_point(self, sweep, n, rep, base_gen, base_par, extra=None):
        g = dict(base_gen, seed=1000 * int(n) + rep + 17)
        p = dict(base_par)
        if sweep == 'side':
            g.update(rows=int(n), cols=int(n) + 1)
        elif sweep == 'cols':
            g.update(cols=int(n))
        elif sweep == 'H':
            g.update(H_max=int(n))
        elif sweep == 'V':
            g.update(n_vehicles=int(n))
        elif sweep == 'K':
            p.update(Kmax=int(n))
        if sweep == 'bin':
            inst = make_binpacking_instance(int(n), 20, seed=rep + 1)
        else:
            if extra:
                kind, key, val = extra
                if kind == 'gen':
                    g[key] = val
                elif kind == 'par':
                    p[key] = val
            inst = make_lattice_instance(g, p)
            if extra and extra[0] == 'cap':
                for v in inst.fleet:
                    v.cap = max(1, int(round(v.cap * extra[2])))
        return inst

    def solve_point(self, inst, target, tl, lp, backend):
        rec = {'P0': inst.P0, '|E|': len(inst.arcs), '|N|': len(inst.nodes)}
        opts = {'backend': backend, 'time_limit': tl, 'threads': 1, 'record': False, 'micro_rows': False}
        t0 = time.perf_counter()
        if inst.routes_override is not None:
            Omega = list(inst.routes_override)
            rec['alg_time'] = 0.0
            I = None
        else:
            I = run_fast(gen_alg1(inst))
            rec['|I|'] = len(I)
            ta = time.perf_counter() - t0
            pi = run_fast(gen_PI(inst, I, opts))
            rec['PI'] = {k: pi.get(k) for k in ('status', 'time', 'nodes', 'iterations', 'obj', 'bound', 'timeout')}
            rec['PI_dims'] = pi.get('dims')
            if lp and target == 'P_I^D':
                lpres = run_fast(gen_PI(inst, I, dict(opts, relax=True)))
                rec['PI_lp'] = lpres.get('obj')
            if not pi['ok']:
                rec['fail'] = 'P_I^D ' + pi['status']
                return rec
            t1 = time.perf_counter()
            Omega = run_fast(gen_alg2(inst, I, pi['X']))
            run_fast(gen_alg3(inst, I, pi['X']))
            rec['alg_time'] = ta + (time.perf_counter() - t1)
        rec['|Ω|'] = len(Omega)
        if target == 'P_I^D':
            return rec
        Kmax = auto_Kmax(inst, Omega, inst.fleet)
        rec['K'] = Kmax
        o2 = dict(opts, Kmax=Kmax)
        if target in ('P_II^D monolithic', 'P_II^D mono vs DJO'):
            m = run_fast(gen_PII(inst, Omega, inst.fleet, Kmax, inst.NA, o2, 'mono'))
            rec['MONO'] = {k: m.get(k) for k in ('status', 'time', 'nodes', 'iterations', 'obj', 'bound', 'timeout')}
            rec['MONO_dims'] = m.get('dims')
            if lp:
                ml = run_fast(gen_PII(inst, Omega, inst.fleet, Kmax, inst.NA, dict(o2, relax=True), 'lp'))
                rec['MONO_lp'] = ml.get('obj')
        if target in ('P_II^D DJO', 'P_II^D mono vs DJO'):
            d = run_fast(gen_DJO(inst, Omega, o2))
            rec['DJO'] = {'status': d.get('status'), 'time': d.get('time'), 'nodes': d.get('nodes'),
                          'obj': d.get('obj'), 'timeout': any(s.get('timeout') for s in d.get('subs', {}).values()),
                          'N_djo': d.get('N_djo'), 'N_mono': d.get('N_mono')}
            rec['DJO_dims'] = d.get('dims')
        if inst.meta.get('sizes'):
            rec['bins_ffd'] = ffd_bins(inst.meta['sizes'], inst.meta['C'])
            rec['bins_lb'] = math.ceil(sum(inst.meta['sizes']) / inst.meta['C'])
        return rec

    # ── runners ─────────────────────────────────────────────────────────
    def _parse(self):
        try:
            a, b, s = float(self.v_from.get()), float(self.v_to.get()), float(self.v_step.get())
            ns = list(np.arange(a, b + 1e-9, s))
            ns = [int(x) if abs(x - round(x)) < 1e-9 else x for x in ns]
            return ns, int(self.v_reps.get()), float(self.v_tl.get()), float(self.v_budget.get())
        except ValueError:
            messagebox.showerror("Invalid input", "From/To/Step/Replicates/Time must be numbers")
            return None

    def _start(self, fn, *args):
        if self.worker and self.worker.is_alive():
            messagebox.showinfo("Busy", "An experiment is already running")
            return
        self.stop_flag.clear()
        self.worker = threading.Thread(target=fn, args=args, daemon=True)
        self.worker.start()

    def run_sweep(self):
        pr = self._parse()
        if not pr:
            return
        ns, reps, tl, budget = pr
        sweep, target = SWEEPS[self.v_sweep.get()], self.v_target.get()
        if sweep in ('V', 'K', 'bin') and target == 'P_I^D':
            target = 'P_II^D monolithic'
            self.v_target.set(target)
        self.records = []
        self.exp_meta = {'type': 'sweep', 'sweep': self.v_sweep.get(), 'target': target, 'values': ns,
                         'replicates': reps, 'time_limit': tl, 'budget': budget,
                         'backend': self.app.cfg_solver['backend'], 'generator': dict(self.app.cfg_gen),
                         'params': dict(self.app.cfg_params), 'started': datetime.datetime.now().isoformat()}
        self.pb.configure(maximum=len(ns) * reps, value=0)
        self._start(self._sweep_worker, sweep, target, ns, reps, tl, self.v_lp.get(),
                    dict(self.app.cfg_gen), dict(self.app.cfg_params), self.app.cfg_solver['backend'])

    def _sweep_worker(self, sweep, target, ns, reps, tl, lp, g, p, backend):
        for n in ns:
            for rep in range(reps):
                if self.stop_flag.is_set():
                    self.q.put(('done', None))
                    return
                self.q.put(('status', f"n = {n}, replicate {rep + 1}/{reps} …"))
                try:
                    inst = self.make_point(sweep, n, rep, g, p)
                    rec = self.solve_point(inst, target, tl, lp, backend)
                except Exception as e:
                    rec = {'fail': f"{type(e).__name__}: {e}"}
                rec.update({'n': n, 'rep': rep, 'target': target})
                self.q.put(('rec', rec))
        self.q.put(('done', None))

    def run_surface(self):
        pr = self._parse()
        if not pr:
            return
        ns, reps, tl, budget = pr
        try:
            ys = [float(t) for t in self.v_surf_vals.get().replace(';', ',').split(',') if t.strip()]
        except ValueError:
            messagebox.showerror("Invalid input", "Y values must be a comma separated list of numbers")
            return
        kind, key = SURF_PARAMS[self.v_surf.get()]
        sweep, target = SWEEPS[self.v_sweep.get()], self.v_target.get()
        self.surface = {'x_name': self.v_sweep.get(), 'y_name': self.v_surf.get(), 'xs': ns, 'ys': ys,
                        'target': target, 'cells': {}}
        self.exp_meta = {'type': 'surface', 'target': target, 'x': self.v_sweep.get(), 'y': self.v_surf.get(),
                         'xs': ns, 'ys': ys, 'replicates': reps, 'time_limit': tl}
        self.pb.configure(maximum=len(ns) * len(ys) * reps, value=0)
        self.nb.select(1)
        self._start(self._surface_worker, sweep, target, ns, ys, kind, key, reps, tl,
                    dict(self.app.cfg_gen), dict(self.app.cfg_params), self.app.cfg_solver['backend'])

    def _surface_worker(self, sweep, target, ns, ys, kind, key, reps, tl, g, p, backend):
        for yv in ys:
            for n in ns:
                for rep in range(reps):
                    if self.stop_flag.is_set():
                        self.q.put(('done', None)); return
                    self.q.put(('status', f"surface: n={n}, y={yv}, rep {rep + 1}"))
                    try:
                        inst = self.make_point(sweep, n, rep, g, p, (kind, key, yv))
                        rec = self.solve_point(inst, target, tl, False, backend)
                    except Exception as e:
                        rec = {'fail': str(e)}
                    rec.update({'n': n, 'y': yv, 'rep': rep})
                    self.q.put(('cell', rec))
        self.q.put(('done', None))

    def run_theorem(self):
        try:
            N = int(self.v_thm_n.get())
        except ValueError:
            return
        self.thm_rows = []
        self.exp_meta = {'type': 'theorem', 'instances': N}
        self.pb.configure(maximum=2 * N, value=0)
        self.nb.select(2)
        self._start(self._thm_worker, N, dict(self.app.cfg_gen), dict(self.app.cfg_params),
                    self.app.cfg_solver['backend'], float(self.v_tl.get()))

    def _thm_worker(self, N, g, p, backend, tl):
        for mode, mp in (('H4', 0.0), ('multi', 0.6)):
            for s in range(N):
                if self.stop_flag.is_set():
                    self.q.put(('done', None)); return
                gg = dict(g, seed=500 + s, multi_prob=mp, rows=3, cols=4, n_vehicles=4, fam_max=4)
                pp = dict(p, djo_exact=True, Kmax=0)
                self.q.put(('status', f"Theorem check: {mode} instance {s + 1}/{N}"))
                try:
                    inst = make_lattice_instance(gg, pp)
                    opts = {'backend': backend, 'time_limit': tl, 'record': False, 'micro_rows': False}
                    I = run_fast(gen_alg1(inst))
                    pi = run_fast(gen_PI(inst, I, opts))
                    if not pi['ok']:
                        raise RuntimeError(f"P_I^D {pi['status']}")
                    Om = run_fast(gen_alg2(inst, I, pi['X']))
                    K = auto_Kmax(inst, Om, inst.fleet)
                    o2 = dict(opts, Kmax=K, djo_exact=True)
                    m = run_fast(gen_PII(inst, Om, inst.fleet, K, inst.NA, o2, 'mono'))
                    d = run_fast(gen_DJO(inst, Om, dict(o2, force_master=(mode == 'multi'))))
                    row = {'mode': mode, 'seed': 500 + s, 'H4': inst.h4_holds(), 'Z_mono': m.get('obj'),
                           'Z_djo': d.get('obj'), 't_mono': m.get('time'), 't_djo': d.get('time'),
                           'N_mono': d.get('N_mono'), 'N_djo': d.get('N_djo'), 'mono_status': m.get('status'),
                           'djo_status': d.get('status')}
                except Exception as e:
                    row = {'mode': mode, 'seed': 500 + s, 'fail': str(e)}
                self.q.put(('thm', row))
        self.q.put(('done', None))

    def preset_binpacking(self):
        self.v_target.set('P_II^D monolithic')
        self.v_sweep.set('Bin-packing items n  (⊂ P_II^D)')
        self.v_from.set('6'); self.v_to.set('16'); self.v_step.set('2'); self.v_reps.set('3')
        self.run_sweep()

    def stop(self):
        self.stop_flag.set()
        self.lbl.configure(text="stopping after current solve …")

    # ── queue polling & live drawing ────────────────────────────────────
    def _poll(self):
        dirty = None
        try:
            while True:
                kind, payload = self.q.get_nowait()
                if kind == 'status':
                    self.lbl.configure(text=payload)
                elif kind == 'rec':
                    self.records.append(payload)
                    self.pb.step(1)
                    dirty = 'sweep'
                elif kind == 'cell':
                    key = (payload['n'], payload['y'])
                    self.surface['cells'].setdefault(f"{key}", []).append(payload)
                    self.pb.step(1)
                    dirty = 'surf'
                elif kind == 'thm':
                    self.thm_rows.append(payload)
                    self.pb.step(1)
                    dirty = 'thm'
                elif kind == 'done':
                    self.lbl.configure(text="experiment finished ✓")
                    self.app.log.add("Complexity Lab: experiment finished", 'ok')
                    if self.app.cfg_solver.get('autosave'):
                        self.save(silent=True)
        except queue.Empty:
            pass
        if dirty == 'sweep':
            self.draw_sweep()
        elif dirty == 'surf':
            self.draw_surface()
        elif dirty == 'thm':
            self.draw_theorem()
        self.after(250, self._poll)

    def _draw_empty(self):
        self.fig.clf()
        ax = self.fig.add_subplot(111)
        style_axes(ax, "Run a sweep to watch the growth of computational effort in real time")
        ax.text(0.5, 0.5, "P (Algorithms I–III: polynomial)  vs  NP-hard (P_I^D fixed-charge flow,\n"
                          "P_II^D with an embedded bin-packing)\n\nthresholds n* · growth fits · timeout logistic",
                ha='center', va='center', color=C['muted'], transform=ax.transAxes, fontsize=11)
        self.canvas.draw_idle()

    def _series(self, key):
        """(n, time, nodes, timeout, binaries, rows, gap) of target key in records."""
        S = []
        for r in self.records:
            d = r.get(key)
            if not d or d.get('time') is None:
                continue
            dims = r.get(key + '_dims') or {}
            lpk = r.get(key + '_lp')
            gap = None
            if lpk is not None and d.get('obj'):
                gap = abs(d['obj'] - lpk) / max(1e-9, abs(d['obj']))
            S.append((r['n'], d['time'], d.get('nodes') or 0, bool(d.get('timeout')),
                      dims.get('binaries', 0), dims.get('rows', 0), gap, r.get('alg_time')))
        return S

    def target_keys(self):
        t = self.exp_meta.get('target', '')
        return {'P_I^D': ['PI'], 'P_II^D monolithic': ['MONO'], 'P_II^D DJO': ['DJO'],
                'P_II^D mono vs DJO': ['MONO', 'DJO']}.get(t, ['PI'])

    def draw_sweep(self):
        fig = self.fig
        fig.clf()
        axs = fig.subplots(2, 3)
        fig.subplots_adjust(left=0.06, right=0.98, top=0.93, bottom=0.08, wspace=0.28, hspace=0.38)
        budget = self.exp_meta.get('budget', 5)
        tl = self.exp_meta.get('time_limit', 20)
        xname = self.exp_meta.get('sweep', 'n')
        cols = {'PI': C['accent'], 'MONO': C['flow'], 'DJO': C['ok']}
        names = {'PI': 'P_I^D', 'MONO': 'P_II^D monolithic', 'DJO': 'P_II^D DJO'}
        findings = [f"EXPERIMENT · target = {self.exp_meta.get('target')} · sweep = {xname}",
                    f"budget B = {budget}s · time limit = {tl}s · backend = {self.exp_meta.get('backend')}", ""]
        ax_t, ax_n, ax_s, ax_to, ax_g, ax_r = axs.flat
        for a, ttl in [(ax_t, "(a) Solve time vs size  —  exp/poly fits, threshold n*"),
                       (ax_n, "(b) Branch-and-bound nodes"), (ax_s, "(c) Model size vs polynomial algorithms"),
                       (ax_to, "(d) P[timeout] — logistic fit, n₅₀"), (ax_g, "(e) Integrality gap (LP vs MIP)"),
                       (ax_r, "(f) Growth ratio t(n_{k+1}) / t(n_k)")]:
            style_axes(a, ttl)
        for key in self.target_keys():
            S = self._series(key)
            if not S:
                continue
            col = cols[key]
            n_ = np.array([s[0] for s in S], float)
            t_ = np.array([s[1] for s in S], float)
            nd = np.array([max(1, s[2]) for s in S], float)
            to = np.array([s[3] for s in S], bool)
            ax_t.scatter(n_[~to], t_[~to], s=18, color=col, alpha=0.7, label=f"{names[key]} solved")
            if to.any():
                ax_t.scatter(n_[to], t_[to], s=40, marker='x', color=C['err'], label="time-limit hit")
            un = sorted(set(n_))
            med = np.array([np.median(t_[n_ == u]) for u in un])
            ax_t.plot(un, med, color=col, lw=1.8)
            fits = fit_growth(n_[~to], t_[~to])
            xx = np.linspace(min(un), max(un) + (max(un) - min(un)) * 0.6 + 1, 60)
            findings.append(f"── {names[key]} ──")
            nstar = None
            if 'exp' in fits:
                fe, fp = fits['exp'], fits['poly']
                ax_t.plot(xx, np.exp(fe['a'] + fe['b'] * xx), '--', color=col, lw=1,
                          label=f"exp: e^({fe['b']:.2f}n), R²={fe['R2']:.2f}")
                ax_t.plot(xx, np.exp(fp['a'] + fp['b'] * np.log(xx)), ':', color=col, lw=1.2,
                          label=f"poly: n^{fp['b']:.2f}, R²={fp['R2']:.2f}")
                regime = 'EXPONENTIAL' if fe['AIC'] < fp['AIC'] else 'POLYNOMIAL'
                if fe['b'] > 0:
                    nstar = (math.log(budget) - fe['a']) / fe['b']
                    ax_t.axvline(nstar, color=col, ls='-.', lw=1)
                    ax_t.text(nstar, budget, f" n*≈{nstar:.1f}", color=col, fontsize=8, va='bottom')
                findings += [f"exponential fit : ln t = {fe['a']:.3f} + {fe['b']:.3f}·n   R² = {fe['R2']:.3f}  AIC = {fe['AIC']:.1f}",
                             f"polynomial fit  : t ∝ n^{fp['b']:.3f}               R² = {fp['R2']:.3f}  AIC = {fp['AIC']:.1f}",
                             f"best growth law (AIC): {regime}  ·  doubling every Δn ≈ "
                             f"{(math.log(2) / fe['b']) if fe['b'] > 0 else float('inf'):.2f}",
                             f"effort threshold  n* (t = {budget}s) ≈ {nstar:.2f}" if nstar else "effort threshold: not reached"]
            ax_n.scatter(n_, nd, s=16, color=col, alpha=0.7)
            ax_n.plot(un, [np.median(nd[n_ == u]) for u in un], color=col, lw=1.6, label=names[key])
            fn = fit_growth(n_, nd)
            if 'exp' in fn:
                findings.append(f"B&B nodes grow as e^({fn['exp']['b']:.3f}·n)  (R²={fn['exp']['R2']:.2f})")
            bins = [s[4] for s in S]
            rows = [s[5] for s in S]
            ax_s.plot(n_, bins, 'o', color=col, ms=3, label=f"binaries {names[key]}")
            ax_s.plot(n_, rows, 's', color=col, ms=3, alpha=0.4, label=f"rows {names[key]}")
            if any(s[7] for s in S):
                ax2 = getattr(self, '_ax_s2', None)
                ax2 = ax_s.twinx()
                ax2.plot(n_, [1000 * (s[7] or 0) for s in S], '^', color=C['warn'], ms=4, label="Alg I–III (ms)")
                ax2.tick_params(colors=C['warn'], labelsize=7)
                ax2.set_ylabel("Alg I–III time (ms)", color=C['warn'])
                fa = fit_growth(n_, [max(1e-6, s[7] or 0) for s in S])
                if 'poly' in fa:
                    findings.append(f"Algorithms I–III time ∝ n^{fa['poly']['b']:.2f}  (R²={fa['poly']['R2']:.2f}) — polynomial, class P")
            fr = [np.mean(to[n_ == u]) for u in un]
            ax_to.plot(un, fr, 'o-', color=col, label=names[key])
            lg = logistic_fit(n_, to.astype(float))
            if lg and lg[2] is not None:
                xs = np.linspace(min(un), max(un), 80)
                ax_to.plot(xs, 1 / (1 + np.exp(-(lg[0] + lg[1] * xs))), '--', color=col)
                ax_to.axvline(lg[2], color=col, ls=':')
                findings.append(f"logistic timeout threshold n₅₀ ≈ {lg[2]:.2f}  (50% of instances exceed {tl}s)")
            gaps = [(s[0], s[6]) for s in S if s[6] is not None]
            if gaps:
                ax_g.plot([g[0] for g in gaps], [100 * g[1] for g in gaps], 'o', color=col, ms=4, label=names[key])
                findings.append(f"mean integrality gap = {100 * np.mean([g[1] for g in gaps]):.2f}% (LP relaxation is weak ⇒ branching)")
            if len(un) >= 2:
                ratios = [med[k + 1] / med[k] for k in range(len(med) - 1) if med[k] > 0]
                ax_r.plot(un[1:len(ratios) + 1], ratios, 'o-', color=col, label=names[key])
            findings.append("")
        ax_t.axhline(budget, color=C['warn'], ls='--', lw=1)
        ax_t.text(ax_t.get_xlim()[0], budget, f" budget B={budget}s", color=C['warn'], fontsize=8, va='bottom')
        for a in (ax_t, ax_n):
            a.set_yscale('log')
        ax_s.set_yscale('log')
        ax_r.axhline(1, color=C['muted'], ls=':')
        ax_to.set_ylim(-0.05, 1.05)
        for a in (ax_t, ax_n, ax_s, ax_to, ax_g, ax_r):
            a.set_xlabel(xname, fontsize=8)
            h, l = a.get_legend_handles_labels()
            if h:
                a.legend(fontsize=6, facecolor=C['card2'], labelcolor=C['fg'], framealpha=0.85, loc='best')
        ax_t.set_ylabel("seconds")
        ax_g.set_ylabel("% gap")
        bins_rows = [(r['n'], r.get('bins_lb'), r.get('bins_ffd'), (r.get('MONO') or {}).get('obj')) for r in self.records if r.get('bins_lb')]
        if bins_rows:
            findings.append("── Bin packing ⊂ P_II^D: optimum (ε·ΣQ) vs FFD vs ⌈Σs/C⌉ ──")
            for n, lb, ffd, z in bins_rows:
                findings.append(f"n={n}: MIP bins = {z if z is None else round(z)}   FFD = {ffd}   LB = {lb}")
        fig.suptitle(f"Computational effort · {self.exp_meta.get('target')} · {len(self.records)} runs",
                     color=C['fg'], fontsize=11, x=0.02, ha='left')
        self.canvas.draw_idle()
        self.txt.delete('1.0', 'end')
        self.txt.insert('end', "\n".join(findings))
        self.exp_meta['findings'] = findings

    def draw_surface(self):
        S = self.surface
        fig = self.fig2
        fig.clf()
        ax = fig.add_subplot(121)
        ax2 = fig.add_subplot(122)
        fig.subplots_adjust(left=0.08, right=0.97, top=0.9, bottom=0.12, wspace=0.3)
        style_axes(ax, f"log10 median solve time  ·  {S['target']}")
        style_axes(ax2, "Effort profile per Y value")
        key = {'P_I^D': 'PI', 'P_II^D monolithic': 'MONO', 'P_II^D DJO': 'DJO', 'P_II^D mono vs DJO': 'MONO'}[S['target']]
        Z = np.full((len(S['ys']), len(S['xs'])), np.nan)
        for i, yv in enumerate(S['ys']):
            for j, xv in enumerate(S['xs']):
                cell = S['cells'].get(f"{(xv, yv)}", [])
                ts = [c[key]['time'] for c in cell if c.get(key) and c[key].get('time') is not None]
                if ts:
                    Z[i, j] = np.log10(max(1e-4, np.median(ts)))
        im = ax.imshow(Z, aspect='auto', origin='lower', cmap='magma')
        ax.set_xticks(range(len(S['xs'])))
        ax.set_xticklabels([str(x) for x in S['xs']])
        ax.set_yticks(range(len(S['ys'])))
        ax.set_yticklabels([str(y) for y in S['ys']])
        ax.set_xlabel(S['x_name'])
        ax.set_ylabel(S['y_name'])
        for i in range(Z.shape[0]):
            for j in range(Z.shape[1]):
                if not np.isnan(Z[i, j]):
                    ax.text(j, i, f"{10 ** Z[i, j]:.2g}s", ha='center', va='center', fontsize=7,
                            color='white' if Z[i, j] < np.nanmax(Z) - 0.5 else 'black')
        cb = fig.colorbar(im, ax=ax)
        cb.ax.tick_params(colors=C['muted'], labelsize=7)
        for i, yv in enumerate(S['ys']):
            ax2.plot(S['xs'], [10 ** z if not np.isnan(z) else np.nan for z in Z[i]], 'o-',
                     color=ORIGIN_PALETTE[i % len(ORIGIN_PALETTE)], label=f"{S['y_name']} = {yv}")
        ax2.set_yscale('log')
        ax2.set_xlabel(S['x_name'])
        ax2.set_ylabel("median seconds")
        ax2.legend(fontsize=7, facecolor=C['card2'], labelcolor=C['fg'])
        self.canvas2.draw_idle()

    def draw_theorem(self):
        fig = self.fig3
        fig.clf()
        ax1, ax2 = fig.subplots(1, 2)
        fig.subplots_adjust(left=0.07, right=0.97, top=0.88, bottom=0.12, wspace=0.28)
        style_axes(ax1, "Z_mono vs Z_DJO  (H4: equality · multi: Z_mono ≤ Z_DJO)")
        style_axes(ax2, "Binary variables: |V||Ω||K|  vs  N_DJO = Σ|V_o||Ω_o||K_o|")
        rows = [r for r in self.thm_rows if 'fail' not in r and r['Z_mono'] is not None and r['Z_djo'] is not None]
        lines = ["THEOREM 2.1 / PROPOSITION 2.1 — numerical verification", ""]
        for mode, mk, col in (('H4', 'o', C['ok']), ('multi', 's', C['warn'])):
            R = [r for r in rows if r['mode'] == mode]
            if not R:
                continue
            ax1.scatter([r['Z_mono'] for r in R], [r['Z_djo'] for r in R], marker=mk, color=col, s=40,
                        label=f"{'(H4) exclusive' if mode == 'H4' else 'multi-compatible (no H4)'}")
            for r in R:
                eq = abs(r['Z_mono'] - r['Z_djo']) <= 1e-6 * max(1, abs(r['Z_mono'])) + 1e-3
                le = r['Z_mono'] <= r['Z_djo'] + 1e-6
                verdict = ("Thm 2.1(i) equality ✓" if eq else "✗ (check time limit)") if mode == 'H4' \
                    else ("Prop 2.1 Z_mono ≤ Z_DJO ✓" + (" (strict)" if not eq else "") if le else "✗")
                lines.append(f"[{mode:5}] seed {r['seed']}: Z_mono={r['Z_mono']:.3f}  Z_DJO={r['Z_djo']:.3f}  "
                             f"N {r['N_mono']}→{r['N_djo']} (↓{100 * (1 - r['N_djo'] / r['N_mono']):.1f}%)  {verdict}")
        for r in self.thm_rows:
            if 'fail' in r or r.get('Z_mono') is None or r.get('Z_djo') is None:
                lines.append(f"[{r['mode']:5}] seed {r['seed']}: skipped — {r.get('fail') or r.get('mono_status')}")
        if rows:
            lo = min(min(r['Z_mono'], r['Z_djo']) for r in rows)
            hi = max(max(r['Z_mono'], r['Z_djo']) for r in rows)
            ax1.plot([lo, hi], [lo, hi], color=C['muted'], ls='--', label='Z_DJO = Z_mono')
            idx = np.arange(len(rows))
            ax2.bar(idx - 0.2, [r['N_mono'] for r in rows], 0.4, color=C['flow'], label='monolithic')
            ax2.bar(idx + 0.2, [r['N_djo'] for r in rows], 0.4, color=C['ok'], label='DJO')
            ax2.set_xticks(idx)
            ax2.set_xticklabels([f"{r['mode']}\n{r['seed']}" for r in rows], fontsize=6)
        ax1.set_xlabel("Z monolithic"); ax1.set_ylabel("Z DJO")
        for a in (ax1, ax2):
            a.legend(fontsize=7, facecolor=C['card2'], labelcolor=C['fg'])
        self.canvas3.draw_idle()
        self.txt.delete('1.0', 'end')
        self.txt.insert('end', "\n".join(lines))
        self.exp_meta['findings'] = lines

    def save(self, silent=False):
        ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        d = os.path.join(base_dir(), f"exp_{ts}")
        os.makedirs(d, exist_ok=True)
        payload = {'meta': json_safe(self.exp_meta), 'records': json_safe(self.records),
                   'surface': json_safe(self.surface), 'theorem': json_safe(self.thm_rows)}
        with open(os.path.join(d, 'experiment.json'), 'w', encoding='utf-8') as fh:
            json.dump(payload, fh, indent=1, ensure_ascii=False)
        save_figure(self.fig, os.path.join(d, 'scaling_thresholds.png'))
        if self.surface:
            save_figure(self.fig2, os.path.join(d, 'sensitivity_surface.png'))
        if self.thm_rows:
            save_figure(self.fig3, os.path.join(d, 'theorem_2_1.png'))
        self.app.log.add(f"Experiment saved to {d}", 'ok')
        if not silent:
            messagebox.showinfo("Saved", f"Experiment JSON and figures saved in:\n{d}")


# ═══════════════════════════════════════════════════════════════════════════
# 14. MAIN APPLICATION
# ═══════════════════════════════════════════════════════════════════════════
class EvacLab(tk.Tk):
    DEFAULT_SOLVER = {'backend': 'SCIP', 'time_limit': 60.0, 'threads': 1, 'pii_mode': 'Both',
                      'micro_rows': True, 'force_master': False, 'autosave': True}

    def __init__(self):
        super().__init__()
        self.title(f"{APP_TITLE}  v{APP_VERSION}")
        self.geometry("1580x940")
        self.minsize(1180, 720)
        self.configure(bg=C['bg'])
        self.mono = pick_font(['Consolas', 'Cascadia Mono', 'DejaVu Sans Mono', 'Courier New'], 9)
        self.ui = pick_font(['Segoe UI', 'Helvetica', 'DejaVu Sans'], 9)
        self.cfg_gen = dict(DEFAULT_GEN)
        self.cfg_params = dict(DEFAULT_PARAMS)
        self.cfg_solver = dict(self.DEFAULT_SOLVER)
        self.inst = None
        self.gen = None
        self.state = 'idle'
        self.pending = None
        self.solve_thread = None
        self.solve_result = None
        self.solve_label = ''
        self.solve_t0 = 0
        self.cur_stage = None
        self.n_steps = 0
        self.compute = defaultdict(float)
        self.trace = TraceStore()
        self.results = None
        self.last_ui = 0.0
        self._style()
        self._menu()
        self._toolbar()
        self._statusbar()          # packed before the expanding notebook so it is always visible
        self._body()
        self._keys()
        self.load_instance(PRESETS["Lattice 4×5 (default)"]())
        self.protocol("WM_DELETE_WINDOW", self.on_close)
        if sys.platform.startswith('win'):
            try:
                self.wm_state('zoomed')   # start maximised on Windows (self.state is the engine state)
            except tk.TclError:
                pass

    # ── styling ─────────────────────────────────────────────────────────
    def _style(self):
        s = ttk.Style(self)
        try:
            s.theme_use('clam')
        except tk.TclError:
            pass
        s.configure('.', background=C['panel'], foreground=C['fg'], fieldbackground=C['card'],
                    font=self.ui, bordercolor=C['line'], lightcolor=C['panel'], darkcolor=C['panel'])
        s.configure('Panel.TFrame', background=C['panel'])
        s.configure('Bg.TFrame', background=C['bg'])
        s.configure('Panel.TLabel', background=C['panel'], foreground=C['fg'])
        s.configure('Muted.TLabel', background=C['panel'], foreground=C['muted'])
        s.configure('H1.TLabel', background=C['bg'], foreground=C['fg'], font=(self.ui[0], 13, 'bold'))
        s.configure('H2.TLabel', background=C['panel'], foreground=C['accent'], font=(self.ui[0], 10, 'bold'))
        s.configure('Status.TLabel', background=C['card'], foreground=C['muted'])
        s.configure('TButton', background=C['card2'], foreground=C['fg'], padding=(9, 4), borderwidth=1)
        s.map('TButton', background=[('active', C['hl']), ('disabled', C['card'])],
              foreground=[('disabled', C['muted'])])
        s.configure('Accent.TButton', background='#0b6e8a', foreground='white')
        s.map('Accent.TButton', background=[('active', '#1491b5')])
        s.configure('TNotebook', background=C['bg'], borderwidth=0)
        s.configure('TNotebook.Tab', background=C['card'], foreground=C['muted'], padding=(12, 5))
        s.map('TNotebook.Tab', background=[('selected', C['card2'])], foreground=[('selected', C['accent'])])
        s.configure('Treeview', background=C['card'], fieldbackground=C['card'], foreground=C['fg'],
                    rowheight=20, font=self.ui)
        s.configure('Treeview.Heading', background=C['card2'], foreground=C['accent'])
        s.map('Treeview', background=[('selected', C['hl'])])
        s.configure('TCombobox', fieldbackground=C['card'], background=C['card2'], foreground=C['fg'],
                    arrowcolor=C['fg'])
        s.map('TCombobox', fieldbackground=[('readonly', C['card']), ('disabled', C['card'])],
              foreground=[('readonly', C['fg'])], background=[('readonly', C['card2'])],
              selectbackground=[('readonly', C['card'])], selectforeground=[('readonly', C['accent'])])
        s.configure('TEntry', fieldbackground=C['card'], foreground=C['fg'], insertcolor=C['fg'])
        s.configure('TCheckbutton', background=C['panel'], foreground=C['fg'])
        s.configure('Horizontal.TScale', background=C['panel'], troughcolor=C['card'])
        s.configure('TProgressbar', background=C['accent'], troughcolor=C['card'])
        s.configure('TPanedwindow', background=C['bg'])
        self.option_add('*TCombobox*Listbox.background', C['card'])
        self.option_add('*TCombobox*Listbox.foreground', C['fg'])

    def _menu(self):
        m = tk.Menu(self)
        fm = tk.Menu(m, tearoff=0)
        for name in PRESETS:
            fm.add_command(label=f"Preset: {name}", command=lambda n=name: self.load_instance(PRESETS[n]()))
        fm.add_separator()
        fm.add_command(label="Save instance (JSON)…", command=self.save_instance)
        fm.add_command(label="Load instance (JSON)…", command=self.load_instance_json)
        fm.add_command(label="Save trace (JSON)", command=self.save_trace, accelerator="Ctrl+S")
        fm.add_command(label="Save all images (PNG)", command=self.save_images)
        fm.add_command(label="Open output folder", command=self.open_folder)
        fm.add_separator()
        fm.add_command(label="Exit", command=self.on_close)
        m.add_cascade(label="File", menu=fm)
        rm = tk.Menu(m, tearoff=0)
        rm.add_command(label="Run full pipeline", command=self.run_pipeline, accelerator="F5")
        rm.add_command(label="Pause / Resume", command=self.toggle_pause, accelerator="Space")
        rm.add_command(label="Single step", command=self.step_once, accelerator="→")
        rm.add_command(label="Stop", command=self.stop, accelerator="Esc")
        rm.add_command(label="Play flow x^F animation", command=self.play_flow)
        rm.add_command(label="Play fleet animation", command=self.play_fleet)
        m.add_cascade(label="Run", menu=rm)
        tm = tk.Menu(m, tearoff=0)
        tm.add_command(label="Advanced test configuration…", command=lambda: ConfigDialog(self), accelerator="Ctrl+K")
        tm.add_command(label="Verify Theorem 2.1 / Prop. 2.1", command=lambda: (self.nb.select(2), self.lab.run_theorem()))
        tm.add_command(label="Bin-packing reduction sweep", command=lambda: (self.nb.select(2), self.lab.preset_binpacking()))
        m.add_cascade(label="Tools", menu=tm)
        hm = tk.Menu(m, tearoff=0)
        hm.add_command(label="How to read the X-ray", command=self.show_help)
        hm.add_command(label="About", command=lambda: messagebox.showinfo(
            "About", f"{APP_TITLE}\nv{APP_VERSION}\nDeterministic metamodel of Chapter II:\n"
                     "Alg I–IV, P_I^D (2.3–2.15), P_II^D (2.18–2.34), DJO (2.38–2.41)."))
        m.add_cascade(label="Help", menu=hm)
        self.config(menu=m)

    def _toolbar(self):
        tb = ttk.Frame(self, style='Bg.TFrame')
        tb.pack(fill='x', padx=8, pady=(6, 2))
        ttk.Label(tb, text="EvacLab", style='H1.TLabel').pack(side='left', padx=(0, 10))
        self.v_preset = tk.StringVar(value="Lattice 4×5 (default)")
        cb = ttk.Combobox(tb, textvariable=self.v_preset, values=list(PRESETS), state='readonly', width=30)
        cb.pack(side='left')
        cb.bind('<<ComboboxSelected>>', lambda e: self.load_instance(PRESETS[self.v_preset.get()]()))
        ToolTip(cb, "Thesis examples, reticular lattices, georeferenced Havana and the bin-packing reduction")
        b = ttk.Button(tb, text="⟳ New lattice", command=self.new_lattice)
        b.pack(side='left', padx=3)
        ToolTip(b, "Regenerate a random reticular instance with the next seed")
        ttk.Button(tb, text="⚙ Advanced config", command=lambda: ConfigDialog(self)).pack(side='left', padx=3)
        ttk.Separator(tb, orient='vertical').pack(side='left', fill='y', padx=6)
        self.btn_run = ttk.Button(tb, text="▶ Run pipeline", style='Accent.TButton', command=self.run_pipeline)
        self.btn_run.pack(side='left', padx=2)
        self.btn_pause = ttk.Button(tb, text="⏸ Pause", command=self.toggle_pause)
        self.btn_pause.pack(side='left', padx=2)
        ttk.Button(tb, text="⏭ Step", command=self.step_once).pack(side='left', padx=2)
        ttk.Button(tb, text="⏹ Stop", command=self.stop).pack(side='left', padx=2)
        tb = ttk.Frame(self, style='Bg.TFrame')                       # second toolbar row
        tb.pack(fill='x', padx=8, pady=(0, 2))
        self.toolbar2 = tb
        ttk.Label(tb, text="Delay (ms/step)", style='H1.TLabel', font=self.ui).pack(side='left')
        self.v_delay = tk.IntVar(value=220)
        sc = ttk.Scale(tb, from_=0, to=1200, variable=self.v_delay, length=150,
                       command=lambda v: self.lbl_delay.configure(text=f"{int(float(v))} ms" if int(float(v)) else "turbo"))
        sc.pack(side='left', padx=4)
        self.lbl_delay = ttk.Label(tb, text="220 ms", style='H1.TLabel', font=self.ui, width=7)
        self.lbl_delay.pack(side='left')
        self.v_micro = tk.BooleanVar(value=False)
        c = ttk.Checkbutton(tb, text="micro-steps", variable=self.v_micro)
        c.pack(side='left', padx=4)
        ToolTip(c, "Show every row added to A, every DFS visit and every residual update")
        ttk.Label(tb, text="P_II^D:", style='H1.TLabel', font=self.ui).pack(side='left', padx=(8, 2))
        self.v_mode = tk.StringVar(value=self.cfg_solver['pii_mode'])
        ttk.Combobox(tb, textvariable=self.v_mode, values=['DJO', 'Monolithic', 'Both'], state='readonly',
                     width=11).pack(side='left')
        ttk.Button(tb, text="🚐 Play fleet", command=self.play_fleet).pack(side='right', padx=2)
        ttk.Button(tb, text="💾 JSON", command=self.save_trace).pack(side='right', padx=2)

    def _body(self):
        self.nb = ttk.Notebook(self)
        self.nb.pack(fill='both', expand=True, padx=8, pady=4)
        # ① Live X-ray
        live = ttk.Frame(self.nb, style='Bg.TFrame')
        self.nb.add(live, text="①  Live X-Ray")
        self.pipe = PipelineBar(live)
        self.pipe.pack(fill='x')
        pw = ttk.PanedWindow(live, orient='horizontal')
        pw.pack(fill='both', expand=True)
        left = ttk.Frame(pw, style='Panel.TFrame')
        pw.add(left, weight=3)
        self.lbl_inst = ttk.Label(left, text="", style='H2.TLabel')
        self.lbl_inst.pack(anchor='w', padx=6, pady=2)
        self.net = NetworkCanvas(left, self)
        self.net.pack(fill='both', expand=True)
        self.lbl_step = tk.Label(left, text="Ready.", bg=C['card'], fg=C['warn'], anchor='w',
                                 font=(self.ui[0], 10, 'bold'), padx=8, pady=5)
        self.lbl_step.pack(fill='x')
        tl = ttk.Frame(left, style='Panel.TFrame')
        tl.pack(fill='x')
        ttk.Label(tl, text="Fleet time t:", style='Panel.TLabel').pack(side='left', padx=6)
        self.v_t = tk.DoubleVar(value=0)
        self.sc_t = ttk.Scale(tl, from_=0, to=100, variable=self.v_t, command=self._on_time)
        self.sc_t.pack(side='left', fill='x', expand=True, padx=6)
        self.v_tokens = tk.BooleanVar(value=True)
        ttk.Checkbutton(tl, text="animate families", variable=self.v_tokens,
                        command=lambda: setattr(self.net, 'tokens_on', self.v_tokens.get())).pack(side='right', padx=6)
        self.v_ledger = tk.BooleanVar(value=True)
        cbl = ttk.Checkbutton(tl, text="ledger", variable=self.v_ledger,
                              command=lambda: (setattr(self.net, 'show_ledger', self.v_ledger.get()),
                                               self.net.redraw()))
        cbl.pack(side='right', padx=6)
        ToolTip(cbl, "Live accounting: families still waiting at each origin (per size h) and lodged/π at each shelter")
        bpf = ttk.Button(tl, text="▶ Play flow x^F", command=self.play_flow)
        bpf.pack(side='right', padx=6)
        ToolTip(bpf, "Animate the optimal flow route by route: families leave the origins and fill the shelters")
        self.v_mixlab = tk.BooleanVar(value=True)
        cbm = ttk.Checkbutton(tl, text="q×h labels", variable=self.v_mixlab,
                              command=lambda: (setattr(self.net, 'show_mix', self.v_mixlab.get()),
                                               self.net.refresh_dynamic()))
        cbm.pack(side='right', padx=6)
        ToolTip(cbm, "Show the multicommodity composition on each arc: q×h = q families of size h (persons = Σ q·h)")
        right = ttk.PanedWindow(pw, orient='vertical')
        pw.add(right, weight=2)
        self.xray = CodeXRay(right, self.mono)
        right.add(self.xray, weight=3)
        nb2 = ttk.Notebook(right)
        right.add(nb2, weight=2)
        self.model = ModelPanel(nb2, self.mono)
        nb2.add(self.model, text="Model & matrix A")
        self.watch = WatchPanel(nb2)
        nb2.add(self.watch, text="Watch (locals)")
        self.log = LogPanel(nb2, self.mono)
        nb2.add(self.log, text="Event log")
        # ② Analytics
        ana = ttk.Frame(self.nb, style='Panel.TFrame')
        self.nb.add(ana, text="②  Results & Analytics")
        bar = ttk.Frame(ana, style='Panel.TFrame')
        bar.pack(fill='x')
        ttk.Button(bar, text="⟳ Refresh", command=self.refresh_analytics).pack(side='left', padx=4, pady=4)
        ttk.Button(bar, text="💾 Save all PNG", command=self.save_images).pack(side='left', padx=4)
        self.lbl_kpi = ttk.Label(bar, text="", style='H2.TLabel')
        self.lbl_kpi.pack(side='left', padx=12)
        self.ana_nb = ttk.Notebook(ana)
        self.ana_nb.pack(fill='both', expand=True)
        self.ana = OrderedDict()
        for key, title in [('flow', 'Flow plan x^F'), ('routes', 'Family routes Ω'), ('gantt', 'Fleet Gantt'),
                           ('cost', 'Cost breakdown'), ('dims', 'Model dimensions'), ('effort', 'Stage effort')]:
            fr = ttk.Frame(self.ana_nb, style='Panel.TFrame')
            self.ana_nb.add(fr, text=title)
            fig = new_figure(11, 6.5)
            cv = FigureCanvasTkAgg(fig, master=fr)
            tbx = NavigationToolbar2Tk(cv, fr, pack_toolbar=False)
            tbx.update()
            tbx.pack(side='bottom', fill='x')
            cv.get_tk_widget().pack(fill='both', expand=True)
            self.ana[key] = (fig, cv)
        # ③ Complexity lab
        self.lab = ComplexityLab(self.nb, self)
        self.nb.add(self.lab, text="③  Complexity Lab (NP-hardness)")
        # ④ Data
        data = ttk.Frame(self.nb, style='Panel.TFrame')
        self.nb.add(data, text="④  Data & Trace (JSON)")
        bar = ttk.Frame(data, style='Panel.TFrame')
        bar.pack(fill='x')
        ttk.Label(bar, text="Filter:", style='Panel.TLabel').pack(side='left', padx=4)
        self.v_filter = tk.StringVar()
        e = ttk.Entry(bar, textvariable=self.v_filter, width=30)
        e.pack(side='left')
        e.bind('<Return>', lambda ev: self.refresh_data())
        self.v_hide_micro = tk.BooleanVar(value=True)
        ttk.Checkbutton(bar, text="hide micro", variable=self.v_hide_micro, command=self.refresh_data).pack(side='left', padx=6)
        ttk.Button(bar, text="⟳ Refresh", command=self.refresh_data).pack(side='left', padx=4)
        ttk.Button(bar, text="💾 Save trace JSON", command=self.save_trace).pack(side='left', padx=4)
        ttk.Button(bar, text="📂 Open folder", command=self.open_folder).pack(side='left', padx=4)
        pwd = ttk.PanedWindow(data, orient='horizontal')
        pwd.pack(fill='both', expand=True)
        self.tv_ev = ttk.Treeview(pwd, columns=('t', 'stage', 'algo', 'pl', 'src', 'kind', 'msg'), show='headings')
        for c, w, t in [('t', 70, 't (s)'), ('stage', 70, 'stage'), ('algo', 55, 'algo'), ('pl', 40, 'line'),
                        ('src', 50, 'src'), ('kind', 55, 'kind'), ('msg', 520, 'message')]:
            self.tv_ev.heading(c, text=t)
            self.tv_ev.column(c, width=w, anchor='w')
        self.tv_ev.bind('<<TreeviewSelect>>', self._on_event_select)
        pwd.add(self.tv_ev, weight=3)
        self.txt_json = tk.Text(pwd, bg=C['card'], fg=C['fg'], font=self.mono, bd=0, wrap='none')
        pwd.add(self.txt_json, weight=2)

    def _statusbar(self):
        sb = ttk.Frame(self, style='Bg.TFrame')
        sb.pack(fill='x', side='bottom')
        self.st = {}
        for k in ('state', 'stage', 'steps', 'compute', 'solver', 'out'):
            l = ttk.Label(sb, text='', style='Status.TLabel', padding=(8, 2))
            l.pack(side='left', padx=1)
            self.st[k] = l
        self._status()

    def _status(self):
        self.st['state'].configure(text=f"● {self.state}")
        self.st['stage'].configure(text=f"stage: {self.cur_stage or '-'}")
        self.st['steps'].configure(text=f"steps: {self.n_steps}")
        self.st['compute'].configure(text=f"pure compute: {sum(self.compute.values()):.3f}s")
        self.st['out'].configure(text=f"output: {base_dir()}")

    def _keys(self):
        self.bind('<F5>', lambda e: self.run_pipeline())
        self.bind('<space>', lambda e: self.toggle_pause() if not isinstance(e.widget, (tk.Entry, ttk.Entry, tk.Text)) else None)
        self.bind('<Right>', lambda e: self.step_once() if not isinstance(e.widget, (tk.Entry, ttk.Entry, tk.Text)) else None)
        self.bind('<Escape>', lambda e: self.stop())
        self.bind('<Control-s>', lambda e: self.save_trace())
        self.bind('<Control-k>', lambda e: ConfigDialog(self))

    # ── instances ───────────────────────────────────────────────────────
    def load_instance(self, inst):
        self.stop(silent=True)
        if getattr(self, '_fleet_job', None):
            self.after_cancel(self._fleet_job)
            self._fleet_job = None
        self.inst = inst
        self.cfg_params.update({k: v for k, v in inst.params.items() if k in DEFAULT_PARAMS})
        self.net.set_instance(inst)
        s = inst.summary()
        self.lbl_inst.configure(text=f"{inst.name}   ·   |N_A|={s['|N_A|']} |N_R|={s['|N_R|']} |N_F|={s['|N_F|']} "
                                     f"|E|={s['|E|']}  ·  H={s['H']}  ·  P0={s['P0']}  ·  |V|={s['|V|']}  ·  "
                                     f"(H4) {'holds' if s['H4'] else 'violated'}")
        self.pipe.reset()
        self.xray.reset()
        self.log.add(f"Instance loaded: {inst.name}", 'stage')
        self.lbl_step.configure(text="Ready — press ▶ Run pipeline (F5). Space = pause, → = step.")

    def new_lattice(self):
        self.cfg_gen['seed'] = int(self.cfg_gen.get('seed', 7)) + 1
        self.load_instance(make_lattice_instance(self.cfg_gen, self.cfg_params))

    def save_instance(self):
        if not self.inst:
            return
        p = filedialog.asksaveasfilename(defaultextension='.json', initialdir=base_dir(), filetypes=[('JSON', '*.json')])
        if not p:
            return
        i = self.inst
        d = {'name': i.name, 'nodes': [vars(n) for n in i.nodes.values()],
             'arcs': [[a, b, dd] for (a, b), dd in i.arcs.items()], 'alpha': i.alpha, 'beta': i.beta,
             'gamma': i.gamma, 'pi': i.pi, 'Kfix': i.Kfix, 'f0': [[h, o, q] for (h, o), q in i.f0.items()],
             'c_flow': i.c_flow, 'fleet': [vars(v) for v in i.fleet],
             'vehorig': [[a, b, q] for (a, b), q in i.vehorig.items()], 'params': i.params,
             'routes': [route_dict(r) for r in i.routes_override] if i.routes_override else None, 'meta': json_safe(i.meta)}
        with open(p, 'w', encoding='utf-8') as fh:
            json.dump(d, fh, indent=1)
        self.log.add(f"Instance saved: {p}", 'ok')

    def load_instance_json(self):
        p = filedialog.askopenfilename(initialdir=base_dir(), filetypes=[('JSON', '*.json')])
        if not p:
            return
        try:
            with open(p, encoding='utf-8') as fh:
                d = json.load(fh)
            nodes = {n['id']: Node(**n) for n in d['nodes']}
            inst = Instance(d['name'], nodes, {(a, b): dd for a, b, dd in d['arcs']}, d['alpha'], d['beta'],
                            d['gamma'], d['pi'], d['Kfix'], {(h, o): q for h, o, q in d['f0']}, d.get('c_flow', 0.36),
                            [Vehicle(**v) for v in d['fleet']], {(a, b): q for a, b, q in d['vehorig']},
                            dict(DEFAULT_PARAMS, **d.get('params', {})), meta=d.get('meta', {}))
            if d.get('routes'):
                inst.routes_override = [Route(r['rid'], tuple(r['seq']), r['f'], r['h'], r['origin'], r['dest'], r['d'])
                                        for r in d['routes']]
            self.load_instance(inst)
        except Exception as e:
            messagebox.showerror("Load failed", str(e))

    # ── live driver ─────────────────────────────────────────────────────
    def _opts(self):
        so = self.cfg_solver
        so['pii_mode'] = self.v_mode.get()
        return {'backend': so['backend'], 'time_limit': so['time_limit'], 'threads': so['threads'],
                'pii_mode': so['pii_mode'], 'micro_rows': so['micro_rows'], 'record': True,
                'force_master': so['force_master'], 'djo_exact': self.inst.params.get('djo_exact', False)}

    def run_pipeline(self):
        if self.state in ('running', 'solving'):
            return
        if not self.inst:
            return
        self.stop(silent=True)
        self.inst.params.update({k: v for k, v in self.cfg_params.items()})
        self.net.set_instance(self.inst)
        self.pipe.reset()
        self.xray.reset()
        self.log.clear()
        self.compute = defaultdict(float)
        self.n_steps = 0
        opts = self._opts()
        self.trace.reset({'instance': self.inst.summary(), 'options': opts, 'params': self.inst.params,
                          'generator': self.inst.meta})
        if self.inst.routes_override is not None:
            for s in ("Alg I", "P_I^D", "Alg II"):
                self.pipe.state[s] = 'skip'
        self.gen = gen_pipeline(self.inst, opts)
        self.pending = None
        self.state = 'running'
        self.btn_pause.configure(text="⏸ Pause")
        self.log.add(f"▶ Pipeline started on '{self.inst.name}' · P_II^D mode = {opts['pii_mode']}", 'stage')
        self.after(10, self._tick)

    def toggle_pause(self):
        if self.state == 'running':
            self.state = 'paused'
            self.btn_pause.configure(text="▶ Resume")
        elif self.state == 'paused':
            self.state = 'running'
            self.btn_pause.configure(text="⏸ Pause")
            self.after(10, self._tick)
        self._status()

    def step_once(self):
        if self.state == 'idle' and self.gen is None:
            self.run_pipeline()
            self.state = 'paused'
            return
        if self.state == 'paused':
            self._advance(single=True)

    def stop(self, silent=False):
        if self.gen is not None:
            try:
                self.gen.close()
            except Exception:
                pass
        self.gen = None
        if self.state == 'solving':
            self.model.solver_stop(None)
        self.state = 'idle'
        if not silent:
            self.log.add("⏹ stopped", 'error')
        self._status()

    def _tick(self):
        if self.state != 'running':
            return
        self._advance(single=False)
        if self.state == 'running':
            d = int(self.v_delay.get())
            self.after(max(1, d), self._tick)

    def _advance(self, single):
        d = int(self.v_delay.get())
        show_micro = self.v_micro.get()
        budget = 1 if (single or d > 0) else 250
        t_end = time.perf_counter() + 0.04
        processed = 0
        while processed < budget or (d == 0 and time.perf_counter() < t_end):
            if self.gen is None:
                return
            try:
                t0 = time.perf_counter()
                ev = self.gen.send(self.pending)
                dt = time.perf_counter() - t0
                self.pending = None
            except StopIteration as e:
                self._finish(e.value)
                return
            except Exception as e:
                self.log.add("ERROR: " + "".join(traceback.format_exception_only(type(e), e)), 'error')
                self.log.add(traceback.format_exc(), 'error')
                self.state = 'idle'
                self.gen = None
                self._status()
                return
            if isinstance(ev, SolveRequest):
                self._launch_solve(ev)
                return
            self.compute[ev.stage] += dt
            self.n_steps += 1
            frame = self._inner_frame()
            self.trace.add(ev, frame.f_lineno if frame else None, frame.f_code.co_name if frame else None, dt)
            self._render_step(ev, frame, show_micro)
            if ev.kind == 'micro' and not show_micro:
                continue
            processed += 1
            if single and ev.kind != 'micro':
                break
            if single and ev.kind == 'micro' and show_micro:
                break
        self._status()

    def _inner_frame(self):
        g = self.gen
        try:
            while True:
                yf = getattr(g, 'gi_yieldfrom', None)
                if yf is None or getattr(yf, 'gi_frame', None) is None:
                    break
                g = yf
            return g.gi_frame
        except Exception:
            return None

    def _render_step(self, ev, frame, show_micro):
        viz = ev.viz or {}
        if 'stage' in viz:
            if self.cur_stage and self.cur_stage in self.pipe.state:
                self.pipe.times[self.cur_stage] = self.compute.get(self.cur_stage, 0)
            self.cur_stage = viz['stage']
            self.pipe.set_stage(viz['stage'])
            self.log.add(f"══ {viz['stage']} ══", 'stage')
        visible = ev.kind != 'micro' or show_micro
        now = time.perf_counter()
        if visible or now - self.last_ui > 0.05:
            self.net.apply_viz(viz)
            self.xray.show_pseudo(ev.algo, ev.pline)
            self.xray.show_source(frame)
            self.last_ui = now
        elif viz:
            self.net.apply_viz({k: v for k, v in viz.items() if k != 'node_pulse'})
        if ev.kind != 'micro':
            self.log.add(f"[{ev.stage}] {ev.msg}", 'error' if ev.kind == 'error' else 'step')
            self.lbl_step.configure(text=f"[{ev.stage}]  {ev.msg}", fg=C['err'] if ev.kind == 'error' else C['warn'])
            self.watch.show(frame, ev)
        elif show_micro:
            self.log.add(f"   · {ev.msg}", 'micro')
            self.lbl_step.configure(text=f"[{ev.stage}]  · {ev.msg}", fg=C['muted'])
        mrec = viz.get('model')
        if isinstance(mrec, ModelRecorder):
            if mrec is not self.model.rec:
                self.model.set_recorder(mrec)
            else:
                self.model.refresh()
        if 'sparsity' in viz:
            self.model.draw_sparsity(viz['sparsity'])
        if 'fleet' in viz:
            trips = viz['fleet']
            mx = max([t['Tfin'] for t in trips], default=1)
            self.sc_t.configure(to=max(1, mx))

    def _launch_solve(self, req):
        self.state = 'solving'
        self.solve_label = req.label
        self.solve_result = None
        if req.rec is not None:
            self.model.set_recorder(req.rec)
            self.model.draw_sparsity(req.rec)
        self.model.solver_start(req.label)
        self.lbl_step.configure(text=f"⚙ Branch-and-bound running on {req.label} …", fg=C['accent'])
        self.log.add(f"⚙ SOLVE {req.label}  (A: {req.rec.dims() if req.rec else ''})", 'solve')
        self.solve_t0 = time.perf_counter()

        def work():
            try:
                self.solve_result = req.fn()
            except Exception as e:
                self.solve_result = {'ok': False, 'status': f'EXCEPTION {e}', 'time': 0}
        self.solve_thread = threading.Thread(target=work, daemon=True)
        self.solve_thread.start()
        self.after(60, self._poll_solve)

    def _poll_solve(self):
        if self.state != 'solving':
            return
        if self.solve_thread.is_alive():
            el = time.perf_counter() - self.solve_t0
            self.model.solver_tick(self.solve_label, el)
            self.st['solver'].configure(text=f"solver: {self.solve_label} {el:.1f}s")
            self.after(100, self._poll_solve)
            return
        res = self.solve_result
        self.model.solver_stop(res)
        self.trace.add_solve(self.solve_label, res)
        self.compute['SOLVER ' + self.solve_label] += res.get('time', 0)
        self.st['solver'].configure(text=f"solver: {res.get('status')} {res.get('time', 0):.2f}s")
        self.log.add(f"   ↳ {res.get('status')} obj={res.get('obj')} nodes={res.get('nodes')} "
                     f"iters={res.get('iterations')} time={res.get('time', 0):.3f}s", 'solve')
        self.pending = res
        self.state = 'running'
        self.after(10, self._tick)

    def _finish(self, results):
        self.state = 'idle'
        self.gen = None
        if self.cur_stage:
            self.pipe.times[self.cur_stage] = self.compute.get(self.cur_stage, 0)
        self.pipe.finish()
        self.results = results or {}
        self.trace.results = self.results
        self.trace.stage_times = OrderedDict(self.compute)
        self.log.add("✓ Pipeline finished", 'ok')
        self.lbl_step.configure(text="✓ Pipeline finished — see ② Results & Analytics, play the fleet, or save JSON.",
                                fg=C['ok'])
        trips = self.results.get('trips') or []
        if trips:
            self.net.trips = trips
            self.sc_t.configure(to=max(t['Tini'] + (t.get('tau_op') or t['tau']) for t in trips))
        self.refresh_analytics()
        self.refresh_data()
        if self.cfg_solver.get('autosave'):
            self.save_images(silent=True)
            p = self.trace.save()
            self.log.add(f"Trace JSON → {p}", 'ok')
        self._status()

    # ── fleet playback ──────────────────────────────────────────────────
    def _on_time(self, v):
        self.net.set_time(float(v))

    def play_flow(self):
        if self.state in ('running', 'solving'):
            messagebox.showinfo("Flow", "Wait until the pipeline finishes (or pause it).")
            return
        if not self.net.play_flow(self.net.routes):
            messagebox.showinfo("Flow", "Run the pipeline first: the routes Ω of Algorithm II are needed.")
            return
        self.net.tnow = None
        self.log.add("▶ x^F playback: origins → shelters, route by route", 'stage')

    def play_fleet(self):
        trips = self.net.trips
        if not trips:
            messagebox.showinfo("Fleet", "Run the pipeline first (P_II^D must be solved).")
            return
        mx = max(t['Tini'] + (t.get('tau_op') or t['tau']) for t in trips)
        if getattr(self, '_fleet_job', None):
            self.after_cancel(self._fleet_job)
        self.net.tokens_on = False
        steps = 240
        self._fleet_anim(0, steps, mx)

    def _fleet_anim(self, i, steps, mx):
        t = mx * i / steps
        self.v_t.set(t)
        self.net.set_time(t)
        if i < steps:
            self._fleet_job = self.after(40, self._fleet_anim, i + 1, steps, mx)
        else:
            self._fleet_job = None
            self.net.tokens_on = self.v_tokens.get()

    # ── analytics ───────────────────────────────────────────────────────
    def refresh_analytics(self):
        R = self.results or {}
        inst = self.inst
        if not inst:
            return
        fig, cv = self.ana['flow']
        fig.clf()
        ax = fig.add_subplot(111)
        pi = R.get('PI', {})
        flows = {}
        for k, q in (pi.get('flows') or {}).items():
            a, b = k.split('->')
            flows[(a, b)] = q
        fmix = {}
        for k, m in (pi.get('flows_mix') or {}).items():
            a, b = k.split('->')
            fmix[(a, b)] = {int(h): q for h, q in m.items()}
        act = [j for j, v in (pi.get('Y') or {}).items() if v]
        draw_network_mpl(ax, inst, flows=flows, active=act, flows_mix=fmix,
                         title=f"P_I^D optimal flow plan · Z_I = {pi.get('obj', 0) or 0:.2f} · q×h = q families of size h · "
                               f"activated: {', '.join(act) if act else '-'}")
        cv.draw_idle()
        fig, cv = self.ana['routes']
        fig.clf()
        ax1 = fig.add_subplot(121)
        ax2 = fig.add_subplot(122)
        Om = [Route(r['rid'], tuple(r['seq']), r['f'], r['h'], r['origin'], r['dest'], r['d'])
              for r in R.get('Omega', [])]
        draw_network_mpl(ax1, inst, routes=Om, title=f"Ω = ⊔_o Ω_o  ({len(Om)} family routes)")
        style_axes(ax2, "Persons per route (colour = origin, label = σ_r)")
        if Om:
            ys = np.arange(len(Om))
            ax2.barh(ys, [r.persons for r in Om], color=[origin_color(inst, r.origin) for r in Om])
            ax2.set_yticks(ys)
            ax2.set_yticklabels([f"r{r.rid} {r.label()} (h={r.h},f={r.f})" for r in Om], fontsize=7, color=C['fg'])
            ax2.invert_yaxis()
            ax2.set_xlabel("h_r · f_r")
        fig.subplots_adjust(left=0.02, right=0.98, wspace=0.55)
        cv.draw_idle()
        fig, cv = self.ana['gantt']
        fig.clf()
        ax = fig.add_subplot(111)
        draw_gantt(ax, inst, R.get('trips') or [])
        fig.subplots_adjust(left=0.08, right=0.98, bottom=0.12)
        cv.draw_idle()
        fig, cv = self.ana['cost']
        fig.clf()
        a1, a2 = fig.subplots(1, 2)
        style_axes(a1, "P_I^D objective (2.3)")
        if pi.get('obj') is not None:
            a1.bar(['transport c·d·h·x', 'fixed Σ K_j y_j'], [pi.get('cost_transport', 0), pi.get('cost_fixed', 0)],
                   color=[C['flow'], C['accent2']])
        style_axes(a2, "P_II^D objective (2.21) breakdown")
        bars = []
        for key, lab in (('PII_mono', 'Monolithic'), ('PII_djo', 'DJO')):
            sub = R.get(key)
            if not sub or not sub.get('ok'):
                continue
            if key == 'PII_djo':
                bd = defaultdict(float)
                for s in (sub.get('subs') or {}).values():
                    for k, v in (s.get('breakdown') or {}).items():
                        bd[k] += v
            else:
                bd = sub.get('breakdown') or {}
            bars.append((lab, bd))
        comps = ['fixed', 'variable', 'makespan', 'eps_trips', 'uncovered']
        ccol = [C['accent2'], C['flow'], C['warn'], C['muted'], C['err']]
        for i, (lab, bd) in enumerate(bars):
            bottom = 0
            for c, col in zip(comps, ccol):
                v = bd.get(c, 0)
                a2.bar(i, v, bottom=bottom, color=col, label=c if i == 0 else None)
                bottom += v
            a2.text(i, bottom, f"{bottom:.1f}", ha='center', va='bottom', color=C['fg'])
        a2.set_xticks(range(len(bars)))
        a2.set_xticklabels([b[0] for b in bars])
        if bars:
            a2.legend(fontsize=7, facecolor=C['card2'], labelcolor=C['fg'])
        cv.draw_idle()
        fig, cv = self.ana['dims']
        fig.clf()
        a1, a2 = fig.subplots(1, 2)
        style_axes(a1, "Binary variables & rows per model")
        labs, binv, rows = [], [], []
        if pi.get('dims'):
            labs.append('P_I^D'); binv.append(pi['dims']['binaries']); rows.append(pi['dims']['rows'])
        if R.get('PII_mono', {}).get('dims'):
            labs.append('P_II^D mono'); binv.append(R['PII_mono']['dims']['binaries']); rows.append(R['PII_mono']['dims']['rows'])
        djo = R.get('PII_djo') or {}
        for o, s in (djo.get('subs') or {}).items():
            if s.get('dims'):
                labs.append(f"DJO:{o}"); binv.append(s['dims']['binaries']); rows.append(s['dims']['rows'])
        x = np.arange(len(labs))
        a1.bar(x - 0.2, binv, 0.4, color=C['flow'], label='binaries')
        a1.bar(x + 0.2, rows, 0.4, color=C['accent'], label='rows')
        a1.set_xticks(x)
        a1.set_xticklabels(labs, fontsize=8, rotation=20)
        a1.set_yscale('log')
        a1.legend(fontsize=7, facecolor=C['card2'], labelcolor=C['fg'])
        if djo.get('N_mono'):
            a1.set_title(f"Binary variables & rows  ·  W: |V||Ω||K| = {djo['N_mono']} → N_DJO = {djo['N_djo']} "
                         f"(↓{100 * (1 - djo['N_djo'] / djo['N_mono']):.1f}%)", color=C['fg'], fontsize=10, loc='left')
        style_axes(a2, "Rows per equation family")
        fams = (R.get('PII_mono') or {}).get('families') or pi.get('families') or {}
        if fams:
            ks = list(fams)
            a2.barh(range(len(ks)), [fams[k]['rows'] for k in ks], color=C['accent2'])
            a2.set_yticks(range(len(ks)))
            a2.set_yticklabels([f"({k}) {EQ_DESC.get(k, '')}" for k in ks], fontsize=7, color=C['fg'])
            a2.set_xscale('log')
            a2.invert_yaxis()
        fig.subplots_adjust(left=0.07, right=0.98, bottom=0.2, wspace=0.55)
        cv.draw_idle()
        fig, cv = self.ana['effort']
        fig.clf()
        ax = fig.add_subplot(111)
        style_axes(ax, "Pure compute per stage (seconds, log) — polynomial algorithms vs MIP solves")
        st = self.trace.stage_times or self.compute
        if st:
            ks = list(st)
            ax.barh(range(len(ks)), [max(1e-6, st[k]) for k in ks],
                    color=[C['warn'] if k.startswith('SOLVER') else C['ok'] for k in ks])
            ax.set_yticks(range(len(ks)))
            ax.set_yticklabels(ks, fontsize=8, color=C['fg'])
            ax.set_xscale('log')
            ax.invert_yaxis()
        fig.subplots_adjust(left=0.25, right=0.97)
        cv.draw_idle()
        kp = []
        if pi.get('obj') is not None:
            kp.append(f"Z_I = {pi['obj']:.2f}")
        if R.get('PII_mono', {}).get('obj') is not None:
            kp.append(f"Z_II mono = {R['PII_mono']['obj']:.2f}")
        if djo.get('obj') is not None and djo.get('ok'):
            kp.append(f"Z_II DJO = {djo['obj']:.2f}")
        if R.get('Omega'):
            kp.append(f"|Ω| = {len(R['Omega'])}")
        if R.get('trips'):
            kp.append(f"trips = {len(R['trips'])}")
        self.lbl_kpi.configure(text="   ·   ".join(kp))

    def save_images(self, silent=False):
        d = self.trace.ensure_dir()
        saved = []
        for key, (fig, cv) in self.ana.items():
            saved.append(save_figure(fig, os.path.join(d, f"{key}.png")))
        saved.append(save_figure(self.model.fig, os.path.join(d, "matrix_A_last_model.png")))
        self.trace.images = [os.path.basename(s) for s in saved]
        self.log.add(f"{len(saved)} images saved in {d}", 'ok')
        if not silent:
            messagebox.showinfo("Images", f"{len(saved)} PNG files saved in:\n{d}")

    def save_trace(self):
        if not self.trace.events:
            messagebox.showinfo("Trace", "Nothing recorded yet — run the pipeline first.")
            return
        p = self.trace.save()
        self.log.add(f"Trace saved: {p}", 'ok')
        messagebox.showinfo("Trace", f"{len(self.trace.events)} events saved to:\n{p}")

    def open_folder(self):
        d = self.trace.run_dir or base_dir()
        try:
            if sys.platform.startswith('win'):
                os.startfile(d)
            elif sys.platform == 'darwin':
                os.system(f'open "{d}"')
            else:
                os.system(f'xdg-open "{d}" >/dev/null 2>&1 &')
        except Exception:
            messagebox.showinfo("Folder", d)

    # ── data tab ────────────────────────────────────────────────────────
    def refresh_data(self):
        tv = self.tv_ev
        tv.delete(*tv.get_children())
        flt = self.v_filter.get().lower().strip()
        n = 0
        for ev in self.trace.events:
            if self.v_hide_micro.get() and ev.get('kind') == 'micro':
                continue
            if flt and flt not in json.dumps(ev, ensure_ascii=False).lower():
                continue
            tv.insert('', 'end', iid=str(ev['n']), values=(ev.get('t'), ev.get('stage'), ev.get('algo'),
                                                            ev.get('pseudo_line', ''), ev.get('source_line', ''),
                                                            ev.get('kind'), ev.get('msg')))
            n += 1
            if n > 6000:
                break

    def _on_event_select(self, _):
        sel = self.tv_ev.selection()
        if not sel:
            return
        ev = self.trace.events[int(sel[0]) - 1]
        self.txt_json.delete('1.0', 'end')
        self.txt_json.insert('end', json.dumps(ev, indent=2, ensure_ascii=False))

    def show_help(self):
        messagebox.showinfo("How to read the X-ray", (
            "LIVE X-RAY\n"
            "• Pipeline strip = Figure 2.2: Data → Alg I → P_I^D → Alg II → Alg III → P_II^D → Post-opt.\n"
            "• Network: ○ origins N_A, □ transit N_R, ◇ shelters N_F. Pink arcs carry the optimal flow x^F "
            "(width ∝ persons); white dots are families moving. Cyan rings = node being processed.\n"
            "• Algorithm II: yellow = path σ found by DFS, red dashed = bottleneck arc, boxed numbers = residual g.\n"
            "• Code X-ray: left tab = thesis pseudocode line; right tab = the REAL Python line being executed, "
            "with an execution counter ×n per line (hot lines = computational effort).\n"
            "• Model & matrix A: equation families with rows / non-zeros; the scatter is the sparsity pattern of A.\n"
            "• Watch: local variables of the running algorithm.\n\n"
            "COMPLEXITY LAB\n"
            "• Sweeps solve growing instances; fits ln t = a + b·n (exponential) vs ln t = a + b·ln n (polynomial).\n"
            "• n* = size where the fitted time crosses the budget B; n₅₀ = logistic 50% time-out size.\n"
            "• Bin-packing sweep: P_II^D with Cap = C, f_r = 1, shared σ ⇒ min ε·ΣQ = optimal number of bins.\n\n"
            "Keys: F5 run · Space pause · → step · Esc stop · Ctrl+S save JSON · Ctrl+K configuration"))

    def on_close(self):
        self.lab.stop_flag.set()
        self.stop(silent=True)
        try:
            self.quit()
        finally:
            self.destroy()


def main():
    app = EvacLab()
    app.mainloop()


if __name__ == "__main__":
    main()

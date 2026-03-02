#!/usr/bin/env python3
"""True coincidence summing correction calculator (Sima & Arnold style approximation)."""

from __future__ import annotations

import argparse
import csv
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Tuple

HALF_LIFE_UNITS = {
    "FS": 1e-15,
    "PS": 1e-12,
    "NS": 1e-9,
    "US": 1e-6,
    "MS": 1e-3,
    "S": 1.0,
    "M": 60.0,
    "H": 3600.0,
    "D": 86400.0,
    "Y": 365.25 * 86400.0,
}

NUM_RE = re.compile(r"[-+]?\d*\.?\d+(?:[Ee][-+]?\d+)?")
HL_RE = re.compile(r"([-+]?\d*\.?\d+(?:[Ee][-+]?\d+)?)\s*(FS|PS|NS|US|MS|S|M|H|D|Y)\b")
DECAY_HDR_RE = re.compile(r"^\s*(\S+)\s+(\S+)\s+.*DECAY")
REC_RE = re.compile(r"^\s*(\S+)\s+([A-Z])\s+(.*)$")


@dataclass
class Level:
    energy: float
    half_life_s: float = 0.0


@dataclass
class Photon:
    source_level: float
    dest_level: float
    energy: float
    prob: float
    kind: str = "gamma"  # gamma | xray
    branch: float = 0.0


@dataclass
class NuclideData:
    name: str
    levels: Dict[float, Level] = field(default_factory=dict)
    photons: List[Photon] = field(default_factory=list)


def _to_float(text: str) -> float | None:
    text = text.strip()
    if not text:
        return None
    try:
        return float(text)
    except ValueError:
        return None


def _extract_numbers(text: str) -> List[float]:
    return [float(m.group(0)) for m in NUM_RE.finditer(text)]


def element_from_token(token: str) -> str:
    return "".join(ch for ch in token if ch.isalpha()).capitalize()


def load_fluorescence_yields(path: Path) -> Dict[str, Tuple[float, float]]:
    out: Dict[str, Tuple[float, float]] = {}
    with path.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            el = row["element"].strip().capitalize()
            out[el] = (float(row["omega_K"]), float(row["omega_L"]))
    return out


def _parse_gamma_intensity(raw_line: str) -> float | None:
    ri_field = raw_line[21:29] if len(raw_line) >= 29 else ""
    val = _to_float(ri_field)
    if val is None or val < 0:
        return None
    return val / 100.0


def _parse_xray_line(rest: str) -> Tuple[float, float, str] | None:
    # Parse T records such as: "40.1186  37.7  5 XKA1"
    nums = _extract_numbers(rest)
    if len(nums) < 2:
        return None
    first_field = rest.split()[0]
    if "-" in first_field:
        return None
    label = rest.upper()
    if "XK" in label:
        shell = "K"
    elif "XL" in label:
        shell = "L"
    else:
        return None
    return nums[0], nums[1] / 100.0, shell


class EfficiencyModel:
    def __init__(self, csv_path: Path, degree: int = 2):
        energies, ep, et = [], [], []
        with csv_path.open(newline="", encoding="utf-8") as f:
            r = csv.DictReader(f)
            for row in r:
                energies.append(float(row["energy_keV"]))
                ep.append(float(row["ep"]))
                et.append(float(row["et"]))
        lx = [math.log(x) for x in energies]
        self._ep = polyfit(lx, [math.log(y) for y in ep], degree)
        self._et = polyfit(lx, [math.log(y) for y in et], degree)

    def ep(self, e: float) -> float:
        return math.exp(polyval(self._ep, math.log(e)))

    def et(self, e: float) -> float:
        return math.exp(polyval(self._et, math.log(e)))


def polyval(coeffs: List[float], x: float) -> float:
    y = 0.0
    for c in coeffs:
        y = y * x + c
    return y


def solve_linear_system(a: List[List[float]], b: List[float]) -> List[float]:
    n = len(b)
    m = [row[:] + [rhs] for row, rhs in zip(a, b)]
    for k in range(n):
        piv = max(range(k, n), key=lambda i: abs(m[i][k]))
        if abs(m[piv][k]) < 1e-15:
            raise ValueError("Singular matrix")
        m[k], m[piv] = m[piv], m[k]
        div = m[k][k]
        for j in range(k, n + 1):
            m[k][j] /= div
        for i in range(n):
            if i == k:
                continue
            fac = m[i][k]
            for j in range(k, n + 1):
                m[i][j] -= fac * m[k][j]
    return [m[i][n] for i in range(n)]


def polyfit(x: List[float], y: List[float], degree: int) -> List[float]:
    n = degree + 1
    ata = [[0.0] * n for _ in range(n)]
    aty = [0.0] * n
    for xi, yi in zip(x, y):
        xp = [1.0]
        for _ in range(1, n):
            xp.append(xp[-1] * xi)
        for r in range(n):
            aty[r] += xp[r] * yi
            for c in range(n):
                ata[r][c] += xp[r] * xp[c]
    return list(reversed(solve_linear_system(ata, aty)))


def parse_ensdf_file(
    path: Path,
    fluorescence_yields: Dict[str, Tuple[float, float]],
    level_match_tol_keV: float = 2.0,
) -> Dict[str, NuclideData]:
    lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()

    parent_to_daughter: Dict[str, str] = {}
    for raw in lines:
        m = DECAY_HDR_RE.match(raw)
        if m:
            daughter, parent = m.group(1).strip().upper(), m.group(2).strip().upper()
            parent_to_daughter[parent] = daughter

    xrays_by_token: Dict[str, List[Tuple[float, float, str]]] = {}
    for raw in lines:
        m = REC_RE.match(raw)
        if not m:
            continue
        token, rec_type, rest = m.groups()
        if rec_type != "T":
            continue
        parsed = _parse_xray_line(rest)
        if parsed:
            xrays_by_token.setdefault(token.upper(), []).append(parsed)

    nuclides: Dict[str, NuclideData] = {}
    current_parent: str | None = None
    current_level: float | None = None

    for raw in lines:
        m = REC_RE.match(raw)
        if not m:
            continue
        token, rec_type, rest = m.groups()

        if rec_type == "P":
            parent = token.upper()
            if not parent:
                continue
            current_parent = parent
            nd = nuclides.setdefault(parent, NuclideData(name=parent))
            current_level = None

            daughter_token = parent_to_daughter.get(parent)
            if daughter_token:
                el = element_from_token(daughter_token)
                omega_k, omega_l = fluorescence_yields.get(el, (1.0, 1.0))
                for e_x, p_x, shell in xrays_by_token.get(daughter_token, []):
                    omega = omega_k if shell == "K" else omega_l
                    nd.photons.append(Photon(-1.0, -2.0, e_x, p_x * omega, kind="xray", branch=1.0))
            continue

        if current_parent is None or rec_type not in {"L", "G"}:
            continue
        nd = nuclides[current_parent]

        if rec_type == "L":
            nums = _extract_numbers(rest)
            if not nums:
                continue
            e = nums[0]
            hl = 0.0
            if "STABLE" in rest.upper():
                hl = float("inf")
            else:
                m_hl = HL_RE.search(rest.upper())
                if m_hl:
                    hl = float(m_hl.group(1)) * HALF_LIFE_UNITS[m_hl.group(2)]
            nd.levels[e] = Level(e, hl)
            current_level = e

        elif rec_type == "G" and current_level is not None:
            e_gamma = _to_float(raw[9:19])
            if e_gamma is None:
                continue
            p = _parse_gamma_intensity(raw)
            if p is None or p <= 0:
                continue
            e_dest_guess = max(current_level - e_gamma, 0.0)
            if nd.levels:
                closest = min(nd.levels.keys(), key=lambda lv: abs(lv - e_dest_guess))
                e_dest = closest if abs(closest - e_dest_guess) <= level_match_tol_keV else e_dest_guess
            else:
                e_dest = e_dest_guess
            nd.photons.append(Photon(current_level, e_dest, e_gamma, p, kind="gamma"))

    return nuclides


def build_level_populations(nd: NuclideData) -> Tuple[Dict[float, float], Dict[float, List[Photon]]]:
    by_source: Dict[float, List[Photon]] = {}
    incoming: Dict[float, float] = {lv: 0.0 for lv in nd.levels}
    outgoing: Dict[float, float] = {lv: 0.0 for lv in nd.levels}

    for ph in nd.photons:
        if ph.kind != "gamma":
            continue
        by_source.setdefault(ph.source_level, []).append(ph)
        outgoing[ph.source_level] = outgoing.get(ph.source_level, 0.0) + ph.prob
        incoming[ph.dest_level] = incoming.get(ph.dest_level, 0.0) + ph.prob
        if ph.dest_level not in nd.levels:
            nd.levels[ph.dest_level] = Level(ph.dest_level, 0.0)

    external_feed = {lv: max(outgoing.get(lv, 0.0) - incoming.get(lv, 0.0), 0.0) for lv in nd.levels}

    for src, arr in by_source.items():
        total = sum(g.prob for g in arr)
        for g in arr:
            g.branch = g.prob / total if total > 0 else 0.0

    pops: Dict[float, float] = {}
    for lv in sorted(nd.levels.keys(), reverse=True):
        p = external_feed.get(lv, 0.0)
        for up, arr in by_source.items():
            if up <= lv:
                continue
            for g in arr:
                if abs(g.dest_level - lv) < 1e-6:
                    p += pops.get(up, 0.0) * g.branch
        pops[lv] = p

    return pops, by_source


def descendant_emission_probability(
    start_level: float,
    target_idx: int,
    photons: List[Photon],
    by_source: Dict[float, List[Photon]],
    memo: Dict[Tuple[float, int], float],
    visiting: set[Tuple[float, int]] | None = None,
) -> float:
    key = (start_level, target_idx)
    if key in memo:
        return memo[key]
    if visiting is None:
        visiting = set()
    if key in visiting:
        return 0.0
    visiting.add(key)

    total = 0.0
    target = photons[target_idx]
    for g in by_source.get(start_level, []):
        if g.dest_level >= start_level - 1e-6:
            continue
        if g is target:
            total += g.branch
        else:
            total += g.branch * descendant_emission_probability(g.dest_level, target_idx, photons, by_source, memo, visiting)

    visiting.remove(key)
    memo[key] = total
    return total


def joint_emission_matrix(nd: NuclideData, pops: Dict[float, float], by_source: Dict[float, List[Photon]], resolving_time_s: float) -> List[List[float]]:
    n = len(nd.photons)
    joint = [[0.0] * n for _ in range(n)]
    memo: Dict[Tuple[float, int], float] = {}

    for i, pi in enumerate(nd.photons):
        for j, pj in enumerate(nd.photons):
            if i == j:
                continue
            if pi.kind == "gamma":
                if pj.kind == "xray":
                    # Approximation: X-rays treated as independent per-decay emissions.
                    joint[i][j] = pi.prob * pj.prob
                else:
                    hl = nd.levels.get(pi.dest_level, Level(pi.dest_level, 0.0)).half_life_s
                    if hl > resolving_time_s:
                        continue
                    src_pop = pops.get(pi.source_level, 0.0)
                    p_after_i = descendant_emission_probability(pi.dest_level, j, nd.photons, by_source, memo)
                    joint[i][j] = src_pop * pi.branch * p_after_i
            else:
                # X-ray with gamma partner: independent approximation.
                joint[i][j] = pi.prob * pj.prob
    return joint


def parse_windows(text: str) -> List[Tuple[float, float]]:
    out = []
    for item in text.split(','):
        item = item.strip()
        if not item:
            continue
        lo, hi = item.split('-', 1)
        a, b = float(lo), float(hi)
        out.append((min(a, b), max(a, b)))
    return out


def detect_ensdf_files() -> List[Path]:
    return sorted(p for p in Path('.').glob('*.txt') if p.is_file() and 'AGENTS' not in p.name.upper())


def main() -> None:
    ap = argparse.ArgumentParser(description='ENSDF-based TCS correction calculator')
    ap.add_argument('--windows', required=True, help='Comma-separated low-high keV ranges')
    ap.add_argument('--eff', default='eff_table.csv')
    ap.add_argument('--fluorescence-yields', default='fluoresence_yields.csv')
    ap.add_argument('--poly-degree', type=int, default=2)
    ap.add_argument('--resolving-time-ns', type=float, default=50.0)
    args = ap.parse_args()

    fy = load_fluorescence_yields(Path(args.fluorescence_yields))
    windows = parse_windows(args.windows)
    eff = EfficiencyModel(Path(args.eff), args.poly_degree)

    all_nuclides: Dict[str, NuclideData] = {}
    for f in detect_ensdf_files():
        parsed = parse_ensdf_file(f, fy)
        for name, nd in parsed.items():
            merged = all_nuclides.setdefault(name, NuclideData(name=name))
            merged.levels.update(nd.levels)
            merged.photons.extend(nd.photons)

    print('nuclide,window_low_keV,window_high_keV,N,N0,Fc,n_photons_in_window')
    for name, nd in sorted(all_nuclides.items()):
        if not nd.photons:
            continue
        pops, by_source = build_level_populations(nd)
        joint = joint_emission_matrix(nd, pops, by_source, args.resolving_time_ns * 1e-9)

        for lo, hi in windows:
            idx = [i for i, ph in enumerate(nd.photons) if lo <= ph.energy <= hi]
            if not idx:
                continue
            n0 = 0.0
            n = 0.0
            for i in idx:
                pi = nd.photons[i]
                epi = eff.ep(pi.energy)
                n0 += pi.prob * epi
                loss = 0.0
                for j, pj in enumerate(nd.photons):
                    if i == j:
                        continue
                    loss += joint[i][j] * eff.et(pj.energy)
                # Numerical/approximation guard: loss cannot exceed emission probability.
                loss = min(loss, pi.prob)
                n += pi.prob * epi - epi * loss
            fc = n0 / n if n > 0 else float('inf')
            print(f"{name},{lo:.3f},{hi:.3f},{n:.8f},{n0:.8f},{fc:.8f},{len(idx)}")


if __name__ == '__main__':
    main()

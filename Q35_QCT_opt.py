#!/usr/bin/env python3

"""
Q35 QCT — Quantum Control Theory — optimalna unitarna kontrola evolucije
sistema (bang-bang GRAPE nad 6-qubit registrom) — čisto kvantno.

Paradigma:
  Zadatak je da se određenim TIME-DEPENDENT kontrolnim hamiltonijanom
  pobudi polazno stanje |0⟩^⊗6 u ciljno stanje |ψ_target⟩ tako da je
  FIDELITY F = |⟨ψ_target|U|0⟩|² maksimalna. Ovo je suština Quantum Optimal
  Control-a: naći optimalnu trajektoriju u prostoru unitarnih operatora.

Sistem (6-qubit):
  Drift Hamiltonijan:      H_d = Σ_{k=0..NQ-1} X_k     (kontinualno polje)
  Kontrolni Hamiltonijan:  H_c = diag(j - j_target)    (number-like operator,
                                                         zero u target fiber-u)
  H(t) = H_d + u(t) · H_c,    u(t) ∈ {-1, +1}   (bang-bang protokol)

Bang-bang segmentacija (Pontryagin / GRAPE):
  Vreme evolucije podeljeno na N_SEG segmenata dužine dt; na svakom segmentu
  u_m ∈ {-1, +1} je konstantno. Segmentni unitari:
        U_+ = exp(-i dt (H_d + H_c))
        U_- = exp(-i dt (H_d - H_c))
  Ukupni unitar za sekvencu bitova b = (b_0, ..., b_{N_SEG-1}):
        U_b = U_{b_{N_SEG-1}}  · ... ·  U_{b_1}  ·  U_{b_0}

Ciljno stanje (non-freq, strukturalno):
        |ψ_target⟩ ∝ Σ_j exp(-(j - j_target)² / (2 σ²)) |j⟩
  (Gaussian amplitude paket centriran na order-stat j_target; σ fiksno,
  daje prirodnu kvantnu širinu oko target-a bez frekvencijske korekcije.)

Deterministička potraga optimalne sekvence:
  Iscrpno se pretražuju sve 2^N_SEG bang-bang sekvence; biramo
        b* = argmax_{b ∈ {0,1}^N_SEG}  F(b)
                F(b) = |⟨ψ_target| U_b |0⟩|²
  Za N_SEG = 8 to je 256 kandidata (trivijalno brzo, deterministički).

Predikcija:
  |ψ*⟩   = U_{b*} |0⟩
  P(j)   = |⟨j|ψ*⟩|²
  Mask valid (num > prev_pick, num ∈ [i, i + 32]) → renorm → Born sempling
  sa numpy.default_rng(SEED).
  Num_i = i + j*.

Structural target (non-freq, kombinatorna order-statistika):
        target_i(prev) = prev + (N_MAX - prev) / (N_NUMBERS - i + 2)
        j_target = round(target_i) - i    ∈ [0, 32]

(fit): QCT direktno gradi kontrolnu arhitekturu nad 6-qubit
registrom — drift + control pair je standardni QCT setup (magnetic field
driver + number-like coupling), a bang-bang je Pontryagin-optimalni protokol
za ograničenu amplitudu u(t). Ciljna Gaussian amplituda u bazisu |j⟩ povezuje
control problem sa order-stat target-om.
NQ = 6 qubit-a po poziciji, reciklirani 64-dim prostor.
QCT bang-bang + Pontryagin optimal fidelity je paradigmski
            različit od svih prethodno obrađenih modela.

Okruženje: Python 3.11.13, qiskit 1.4.4, macOS M1, seed = 39.
CSV = /data/loto7hh_4602_k32.csv
CSV u celini (S̄ kao info).
DeprecationWarning / FutureWarning se gase.
"""


from __future__ import annotations

import csv
import math
import random
import warnings
from pathlib import Path
from typing import List, Tuple

import numpy as np

warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
try:
    from scipy.sparse import SparseEfficiencyWarning

    warnings.filterwarnings("ignore", category=SparseEfficiencyWarning)
except ImportError:
    pass

from qiskit.quantum_info import Pauli


# =========================
# Seed
# =========================
SEED = 39
np.random.seed(SEED)
random.seed(SEED)
try:
    from qiskit_machine_learning.utils import algorithm_globals

    algorithm_globals.random_seed = SEED
except ImportError:
    pass


# =========================
# Konfiguracija
# =========================
CSV_PATH = Path("/Users/4c/Desktop/GHQ/data/loto7hh_4602_k32.csv")
N_NUMBERS = 7
N_MAX = 39

NQ = 6                              
DIM = 1 << NQ                       # 64
POS_RANGE = 33                      # Num_i ∈ [i, i + 32]

N_SEG = 8                           # bang-bang segmenata
DT = math.pi / 16.0                 # dužina segmenta (ukupno T = π/2)
SIGMA_TARGET = 2.5                  # Gaussian širina ciljnog amplitude paketa


# =========================
# CSV
# =========================
def load_rows(path: Path) -> np.ndarray:
    rows: List[List[int]] = []
    with open(path, newline="", encoding="utf-8") as f:
        r = csv.reader(f)
        header = next(r, None)
        if not header or "Num1" not in header[0]:
            f.seek(0)
            r = csv.reader(f)
            next(r, None)
        for row in r:
            if not row or row[0].strip() == "Num1":
                continue
            rows.append([int(row[i]) for i in range(N_NUMBERS)])
    return np.array(rows, dtype=int)


def sort_rows_asc(H: np.ndarray) -> np.ndarray:
    return np.sort(H, axis=1)


# =========================
# Structural target (bez frekvencije)
# =========================
def target_num_structural(position_1based: int, prev_pick: int) -> float:
    denom = float(N_NUMBERS - position_1based + 2)
    return float(prev_pick) + float(N_MAX - prev_pick) / denom


def compute_j_target(position_1based: int, prev_pick: int) -> Tuple[int, float]:
    target = target_num_structural(position_1based, prev_pick)
    j = int(round(target)) - position_1based
    j = max(0, min(POS_RANGE - 1, j))
    return j, target


# =========================
# Pauli X_k matrice (drift Hamiltonijan)
# =========================
def _x_k_matrix(k: int) -> np.ndarray:
    label = ["I"] * NQ
    label[NQ - 1 - k] = "X"
    return Pauli("".join(label)).to_matrix()


X_DRIFT_SUM: np.ndarray = sum(_x_k_matrix(k) for k in range(NQ))  # H_d = Σ X_k


# =========================
# Matrix exponential iz eigh (H je Hermitski)
# =========================
def expm_hermitian(H: np.ndarray, coeff: complex) -> np.ndarray:
    # exp(coeff · H) preko spektralne dekompozicije (H Hermitian)
    evals, evecs = np.linalg.eigh(H)
    return (evecs * np.exp(coeff * evals)) @ evecs.conj().T


# =========================
# Segmentni unitari U_+, U_-
# =========================
def build_segment_unitaries(j_target: int) -> Tuple[np.ndarray, np.ndarray]:
    diag_control = np.arange(DIM, dtype=np.float64) - float(j_target)
    H_c = np.diag(diag_control).astype(np.complex128)

    H_plus = X_DRIFT_SUM + H_c
    H_minus = X_DRIFT_SUM - H_c

    U_plus = expm_hermitian(H_plus, -1j * DT)
    U_minus = expm_hermitian(H_minus, -1j * DT)
    return U_plus, U_minus


# =========================
# Ciljno stanje (strukturalni Gaussian paket oko j_target)
# =========================
def target_state_vector(j_target: int) -> np.ndarray:
    psi = np.zeros(DIM, dtype=np.complex128)
    denom = 2.0 * (SIGMA_TARGET ** 2)
    for j in range(DIM):
        psi[j] = math.exp(-((j - j_target) ** 2) / denom)
    norm = np.linalg.norm(psi)
    if norm > 0:
        psi /= norm
    return psi


# =========================
# Bang-bang evolucija sekvence b
# =========================
def evolve_sequence(
    bits: List[int], U_plus: np.ndarray, U_minus: np.ndarray
) -> np.ndarray:
    psi = np.zeros(DIM, dtype=np.complex128)
    psi[0] = 1.0
    for b in bits:
        if b == 1:
            psi = U_plus @ psi
        else:
            psi = U_minus @ psi
    return psi


# =========================
# Iscrpna deterministička potraga optimalne bang-bang sekvence
# =========================
def find_optimal_control(
    j_target: int,
) -> Tuple[List[int], float, np.ndarray]:
    U_plus, U_minus = build_segment_unitaries(j_target)
    target = target_state_vector(j_target)

    best_bits: List[int] = []
    best_fid = -1.0
    best_psi = np.zeros(DIM, dtype=np.complex128)

    for code in range(1 << N_SEG):
        bits = [(code >> m) & 1 for m in range(N_SEG)]
        psi = evolve_sequence(bits, U_plus, U_minus)
        ov = np.vdot(target, psi)
        fid = float((ov.conjugate() * ov).real)
        if fid > best_fid:
            best_fid = fid
            best_bits = bits
            best_psi = psi

    return best_bits, best_fid, best_psi


# =========================
# Predikcija jedne pozicije
# =========================
def qct_pick_one_position(
    position_1based: int,
    prev_pick: int,
    rng: np.random.Generator,
) -> Tuple[int, int, float, float, List[int], float]:
    j_target, target = compute_j_target(position_1based, prev_pick)
    bits, fid, psi = find_optimal_control(j_target)
    probs = np.abs(psi) ** 2

    mask = np.zeros(DIM, dtype=np.float64)
    for j in range(DIM):
        num = position_1based + j
        if 1 <= num <= N_MAX and num > prev_pick and j < POS_RANGE:
            mask[j] = 1.0

    probs_valid = probs * mask
    s = float(probs_valid.sum())
    if s < 1e-15:
        for j in range(POS_RANGE):
            num = position_1based + j
            if 1 <= num <= N_MAX and num > prev_pick:
                return num, j_target, target, fid, bits, 0.0
        return (
            max(prev_pick + 1, position_1based),
            j_target,
            target,
            fid,
            bits,
            0.0,
        )

    probs_valid /= s
    j_sampled = int(rng.choice(DIM, p=probs_valid))
    num = position_1based + j_sampled
    return num, j_target, target, fid, bits, float(probs_valid[j_sampled])


# =========================
# Autoregresivni run — 7 pozicija (reciklirani 6-qubit prostor)
# =========================
def run_qct_autoregressive() -> List[int]:
    rng = np.random.default_rng(SEED)
    picks: List[int] = []
    prev_pick = 0

    for i in range(1, N_NUMBERS + 1):
        num, j_t, target, fid, bits, p_sample = qct_pick_one_position(
            i, prev_pick, rng
        )
        picks.append(int(num))
        bit_str = "".join(str(b) for b in bits)
        print(
            f"  [pos {i}]  target={target:.3f}  j_target={j_t:2d}  "
            f"pulse={bit_str}  F={fid:.4f}  P(sample)={p_sample:.4f}  "
            f"num={num:2d}"
        )
        prev_pick = int(num)

    return picks


# =========================
# Main
# =========================
def main() -> None:
    if not CSV_PATH.exists():
        raise FileNotFoundError(f"Nema CSV: {CSV_PATH}")

    H = load_rows(CSV_PATH)
    H_sorted = sort_rows_asc(H)
    S_bar = float(H_sorted.sum(axis=1).mean())

    print("=" * 84)
    print("Q35 QCT — Quantum Control Theory (bang-bang GRAPE, fidelity-optimal)")
    print("=" * 84)
    print(f"CSV:            {CSV_PATH}")
    print(f"Broj redova:    {H.shape[0]}")
    print(f"Qubit budget:   {NQ} po poziciji  (prostor dim={DIM})")
    print(f"Drift H_d:      Σ_k X_k")
    print(f"Control H_c:    diag(j - j_target)")
    print(f"Bang-bang:      u(t) ∈ {{-1, +1}},  {N_SEG} segmenata x dt={DT:.4f}")
    print(f"Target |ψ⟩:     Gaussian paket,  σ={SIGMA_TARGET}")
    print(f"Pretraga:       iscrpna nad 2^{N_SEG} = {1 << N_SEG} sekvenci")
    print(f"Srednja suma S̄: {S_bar:.3f}  (CSV info, nije driver)")
    print(f"Seed:           {SEED}")
    print()
    print("Pokretanje QCT (bang-bang optimal control + Born sempling):")

    picks = run_qct_autoregressive()

    n_odd = sum(1 for v in picks if v % 2 == 1)
    gaps = [picks[i + 1] - picks[i] for i in range(N_NUMBERS - 1)]

    print()
    print("=" * 84)
    print("REZULTAT Q35 (NEXT kombinacija)")
    print("=" * 84)
    print(f"Suma:  {sum(picks)}   (S̄={S_bar:.2f})")
    print(f"#odd:  {n_odd}")
    print(f"Gaps:  {gaps}")
    print(f"Predikcija NEXT: {picks}")


if __name__ == "__main__":
    main()



"""
====================================================================================
Q35 QCT — Quantum Control Theory (bang-bang GRAPE, fidelity-optimal)
====================================================================================
CSV:            /data/loto7hh_4602_k32.csv
Broj redova:    4602
Qubit budget:   6 po poziciji  (prostor dim=64)
Drift H_d:      Σ_k X_k
Control H_c:    diag(j - j_target)
Bang-bang:      u(t) ∈ {-1, +1},  8 segmenata x dt=0.1963
Target |ψ⟩:     Gaussian paket,  σ=2.5
Pretraga:       iscrpna nad 2^8 = 256 sekvenci
Srednja suma S̄: 140.509  (CSV info, nije driver)
Seed:           39   

Pokretanje QCT (bang-bang optimal control + Born sempling):
  [pos 1]  target=4.875  j_target= 4  pulse=10001001  F=0.5027  P(sample)=0.4064  num= 4
  [pos 2]  target=9.000  j_target= 7  pulse=00010010  F=0.3827  P(sample)=0.3836  num= 9
  [pos 3]  target=14.000  j_target=11  pulse=10000010  F=0.2396  P(sample)=0.2017  num=12
  [pos 4]  target=17.400  j_target=13  pulse=00001010  F=0.1954  P(sample)=0.0472  num=17
  [pos 5]  target=22.500  j_target=17  pulse=00000101  F=0.1226  P(sample)=0.0028  num=25
  [pos 6]  target=29.667  j_target=24  pulse=10001010  F=0.1373  P(sample)=0.0215  num=35
  [pos 7]  target=37.000  j_target=30  pulse=10101010  F=0.1352  P(sample)=0.9999  num=38

====================================================================================
REZULTAT Q35 (NEXT kombinacija)
====================================================================================
Suma:  140   (S̄=140.51)
#odd:  4
Gaps:  [5, 3, 5, 8, 10, 3]
Predikcija NEXT: [4, 9, 12, 17, 25, 35, 38]
"""



"""
REZULTAT — Q35 Quantum Control Theory (bang-bang GRAPE)
-----------------------------------------------------------------------
(Popunjava se iz printa main()-a nakon pokretanja.)

Koncept:
  • Čisto kvantno: unitarne evolucije segmentnim Hamiltonijanima,
    fidelity metrika na Hilbert-ovom prostoru, Born sempling iz |⟨j|ψ*⟩|².
  • QCT paradigm: optimalno ODEINJENO kontrolno polje u(t) koje maksimizira
    fidelity do ciljnog strukturalnog kvantnog stanja.
  • NQ = 6 qubit-a po poziciji; reciklirani prostor.
  • iscrpna deterministička potraga nad 2^N_SEG bang-bang
    sekvenci + seeded Born sempling.

Tehnike:
  • Drift + control dekompozicija: H(t) = H_d + u(t) · H_c.
  • Pontryagin bang-bang: u(t) ∈ {-1, +1} (granice admisibilnog skupa).
  • Segmentni unitari U_± preko eigh spektralne dekompozicije.
  • Fidelity F(b) = |⟨ψ_target| U_b |0⟩|².
  • Ciljni Gaussian amplitude paket (strukturalni, non-freq).
"""

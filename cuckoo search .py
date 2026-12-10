import math
import random
from dataclasses import dataclass
from typing import List, Tuple
import numpy as np


@dataclass
class Patient:
    pid: int
    arrival_time: float
    service_time: float
    urgency: float


@dataclass
class Doctor:
    did: int
    shift_start: float = 0.0
    shift_end: float = 240.0


def levy_flight(beta: float = 1.5) -> float:
    sigma_u = (
        math.gamma(1 + beta)
        * math.sin(math.pi * beta / 2)
        / (math.gamma((1 + beta) / 2) * beta * (2 ** ((beta - 1) / 2)))
    ) ** (1 / beta)
    u = np.random.normal(0, sigma_u)
    v = np.random.normal(0, 1)
    return u / (abs(v) ** (1 / beta))


class CuckooHospitalScheduler:
    def __init__(
        self,
        patients: List[Patient],
        doctors: List[Doctor],
        n_nests: int = 40,
        pa: float = 0.25,
        alpha: float = 0.1,
        max_iter: int = 1500,
        seed: int = 42,
    ):
        self.patients = patients
        self.doctors = doctors
        self.n = len(patients)
        self.m = len(doctors)
        self.n_nests = n_nests
        self.pa = pa
        self.alpha = alpha
        self.max_iter = max_iter
        random.seed(seed)
        np.random.seed(seed)

    def decode_schedule(self, nest: np.ndarray) -> List[List[Patient]]:
        queues: List[List[Tuple[float, Patient]]] = [[] for _ in range(self.m)]
        for idx, val in enumerate(nest):
            clipped = float(np.clip(val, 0.0, self.m - 1e-6))
            doc_id = int(math.floor(clipped))
            order_key = clipped - doc_id
            queues[doc_id].append((order_key, self.patients[idx]))

        return [
            [p for _, p in sorted(q, key=lambda item: item[0])] for q in queues
        ]

    def evaluate_cost(self, nest: np.ndarray) -> Tuple[float, float]:
        queues = self.decode_schedule(nest)
        total_weighted_wait = 0.0
        total_raw_wait = 0.0
        penalty = 0.0

        for d_idx, doc in enumerate(self.doctors):
            current_time = doc.shift_start
            for p in queues[d_idx]:
                start_time = max(current_time, p.arrival_time)
                wait_time = max(0.0, start_time - p.arrival_time)

                total_raw_wait += wait_time
                total_weighted_wait += p.urgency * wait_time
                current_time = start_time + p.service_time

            if current_time > doc.shift_end:
                penalty += 50.0 * (current_time - doc.shift_end)

        avg_wait = total_raw_wait / self.n
        return total_weighted_wait + penalty, avg_wait

    def random_nest(self) -> np.ndarray:
        nest = np.zeros(self.n)
        for idx, p in enumerate(self.patients):
            doc_id = random.randrange(self.m)
            base_order = (p.arrival_time / 120.0) + np.random.uniform(-0.1, 0.1)
            nest[idx] = doc_id + float(np.clip(base_order, 0.0, 0.9999))
        return nest

    def optimize(self) -> Tuple[np.ndarray, float, float]:
        nests = [self.random_nest() for _ in range(self.n_nests)]
        costs = [self.evaluate_cost(x)[0] for x in nests]

        best_idx = int(np.argmin(costs))
        best_nest = nests[best_idx].copy()
        best_cost = costs[best_idx]

        for _ in range(self.max_iter):
            k = random.randrange(self.n_nests)
            step = self.alpha * np.array([levy_flight() for _ in range(self.n)])
            new_nest = np.clip(nests[k] + step, 0.0, self.m - 1e-6)
            new_cost = self.evaluate_cost(new_nest)[0]

            j = random.randrange(self.n_nests)
            if new_cost < costs[j]:
                nests[j] = new_nest
                costs[j] = new_cost

            ranked_indices = np.argsort(costs)
            n_abandon = int(self.pa * self.n_nests)
            for idx in ranked_indices[-n_abandon:]:
                nests[idx] = self.random_nest()
                costs[idx] = self.evaluate_cost(nests[idx])[0]

            curr_best_idx = int(np.argmin(costs))
            if costs[curr_best_idx] < best_cost:
                best_cost = costs[curr_best_idx]
                best_nest = nests[curr_best_idx].copy()

        _, best_avg_wait = self.evaluate_cost(best_nest)
        return best_nest, best_cost, best_avg_wait


def evaluate_fcfs(
    patients: List[Patient], doctors: List[Doctor]
) -> Tuple[float, float]:
    sorted_patients = sorted(patients, key=lambda p: p.arrival_time)
    doc_available = [d.shift_start for d in doctors]
    total_weighted_wait = 0.0
    total_raw_wait = 0.0
    penalty = 0.0

    for p in sorted_patients:
        d_idx = int(np.argmin(doc_available))
        start_time = max(doc_available[d_idx], p.arrival_time)
        wait_time = max(0.0, start_time - p.arrival_time)

        total_raw_wait += wait_time
        total_weighted_wait += p.urgency * wait_time
        doc_available[d_idx] = start_time + p.service_time

    for d_idx, doc in enumerate(doctors):
        if doc_available[d_idx] > doc.shift_end:
            penalty += 50.0 * (doc_available[d_idx] - doc.shift_end)

    return total_weighted_wait + penalty, total_raw_wait / len(patients)


if __name__ == "__main__":
    doctors = [Doctor(did=0), Doctor(did=1), Doctor(did=2)]

    random.seed(10)
    patients = [
        Patient(
            pid=i + 1,
            arrival_time=random.randint(0, 90),
            service_time=random.randint(10, 25),
            urgency=random.choice([1.0, 1.0, 2.0, 4.0]),
        )
        for i in range(20)
    ]

    fcfs_cost, fcfs_avg_wait = evaluate_fcfs(patients, doctors)

    scheduler = CuckooHospitalScheduler(
        patients=patients,
        doctors=doctors,
        n_nests=40,
        pa=0.25,
        alpha=0.1,
        max_iter=1500,
    )
    best_nest, cs_cost, cs_avg_wait = scheduler.optimize()
    optimized_queues = scheduler.decode_schedule(best_nest)

    print(f"FCFS Baseline  -> Weighted Cost: {fcfs_cost:.2f} | Avg Wait: {fcfs_avg_wait:.2f} mins")
    print(f"Cuckoo Search  -> Weighted Cost: {cs_cost:.2f} | Avg Wait: {cs_avg_wait:.2f} mins\n")

    for d_idx, q in enumerate(optimized_queues):
        p_summary = [f"P{p.pid}(arr={p.arrival_time}, dur={p.service_time}, urg={p.urgency})" for p in q]
        print(f"Doctor {d_idx}: " + " -> ".join(p_summary))



output:
FCFS Baseline  -> Weighted Cost: 742.00 | Avg Wait: 20.95 mins
Cuckoo Search  -> Weighted Cost: 607.00 | Avg Wait: 22.70 mins

Doctor 0: P15(arr=17, dur=16, urg=2.0) -> P9(arr=53, dur=19, urg=2.0) -> P18(arr=60, dur=12, urg=2.0) -> P3(arr=59, dur=25, urg=2.0) -> P20(arr=52, dur=17, urg=1.0) -> P19(arr=64, dur=15, urg=1.0) -> P16(arr=68, dur=21, urg=1.0) -> P11(arr=84, dur=21, urg=1.0)
Doctor 1: P6(arr=9, dur=17, urg=2.0) -> P17(arr=40, dur=24, urg=4.0) -> P12(arr=58, dur=17, urg=4.0) -> P1(arr=73, dur=11, urg=4.0) -> P5(arr=66, dur=25, urg=2.0) -> P13(arr=78, dur=22, urg=1.0)
Doctor 2: P7(arr=5, dur=23, urg=1.0) -> P10(arr=58, dur=15, urg=2.0) -> P2(arr=61, dur=10, urg=1.0) -> P14(arr=74, dur=10, urg=1.0) -> P8(arr=77, dur=21, urg=4.0) -> P4(arr=83, dur=15, urg=1.0)

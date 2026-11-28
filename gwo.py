import numpy as np


class GWOSmartGridDispatch:
    def __init__(
        self,
        units,
        demand: float,
        n_wolves: int = 40,
        max_iter: int = 500,
        seed: int = 42,
    ):
        self.units = units
        self.demand = demand
        self.dim = len(units)
        self.n_wolves = n_wolves
        self.max_iter = max_iter
        self.p_min = np.array([u["p_min"] for u in units], dtype=float)
        self.p_max = np.array([u["p_max"] for u in units], dtype=float)
        self.a = np.array([u["a"] for u in units], dtype=float)
        self.b = np.array([u["b"] for u in units], dtype=float)
        self.c = np.array([u["c"] for u in units], dtype=float)
        np.random.seed(seed)

    def fitness(self, power: np.ndarray) -> float:
        gen_cost = np.sum(self.a * (power ** 2) + self.b * power + self.c)
        mismatch = abs(np.sum(power) - self.demand)
        penalty = 1000.0 * mismatch
        return float(gen_cost + penalty)

    def optimize(self):
        wolves = np.random.uniform(self.p_min, self.p_max, size=(self.n_wolves, self.dim))

        alpha_pos = np.zeros(self.dim)
        alpha_score = float("inf")

        beta_pos = np.zeros(self.dim)
        beta_score = float("inf")

        delta_pos = np.zeros(self.dim)
        delta_score = float("inf")

        for t in range(self.max_iter):
            for i in range(self.n_wolves):
                wolves[i] = np.clip(wolves[i], self.p_min, self.p_max)
                score = self.fitness(wolves[i])

                if score < alpha_score:
                    delta_score, delta_pos = beta_score, beta_pos.copy()
                    beta_score, beta_pos = alpha_score, alpha_pos.copy()
                    alpha_score, alpha_pos = score, wolves[i].copy()
                elif score < beta_score:
                    delta_score, delta_pos = beta_score, beta_pos.copy()
                    beta_score, beta_pos = score, wolves[i].copy()
                elif score < delta_score:
                    delta_score, delta_pos = score, wolves[i].copy()

            a_param = 2.0 - t * (2.0 / self.max_iter)

            for i in range(self.n_wolves):
                r1, r2 = np.random.rand(self.dim), np.random.rand(self.dim)
                A1 = 2.0 * a_param * r1 - a_param
                C1 = 2.0 * r2
                D_alpha = np.abs(C1 * alpha_pos - wolves[i])
                X1 = alpha_pos - A1 * D_alpha

                r1, r2 = np.random.rand(self.dim), np.random.rand(self.dim)
                A2 = 2.0 * a_param * r1 - a_param
                C2 = 2.0 * r2
                D_beta = np.abs(C2 * beta_pos - wolves[i])
                X2 = beta_pos - A2 * D_beta

                r1, r2 = np.random.rand(self.dim), np.random.rand(self.dim)
                A3 = 2.0 * a_param * r1 - a_param
                C3 = 2.0 * r2
                D_delta = np.abs(C3 * delta_pos - wolves[i])
                X3 = delta_pos - A3 * D_delta

                wolves[i] = np.clip((X1 + X2 + X3) / 3.0, self.p_min, self.p_max)

        return alpha_pos, alpha_score


if __name__ == "__main__":
    grid_units = [
        {"name": "Solar Farm 1",    "p_min": 0.0,  "p_max": 120.0, "a": 0.001, "b": 1.2, "c": 10.0},
        {"name": "Wind Turbine 2",  "p_min": 0.0,  "p_max": 100.0, "a": 0.002, "b": 1.5, "c": 15.0},
        {"name": "Thermal Gen 3",   "p_min": 50.0, "p_max": 250.0, "a": 0.008, "b": 6.5, "c": 80.0},
        {"name": "Thermal Gen 4",   "p_min": 40.0, "p_max": 200.0, "a": 0.010, "b": 7.2, "c": 95.0},
    ]

    total_demand = 400.0

    gwo = GWOSmartGridDispatch(
        units=grid_units,
        demand=total_demand,
        n_wolves=50,
        max_iter=800,
    )
    best_dispatch, min_cost = gwo.optimize()

    print(f"Target Grid Demand : {total_demand:.2f} MW")
    print(f"Total Generated    : {np.sum(best_dispatch):.2f} MW")
    print(f"Minimum Grid Cost  : ${min_cost:.2f}/hr\n")

    for unit, power in zip(grid_units, best_dispatch):
        print(f"{unit['name']:<16}: {power:6.2f} MW  (Limits: {unit['p_min']}-{unit['p_max']} MW)")


output:
Target Grid Demand : 400.00 MW
Total Generated    : 400.00 MW
Minimum Grid Cost  : $1894.18/hr

Solar Farm 1    : 120.00 MW  (Limits: 0.0-120.0 MW)
Wind Turbine 2  : 100.00 MW  (Limits: 0.0-100.0 MW)
Thermal Gen 3   : 130.43 MW  (Limits: 50.0-250.0 MW)
Thermal Gen 4   :  49.57 MW  (Limits: 40.0-200.0 MW)

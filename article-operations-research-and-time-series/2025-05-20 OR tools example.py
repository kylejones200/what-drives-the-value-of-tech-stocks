"""Generated from Jupyter notebook: 2025-05-20 OR tools example"""

import numpy as np
import pandas as pd


def parameters() -> None:
    demand = [20, 30, 40, 35, 25]
    holding_cost = 2
    order_cost = 50
    try:
        from ortools.linear_solver import pywraplp

        solver = pywraplp.Solver.CreateSolver("SCIP")
        if solver is None:
            raise RuntimeError("OR-Tools solver unavailable")
        order = [solver.BoolVar(f"order_{t}") for t in range(len(demand))]
        inventory = [
            solver.IntVar(0, 100, f"inventory_{t}") for t in range(len(demand))
        ]
        solver.Add(inventory[0] == 0)
        for t in range(1, len(demand)):
            solver.Add(inventory[t] == inventory[t - 1] + 100 * order[t] - demand[t])
        total_cost = sum(
            order_cost * order[t] + holding_cost * inventory[t]
            for t in range(len(demand))
        )
        solver.Minimize(total_cost)
        status = solver.Solve()
        if status == pywraplp.Solver.OPTIMAL:
            print("Optimal solution found!")
            for t in range(len(demand)):
                print(
                    f"Day {t + 1}: Order = {order[t].solution_value()}, "
                    f"Inventory = {inventory[t].solution_value()}"
                )
        else:
            print("No optimal solution found.")
    except ImportError:
        inventory = 0
        total = 0
        for t, d in enumerate(demand):
            if inventory < d:
                total += order_cost
                inventory += 100
            inventory -= d
            total += holding_cost * inventory
        print(f"Greedy inventory plan total cost: {total}")


def generate_synthetic_time_series_data() -> None:
    np.random.seed(42)
    n_samples = 100
    n_timestamps = 50
    class_0 = np.random.normal(0, 1, (n_samples // 2, n_timestamps))
    class_1 = np.random.normal(2, 1, (n_samples // 2, n_timestamps))
    X = np.vstack((class_0, class_1))
    y = np.array([0] * (n_samples // 2) + [1] * (n_samples // 2))
    df = pd.DataFrame(X)
    df["label"] = y
    print(df.head())
    acc = (y[:20] == (X[:20].mean(axis=1) > 0).astype(int)).mean()
    print(f"Baseline time-series classifier accuracy (sample): {acc:.2f}")


def main() -> None:
    parameters()
    generate_synthetic_time_series_data()


if __name__ == "__main__":
    main()

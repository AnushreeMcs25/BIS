from concurrent.futures import ThreadPoolExecutor
import numpy as np

CYCLE_TIME = 120.0
ARRIVAL_RATES = np.array([0.25, 0.35, 0.20, 0.40, 0.30])
SATURATION_RATES = np.array([0.50, 0.55, 0.45, 0.60, 0.50])


def objective_function(green_times):
  total_delay = 0.0
  for i in range(len(green_times)):
    g = green_times[i]
    q = ARRIVAL_RATES[i]
    s = SATURATION_RATES[i]

    effective_green_ratio = g / CYCLE_TIME
    degree_of_saturation = q / (effective_green_ratio * s)

    if degree_of_saturation >= 0.95:
      total_delay += 10000.0 * degree_of_saturation
    else:
      uniform_delay = (CYCLE_TIME * (1 - effective_green_ratio) ** 2) / (
          2 * (1 - effective_green_ratio * degree_of_saturation)
      )
      overflow_delay = (degree_of_saturation**2) / (
          2 * q * (1 - degree_of_saturation)
      )
      total_delay += (uniform_delay + overflow_delay) * q

  return total_delay


def get_neighbors(grid_pos, grid_fit, r, c, rows, cols, neighborhood="MOORE"):
  if neighborhood == "VON_NEUMANN":
    offsets = [(-1, 0), (1, 0), (0, -1), (0, 1)]
  else:
    offsets = [
        (-1, -1),
        (-1, 0),
        (-1, 1),
        (0, -1),
        (0, 1),
        (1, -1),
        (1, 0),
        (1, 1),
    ]

  best_fit = float("inf")
  best_pos = None

  for dr, dc in offsets:
    nr, nc = (r + dr) % rows, (c + dc) % cols
    if grid_fit[nr, nc] < best_fit:
      best_fit = grid_fit[nr, nc]
      best_pos = grid_pos[nr, nc]

  return best_pos, best_fit


def update_single_cell(args):
  r, c, grid_pos, grid_fit, rows, cols, bounds, mutation_rate, neighborhood = (
      args
  )

  current_pos = grid_pos[r, c]
  current_fit = grid_fit[r, c]

  best_neighbor_pos, best_neighbor_fit = get_neighbors(
      grid_pos, grid_fit, r, c, rows, cols, neighborhood
  )

  if best_neighbor_fit < current_fit:
    alpha = np.random.uniform(0.3, 0.7)
    new_pos = alpha * current_pos + (1 - alpha) * best_neighbor_pos
  else:
    new_pos = current_pos.copy()

  if np.random.rand() < mutation_rate:
    mutation = np.random.normal(0, 2.0, size=len(current_pos))
    new_pos += mutation

  new_pos = np.clip(new_pos, bounds[0], bounds[1])
  new_fit = objective_function(new_pos)

  if new_fit < current_fit:
    return r, c, new_pos, new_fit
  else:
    return r, c, current_pos, current_fit


def parallel_cellular_traffic_optimizer():
  rows, cols = 15, 15
  num_intersections = 5
  bounds = (15.0, 90.0)
  max_iterations = 200
  neighborhood = "MOORE"
  mutation_rate = 0.2
  num_workers = 4

  grid_pos = np.random.uniform(
      bounds[0], bounds[1], size=(rows, cols, num_intersections)
  )
  grid_fit = np.full((rows, cols), float("inf"))

  for r in range(rows):
    for c in range(cols):
      grid_fit[r, c] = objective_function(grid_pos[r, c])

  min_idx = np.unravel_index(np.argmin(grid_fit), grid_fit.shape)
  global_best_fit = grid_fit[min_idx]
  global_best_pos = grid_pos[min_idx].copy()

  with ThreadPoolExecutor(max_workers=num_workers) as executor:
    for iteration in range(1, max_iterations + 1):
      next_grid_pos = np.empty_like(grid_pos)
      next_grid_fit = np.empty_like(grid_fit)

      tasks = [
          (
              r,
              c,
              grid_pos,
              grid_fit,
              rows,
              cols,
              bounds,
              mutation_rate,
              neighborhood,
          )
          for r in range(rows)
          for c in range(cols)
      ]

      results = executor.map(update_single_cell, tasks)

      for r, c, updated_pos, updated_fit in results:
        next_grid_pos[r, c] = updated_pos
        next_grid_fit[r, c] = updated_fit

      grid_pos = next_grid_pos
      grid_fit = next_grid_fit

      min_idx = np.unravel_index(np.argmin(grid_fit), grid_fit.shape)
      if grid_fit[min_idx] < global_best_fit:
        global_best_fit = grid_fit[min_idx]
        global_best_pos = grid_pos[min_idx].copy()

      if iteration % 40 == 0 or iteration == 1:
        print(
            f"Iteration {iteration:3d} | Min Network Delay:"
            f" {global_best_fit:.2f} veh-sec"
        )

  print("\n--- Traffic Signal Optimization Complete ---")
  print(
      f"Minimum Total Network Delay : {global_best_fit:.2f} vehicle-seconds"
      " per cycle"
  )
  print(
      "Optimal Green Times (sec)   :"
      f" {np.round(global_best_pos, 2)} (out of {CYCLE_TIME}s cycle)"
  )


if __name__ == "__main__":
  parallel_cellular_traffic_optimizer()


output:

Iteration   1 | Min Network Delay: 15140.79 veh-sec
Iteration  40 | Min Network Delay: 25.58 veh-sec
Iteration  80 | Min Network Delay: 22.78 veh-sec
Iteration 120 | Min Network Delay: 22.78 veh-sec
Iteration 160 | Min Network Delay: 22.78 veh-sec
Iteration 200 | Min Network Delay: 22.78 veh-sec

--- Traffic Signal Optimization Complete ---
Minimum Total Network Delay : 22.78 vehicle-seconds per cycle
Optimal Green Times (sec)   : [90. 90. 90. 90. 90.] (out of 120.0s cycle)

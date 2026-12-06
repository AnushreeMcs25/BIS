import random
import math
from collections import deque

FUNCTIONS = {
    '+': (2, lambda a, b: a + b),
    '-': (2, lambda a, b: a - b),
    '*': (2, lambda a, b: a * b),
    '/': (2, lambda a, b: a / b if abs(b) > 1e-6 else 1.0)
}
TERMINALS = ['x', '1.0', '2.0']
MAX_ARITY = 2

class Node:
    def __init__(self, symbol):
        self.symbol = symbol
        self.children = []

def generate_chromosome(head_length, tail_length):
    head_pool = list(FUNCTIONS.keys()) + TERMINALS
    head = [random.choice(head_pool) for _ in range(head_length)]
    tail = [random.choice(TERMINALS) for _ in range(tail_length)]
    return head + tail

def express_gene(chromosome):
    root = Node(chromosome[0])
    queue = deque([root])
    idx = 1

    while queue and idx < len(chromosome):
        current = queue.popleft()
        if current.symbol in FUNCTIONS:
            arity, _ = FUNCTIONS[current.symbol]
            for _ in range(arity):
                if idx < len(chromosome):
                    child = Node(chromosome[idx])
                    current.children.append(child)
                    queue.append(child)
                    idx += 1
    return root

def evaluate_tree(node, x_val):
    if node.symbol in FUNCTIONS:
        _, func = FUNCTIONS[node.symbol]
        args = [evaluate_tree(child, x_val) for child in node.children]
        return func(*args)
    elif node.symbol == 'x':
        return x_val
    else:
        return float(node.symbol)

def format_expression(node):
    if node.symbol in FUNCTIONS:
        left = format_expression(node.children[0])
        right = format_expression(node.children[1])
        return f"({left} {node.symbol} {right})"
    return node.symbol

def objective_function(tree, dataset):
    total_error = 0.0
    for x_val, target_y in dataset:
        try:
            pred_y = evaluate_tree(tree, x_val)
            total_error += (pred_y - target_y) ** 2
        except OverflowError:
            return float('inf')
    return total_error / len(dataset)

def tournament_selection(population, fitnesses, k=3):
    selected_indices = random.sample(range(len(population)), k)
    best_idx = min(selected_indices, key=lambda idx: fitnesses[idx])
    return population[best_idx][:]

def one_point_crossover(parent1, parent2):
    point = random.randint(1, len(parent1) - 1)
    offspring1 = parent1[:point] + parent2[point:]
    offspring2 = parent2[:point] + parent1[point:]
    return offspring1, offspring2

def mutate(chromosome, mutation_rate, head_length):
    head_pool = list(FUNCTIONS.keys()) + TERMINALS
    for i in range(len(chromosome)):
        if random.random() < mutation_rate:
            if i < head_length:
                chromosome[i] = random.choice(head_pool)
            else:
                chromosome[i] = random.choice(TERMINALS)
    return chromosome

def gene_expression_algorithm():
    dataset = [(x, x**2 + x + 1) for x in range(-10, 11)]

    pop_size = 100
    head_length = 6
    tail_length = head_length * (MAX_ARITY - 1) + 1
    max_generations = 300
    crossover_rate = 0.7
    mutation_rate = 0.1

    population = [generate_chromosome(head_length, tail_length) for _ in range(pop_size)]
    best_chromosome = None
    best_tree = None
    best_fitness = float('inf')

    for gen in range(1, max_generations + 1):
        fitnesses = []
        for chrom in population:
            tree = express_gene(chrom)
            fit = objective_function(tree, dataset)
            fitnesses.append(fit)

            if fit < best_fitness:
                best_fitness = fit
                best_chromosome = chrom[:]
                best_tree = tree

        if gen % 50 == 0 or gen == 1:
            print(f"Generation {gen:3d} | Best MSE: {best_fitness:.6f}")

        if best_fitness < 1e-6:
            print(f"Converged early at generation {gen}!")
            break

        next_population = [best_chromosome[:]]

        while len(next_population) < pop_size:
            p1 = tournament_selection(population, fitnesses)
            p2 = tournament_selection(population, fitnesses)

            if random.random() < crossover_rate:
                c1, c2 = one_point_crossover(p1, p2)
            else:
                c1, c2 = p1, p2

            c1 = mutate(c1, mutation_rate, head_length)
            c2 = mutate(c2, mutation_rate, head_length)

            next_population.append(c1)
            if len(next_population) < pop_size:
                next_population.append(c2)

        population = next_population

    print("\n--- Optimization Complete ---")
    print(f"Best Genetic Sequence : {' '.join(best_chromosome)}")
    print(f"Expressed Equation    : {format_expression(best_tree)}")
    print(f"Optimal MSE Fitness   : {best_fitness:.8f}")

if __name__ == "__main__":
    gene_expression_algorithm()



output:

Generation   1 | Best MSE: 1.000000
Converged early at generation 8!

--- Optimization Complete ---
Best Genetic Sequence : + + + + * - 1.0 x 1.0 x x 1.0 2.0
Expressed Equation    : (((x + 1.0) + (x * x)) + ((1.0 - 2.0) + 1.0))
Optimal MSE Fitness   : 0.00000000

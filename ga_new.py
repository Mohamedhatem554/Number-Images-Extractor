import numpy as np
from nn import NeuralNet, random_flat
from multiprocessing import Pool

_WORKERS = {}

def _init_worker(nn, X, y):
    _WORKERS["nn"] = nn
    _WORKERS["X"] = X
    _WORKERS["y"] = y

def random_chromosome(rng, nn):
    return rng.normal(0, 0.1, size=nn.flat_size)

def evaluate(flat, nn, X, y):
    return nn.accuracy(X, y, flat)

def _evaluate_tasks(flat):
    return _WORKERS["nn"].accuracy(_WORKERS["X"], _WORKERS["y"], flat)

def select_roulette(pop, fit, rng, index=None):
    fit = np.asarray(fit, dtype=float)
    order = np.argsort(fit)
    ranks = np.empty(len(fit))
    ranks[order] = np.arange(1, len(fit) + 1)

    probs = ranks / ranks.sum()
    if index is None:
        idx = rng.choice(len(pop), p=probs)
    else:
        p = probs.copy()
        p[index] = 0
        p /= p.sum()
        idx = rng.choice(len(pop), p=p)

    return pop[idx].copy(), idx

def crossover(p1, p2, rng, nn, f1, f2):
    c = p1.copy()
    W1_end = nn.input_dim * nn.hidden_dim
    b1_end = W1_end + nn.hidden_dim
    W2_end = b1_end + nn.hidden_dim * nn.output_dim
    b2_end = W2_end + nn.output_dim

    # --- W1: per-row, weighted by fitness (existing behavior) ---
    W1a = c[:W1_end].reshape(nn.input_dim, nn.hidden_dim)
    W1b = p2[:W1_end].reshape(nn.input_dim, nn.hidden_dim)
    p_swap = f2 / (f1 + f2 + 1e-9)
    row_mask = rng.random(nn.input_dim) < p_swap
    W1a[row_mask] = W1b[row_mask]
    c[:W1_end] = W1a.ravel()

    # --- b1: per-element, 50/50 ---
    b1_mask = rng.random(nn.hidden_dim) < 0.5
    c[W1_end:b1_end][b1_mask] = p2[W1_end:b1_end][b1_mask]

    # --- W2: per-row (each output neuron's hidden-weights), weighted ---
    W2a = c[b1_end:W2_end].reshape(nn.hidden_dim, nn.output_dim)
    W2b = p2[b1_end:W2_end].reshape(nn.hidden_dim, nn.output_dim)
    row_mask = rng.random(nn.hidden_dim) < p_swap
    W2a[row_mask] = W2b[row_mask]
    c[b1_end:W2_end] = W2a.ravel()

    # --- b2: per-element, 50/50 ---
    b2_mask = rng.random(nn.output_dim) < 0.5
    c[W2_end:b2_end][b2_mask] = p2[W2_end:b2_end][b2_mask]

    return c

def mutate(child, rng, best, rate=None, sigma=0.05, pull_prob=0.5):
    if rate is None or rate == 0:
        rate = 50.0 / child.size

    mask = rng.random(child.shape) < rate
    n = int(mask.sum())

    if n == 0:
        return child

    pull_mask = rng.random(n) < pull_prob

    alpha = rng.random(n) * 0.5
    delta = np.where(
        pull_mask,
        alpha * (best[mask] - child[mask]),
        rng.normal(0, sigma * 4, size=n),
    )
    child[mask] = child[mask] + delta + rng.normal(0, sigma, size=n)
    return child

def run_ga(nn, X, y, pop_size, generations, elite, mut_rate, patience, seed, on_generation):
    rng = np.random.default_rng(seed=seed)
    population = [random_chromosome(rng, nn) for _ in range(pop_size)]
    history, best_ever, stale = [], None, 0

    with Pool(initializer=_init_worker, initargs=(nn, X, y)) as pool:
        for gen in range(generations):
            # fits = [evaluate(chromosome, nn, X, y) for chromosome in population]
            # fits = pool.starmap(evaluate, [(chromosome, nn, X, y) for chromosome in population])
            fits = pool.map(_evaluate_tasks, population)

            best_idx = np.argmax(fits)
            history.append({
                "gen": gen,
                "best": float(max(fits)),
                "mean": float(np.mean(fits)),
                "std":  float(np.std(fits)),
            })

            on_generation(history[-1], population[best_idx].copy())

            if best_ever is None or best_ever[0] + 1e-9 < max(fits):
                best_ever = (max(fits), population[best_idx].copy())
                stale = 0
            else:
                stale += 1
                if stale >= patience:
                    break

            next_generation = [population[i].copy() for i in np.flip(np.argsort(fits))[:elite]]
            while len(next_generation) < pop_size:
                p1, i1 = select_roulette(population, fits, rng)
                p2, i2 = select_roulette(population, fits, rng, i1)

                f1, f2 = fits[i1], fits[i2]

                if (len(next_generation) + 1 < pop_size):
                    child1 = crossover(p1, p2, rng, nn, f1, f2)
                    child2 = crossover(p2, p1, rng, nn, f2, f1)

                    child1 = mutate(child1, rng, best=best_ever[1], rate=mut_rate)
                    child2 = mutate(child2, rng, best=best_ever[1], rate=mut_rate)

                    next_generation.append(child1)
                    next_generation.append(child2)
                else:
                    child = crossover(p1, p2, rng, nn, f1, f2)
                    next_generation.append(mutate(child, rng, best=best_ever[1], rate=mut_rate))

            population = next_generation

    return (best_ever[1], history)

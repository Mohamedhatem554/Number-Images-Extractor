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

def crossover(parent1, parent2, rng, nn, fit1, fit2):
    child = parent1.copy()
    W1_size = nn.input_dim * nn.hidden_dim
    W1_first = child[:W1_size].reshape(nn.input_dim, nn.hidden_dim)
    W1_second = parent2[:W1_size].reshape(nn.input_dim, nn.hidden_dim)

    p = fit2 / (fit1 + fit2 + 1e-9)
    row_mask = rng.random(nn.input_dim) < p

    W1_first[row_mask] = W1_second[row_mask]
    child[:W1_size] = W1_first.ravel()

    return child

def mutate(child, rng, best, rate=None, sigma=0.05):
    if rate is None or rate == 0:
        rate = 50.0 / child.size

    mask = rng.random(child.shape) < rate
    n = int(mask.sum())

    if n == 0:
        return child

    alpha = rng.random(n) * 0.5
    child[mask] = child[mask] + alpha * (best[mask] - child[mask]) + rng.normal(0, sigma, size=n)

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
            # The Error

            # Loading digits data...
            # Train: (1000, 784), Test: (10000, 784)
            # Evolving a network with 50890 weights...
            # multiprocessing.pool.RemoteTraceback: 
            # """
            # Traceback (most recent call last):
            # File "/usr/lib/python3.14/multiprocessing/pool.py", line 125, in worker
            #     result = (True, func(*args, **kwds))
            #                     ~~~~^^^^^^^^^^^^^^^
            # File "/usr/lib/python3.14/multiprocessing/pool.py", line 51, in starmapstar
            #     return list(itertools.starmap(args[0], args[1]))
            # TypeError: _evaluate_tasks() takes 1 positional argument but 50890 were given
            # """

            # The above exception was the direct cause of the following exception:

            # Traceback (most recent call last):
            # File "/mnt/driveD/Courses/GA/ga_nn_project/./run_ga_digits.py", line 50, in <module>
            #     main()
            #     ~~~~^^
            # File "/mnt/driveD/Courses/GA/ga_nn_project/./run_ga_digits.py", line 24, in main
            #     best_flat, history = run_ga(
            #                         ~~~~~~^
            #         nn, X_tr, y_tr,
            #         ^^^^^^^^^^^^^^^
            #     ...<6 lines>...
            #         on_generation=on_gen,
            #         ^^^^^^^^^^^^^^^^^^^^^
            #     )
            #     ^
            # File "/mnt/driveD/Courses/GA/ga_nn_project/ga_new.py", line 76, in run_ga
            #     fits = pool.starmap(_evaluate_tasks, population)
            # File "/usr/lib/python3.14/multiprocessing/pool.py", line 375, in starmap
            #     return self._map_async(func, iterable, starmapstar, chunksize).get()
            #         ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~^^
            # File "/usr/lib/python3.14/multiprocessing/pool.py", line 774, in get
            #     raise self._value
            # TypeError: _evaluate_tasks() takes 1 positional argument but 50890 were given


            best_idx = np.argmax(fits)
            history.append({
                "gen": gen,
                "best": max(fits),
                "mean": float(np.mean(fits))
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

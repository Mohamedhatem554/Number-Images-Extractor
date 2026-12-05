import copy
import time
import numpy as np
from nn import NeuralNet, random_flat

def random_chromosome(rng, nn):
    return random_flat(rng, nn)

class Evaluator:
    def __init__(self, nn, X, y):
        self.nn, self.X, self.y = nn, X, y
        self.n_trainings = 0

    def __call__(self, flat):
        acc = self.nn.accuracy(self.X, self.y, flat)
        return {
            "fitness": acc,
            "acc": acc,
            "val_acc": acc,
            "params": self.nn.flat_size,
            "time": 0.0
        }

def tournament(pop, fit, rng, k=3):
    idx = rng.choice(len(pop), k, replace=False)
    return pop[max(idx, key=lambda i: fit[i])].copy()

def crossover(parent1, parent2, rng):
    mask = rng.random(parent1.shape) < 0.5
    return np.where(mask, parent1, parent2)

def mutate(child, rng, rate=0.1, sigma=0.1):
    noise = rng.normal(0, sigma, size=child.shape)
    mask = rng.random(child.shape) < rate
    return child + noise * mask

def run_ga(nn, evaluate, pop_size=20, generations=15, elite=2, mut_rate=0.1, patience=5, seed=0, verbose=True, on_generation=None):
    rng = np.random.default_rng(seed)
    pop = [random_chromosome(rng, nn) for _ in range(pop_size)]
    history, best_ever, stale = [], None, 0
    for gen in range(generations):
        res = [evaluate(c) for c in pop]
        fit = [r["fitness"] for r in res]
        order = np.argsort(fit)[::-1]
        best = pop[order[0]]
        history.append({"gen": gen, "best": max(fit), "mean": float(np.mean(fit)), "best_val_acc": res[order[0]]["acc"], "evals": evaluate.n_trainings})
        if on_generation is not None:
            on_generation(history[-1], copy.deepcopy(best), res[order[0]])
        if verbose:
            print(f"gen {gen:2d} best={max(fit):.4f} mean={np.mean(fit):.4f} " f"val_acc={res[order[0]]['acc']:.4f} params={res[order[0]]['params']} evals={evaluate.n_trainings}")
        if best_ever is None or max(fit) > best_ever[0] + 1e-9:
            best_ever, stale = (max(fit), copy.deepcopy(best)), 0
        else:
            stale += 1
            if stale >= patience:
                if verbose: print("early stop")
                break
        nxt = [copy.deepcopy(pop[i]) for i in order[:elite]]
        while len(nxt) < pop_size:
            child = crossover(tournament(pop, fit, rng), tournament(pop, fit, rng), rng)
            nxt.append(mutate(child, rng, mut_rate))
        pop = nxt
    return best_ever[1], history

def run_random_search(evaluate, budget, seed=0):
    rng = np.random.default_rng(seed)
    best, best_f, history = None, -1e9, []
    for i in range(budget):
        c = random_chromosome(rng)
        f = evaluate(c)["fitness"]
        if f > best_f:
            best, best_f = c, f
        history.append(best_f)
    return best, history

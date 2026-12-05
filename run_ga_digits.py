import json
import time
import numpy as np
from data_digits import load_dataset
from digits_model import make_digits_net, save_best_flat
from ga_new import run_ga

def main():
    types = ["sklearn", "uci", "mnist"]
    choose = types[2]
    print("Loading digits data...")
    data, shape = load_dataset(choose)
    X_tr, y_tr = data["train"]
    X_te, y_te = data["test"]
    print(f"Train: {X_tr.shape}, Test: {X_te.shape}")

    nn = make_digits_net(input_dim=shape[0] * shape[1])
    print(f"Evolving a network with {nn.flat_size} weights...")

    t0 = time.time()

    def on_gen(entry, chrom):
        if entry["gen"] % 5 == 0 or entry["gen"] == 0:
            print(f"gen {entry['gen']:3d}  best={entry['best']:.4f}  mean={entry['mean']:.4f}  std={entry['std']}  ({time.time()-t0:.0f}s)")

    best_flat, history = run_ga(
        nn, X_tr, y_tr,
        pop_size=200,
        generations=800,
        elite=20,
        mut_rate=None,
        patience=500,
        seed=0,
        on_generation=on_gen,
    )

    tr_acc = nn.accuracy(X_tr, y_tr, best_flat)
    te_acc = nn.accuracy(X_te, y_te, best_flat)
    te_loss = nn.loss(X_te, y_te, best_flat)

    print(f"\nFinished in {time.time()-t0:.1f}s")
    print(f"TRAIN acc {tr_acc:.3f} | TEST acc {te_acc:.3f} | TEST loss {te_loss:.3f}")

    save_best_flat(best_flat, choose, shape)
    with open("history_digits.json", "w") as f:
        json.dump(history, f, indent=2)

    print(f"Saved best_flat_{choose}_({shape[0]}x{shape[1]}).npy and history_digits.json")
    print("You can now click 'Reload evolved model' in the GUI.")

if __name__ == "__main__":
    main()
import os
import numpy as np
from nn import NeuralNet

# INPUT_DIM, HIDDEN_DIM, OUTPUT_DIM = 1024, 64, 10
# FLAT_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "best_flat_digits.npy")

def make_digits_net(input_dim, hidden_dim=64, output_dim=10):
    return NeuralNet(input_dim, hidden_dim, output_dim)

def save_best_flat(flat, dataset_name, shape):
    np.save(f"best_flat_{dataset_name}_({shape[0]}x{shape[1]}).npy", flat)

def load_best_flat(dataset_name, shape):
    if not os.path.exists(f"best_flat_{dataset_name}_({shape[0]}x{shape[1]}).npy"):
        return None
    return np.load(f"best_flat_{dataset_name}_({shape[0]}x{shape[1]}).npy")
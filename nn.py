import numpy as np

class NeuralNet:
    def __init__(self, input_dim, hidden_dim, output_dim):
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim

    @property
    def flat_size(self):
        return (self.input_dim * self.hidden_dim
                + self.hidden_dim
                + self.hidden_dim * self.output_dim
                + self.output_dim)

    def unpack(self, flat):
        i = 0
        n = self.input_dim * self.hidden_dim

        W1 = flat[i:i+n].reshape(self.input_dim, self.hidden_dim)
        i += n
        b1 = flat[i:i+self.hidden_dim]
        i += self.hidden_dim

        n = self.hidden_dim * self.output_dim
        W2 = flat[i:i+n].reshape(self.hidden_dim, self.output_dim); 
        i += n
        b2 = flat[i:i+self.output_dim]

        return W1, b1, W2, b2

    def pack(self, W1, b1, W2, b2):
        return np.concatenate([W1.ravel(), b1.ravel(), W2.ravel(), b2.ravel()])

    def forward(self, x, flat):
        W1, b1, W2, b2 = self.unpack(flat)

        z1 = x @ W1 + b1
        h = np.maximum(0, z1)
        z2 = h @ W2 + b2

        z2 = z2 - z2.max(axis=-1, keepdims=True)
        e = np.exp(z2)
        prob = e / e.sum(axis=-1, keepdims=True)

        return prob

    def predict(self, X, flat):
        return self.forward(X, flat).argmax(axis=-1)

    def accuracy(self, X, y, flat):
        pred = self.predict(X, flat)
        return float((pred == y).mean())

    def loss(self, X, y, flat):
        FALL = 1e-12
        prob = self.forward(X, flat)

        rows = np.arange(len(y))
        cols = y

        return float(-np.log(prob[rows, cols] + FALL).mean())

def random_flat(rng, nn):
    return rng.normal(0, 0.1, size=nn.flat_size)
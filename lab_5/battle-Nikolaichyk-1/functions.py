import numpy as np

def rastrigin(x):
    return 20 + np.sum(x ** 2 - 10 * np.cos(2 * np.pi * x))


if __name__ == "__main__":
    print(rastrigin(np.array([0.0, 0.0])))
    print(rastrigin(np.array([1.0, 1.0])))

import numpy as np

class AdalineClassifier:
    """
    Adaline (Adaptive Linear Neuron) Classifier.
    Implemented from scratch using the Delta Rule with Stochastic Gradient Descent (SGD) and shuffling.
    """
    def __init__(self, learning_rate=0.001, epochs=50, random_state=42):
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.random_state = random_state
        self.weights = None
        self.bias = None
        self.cost_ = []

    def fit(self, X, y):
        """
        Fit training data.
        
        Parameters
        ----------
        X : {array-like}, shape = [n_samples, n_features]
            Training vectors.
        y : array-like, shape = [n_samples]
            Target values (0 or 1).
        """
        rgen = np.random.RandomState(self.random_state)
        # Initialize weights to small random numbers
        self.weights = rgen.normal(loc=0.0, scale=0.01, size=X.shape[1])
        self.bias = 0.0
        self.cost_ = []

        # Convert target labels from {0, 1} to {-1, 1}
        y_mapped = np.where(y == 0, -1, 1)

        for _ in range(self.epochs):
            # Shuffle training data at each epoch for SGD
            indices = np.arange(X.shape[0])
            rgen.shuffle(indices)
            X_shuffled = X[indices]
            y_shuffled = y_mapped[indices]
            
            epoch_cost = 0.0
            for xi, yi in zip(X_shuffled, y_shuffled):
                # Calculate activation
                output = np.dot(xi, self.weights) + self.bias
                error = yi - output
                # Update weights and bias based on individual sample error (Delta Rule)
                self.weights += self.learning_rate * xi * error
                self.bias += self.learning_rate * error
                epoch_cost += error ** 2
            
            # Average cost for the epoch (scaled by 2 * n_samples)
            avg_cost = epoch_cost / (2.0 * X.shape[0])
            self.cost_.append(avg_cost)
            
        return self

    def net_input(self, X):
        """Calculate net input"""
        return np.dot(X, self.weights) + self.bias

    def activation(self, X):
        """Compute linear activation (identity function)"""
        return self.net_input(X)

    def predict(self, X):
        """Return class label after unit step"""
        # Threshold: if activation >= 0.0, predict class 1, else class 0
        return np.where(self.activation(X) >= 0.0, 1, 0)


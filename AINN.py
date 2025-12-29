import numpy as np

np.random.seed(42)

def generate_two_moons_dataset(num_samples=400, noise=0.1): #function to generate dataset of two moons
    """
    Generate a two-moons dataset (non-linearly separable)
    """
    num_samples_per_class = num_samples // 2  # samples per moon

    # Angles for moon shapes
    angles = np.random.rand(num_samples_per_class) * np.pi #generate random angles

    # First moon (upper)
    x1 = np.cos(angles)
    y1 = np.sin(angles)

    # Second moon (lower, shifted)
    x2 = 1 - np.cos(angles)
    y2 = -np.sin(angles) - 0.5

    # Stack points
    features = np.vstack([
        np.c_[x1, y1],
        np.c_[x2, y2]
    ])

    # Add Gaussian noise
    features += noise * np.random.randn(*features.shape)

    # Labels: first moon → 0, second moon → 1
    labels = np.array([0] * num_samples_per_class + [1] * num_samples_per_class)

    return features, labels


# Generate dataset
features, labels = generate_two_moons_dataset(400, noise=0.1)

num_classes = 2  # two classes
one_hot_labels = np.eye(num_classes)[labels]  # one-hot encoding


# =========================
# ACTIVATION FUNCTIONS
# =========================
def relu(x):
    """ReLU activation function"""
    return np.maximum(0, x)


def relu_derivative(x):
    """Derivative of ReLU"""
    return (x > 0).astype(float)


def softmax(logits):
    """Softmax activation for output layer"""
    shifted_logits = logits - np.max(logits, axis=1, keepdims=True)
    exp_logits = np.exp(shifted_logits)
    probabilities = exp_logits / np.sum(exp_logits, axis=1, keepdims=True)
    return probabilities


def cross_entropy_loss(true_one_hot, predicted_probs):
    """Cross-entropy loss"""
    eps = 1e-9
    log_probs = np.log(predicted_probs + eps)
    per_sample_loss = -np.sum(true_one_hot * log_probs, axis=1)
    return np.mean(per_sample_loss)


# =========================
# SIMPLE NEURAL NETWORK
# =========================
class SimpleNeuralNetwork:
    """Feedforward neural network with one hidden layer"""

    def __init__(self, input_size, hidden_size, output_size, learning_rate=0.01):
        self.learning_rate = learning_rate

        # Xavier initialization
        self.weights_input_hidden = (
            np.random.randn(input_size, hidden_size) / np.sqrt(input_size)
        )
        self.bias_hidden = np.zeros((1, hidden_size))

        self.weights_hidden_output = (
            np.random.randn(hidden_size, output_size) / np.sqrt(hidden_size)
        )
        self.bias_output = np.zeros((1, output_size))

    def forward(self, inputs):
        """Forward pass"""
        self.hidden_linear = inputs @ self.weights_input_hidden + self.bias_hidden
        self.hidden_activation = relu(self.hidden_linear)

        self.output_linear = (
            self.hidden_activation @ self.weights_hidden_output + self.bias_output
        )
        self.output_probs = softmax(self.output_linear)

        return self.output_probs

    def backward(self, inputs, true_one_hot):
        """Backward pass (backpropagation)"""
        batch_size = inputs.shape[0]

        # Output layer gradient
        grad_output_linear = (self.output_probs - true_one_hot) / batch_size

        grad_weights_hidden_output = self.hidden_activation.T @ grad_output_linear
        grad_bias_output = np.sum(grad_output_linear, axis=0, keepdims=True)

        # Hidden layer gradient
        grad_hidden_activation = grad_output_linear @ self.weights_hidden_output.T
        grad_hidden_linear = grad_hidden_activation * relu_derivative(self.hidden_linear)

        grad_weights_input_hidden = inputs.T @ grad_hidden_linear
        grad_bias_hidden = np.sum(grad_hidden_linear, axis=0, keepdims=True)

        # Update parameters
        self.weights_hidden_output -= self.learning_rate * grad_weights_hidden_output
        self.bias_output -= self.learning_rate * grad_bias_output

        self.weights_input_hidden -= self.learning_rate * grad_weights_input_hidden
        self.bias_hidden -= self.learning_rate * grad_bias_hidden

    def predict(self, inputs):
        """Predict class labels"""
        probs = self.forward(inputs)
        return np.argmax(probs, axis=1)


# =========================
# TRAINING LOOP
# =========================
model = SimpleNeuralNetwork(
    input_size=2,
    hidden_size=16,
    output_size=2,
    learning_rate=0.05,
)

num_epochs = 500
batch_size = 64

for epoch in range(num_epochs):
    # Shuffle data
    shuffled_indices = np.random.permutation(len(features))
    shuffled_features = features[shuffled_indices]
    shuffled_one_hot_labels = one_hot_labels[shuffled_indices]

    # Mini-batch SGD
    for start_idx in range(0, len(features), batch_size):
        end_idx = start_idx + batch_size

        batch_features = shuffled_features[start_idx:end_idx]
        batch_labels = shuffled_one_hot_labels[start_idx:end_idx]

        model.forward(batch_features)
        model.backward(batch_features, batch_labels)

    # Logging
    if (epoch + 1) % 50 == 0:
        all_probs = model.forward(features)
        train_loss = cross_entropy_loss(one_hot_labels, all_probs)
        train_predictions = np.argmax(all_probs, axis=1)
        train_accuracy = np.mean(train_predictions == labels)

        print(
            f"Epoch {epoch + 1}/{num_epochs} "
            f"- Loss: {train_loss:.4f} - Acc: {train_accuracy:.3f}"
        )
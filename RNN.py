import numpy as np

np.random.seed(42)  # ensure reproducibility


# ============================================================
# GENERATE SYNTHETIC SEQUENCE DATASET (MAJORITY CLASSIFICATION)
# ============================================================

def generate_majority_data(num_samples=500,
                           seq_length=8):  # function to generate majority-based sequence dataset
    sequences = []  # list to store generated binary sequences
    labels = []  # list to store corresponding class labels

    for _ in range(num_samples):  # loop over number of samples
        seq = np.random.randint(0, 2, seq_length)  # generate random binary sequence
        sequences.append(seq)  # append sequence to list

        # Majority rule:
        # if number of 1s > half of sequence length → class 1
        # else → class 0
        if np.sum(seq) > seq_length // 2:
            labels.append(1)  # assign class 1
        else:
            labels.append(0)  # assign class 0

    sequences = np.array(sequences)  # convert to numpy array (samples, length)
    labels = np.array(labels)  # convert labels to numpy array

    return sequences, labels  # return dataset


# generate dataset
X, y = generate_majority_data(500, seq_length=8)  # create dataset

# one-hot encoding of labels
num_classes = 2
y_one_hot = np.eye(num_classes)[y]  # convert labels to one-hot format


# ============================
# ACTIVATION & LOSS FUNCTIONS
# ============================

def softmax(logits):
    shifted = logits - np.max(logits, axis=1, keepdims=True)  # numerical stability
    exps = np.exp(shifted)  # exponentiate logits
    return exps / np.sum(exps, axis=1, keepdims=True)  # normalize probabilities


def cross_entropy_loss(true_one_hot, predicted_probs):
    eps = 1e-8  # small constant to prevent log(0)
    return -np.mean(np.sum(true_one_hot * np.log(predicted_probs + eps), axis=1))  # CE loss


def tanh(x):
    return np.tanh(x)  # tanh activation in range (-1, 1)


def tanh_derivative(x):
    return 1 - np.tanh(x) ** 2  # derivative of tanh for backpropagation


# =================================
# SIMPLE ELMAN RNN IMPLEMENTATION
# =================================

class SimpleRNN:
    """
    Simple Elman RNN for sequence classification

    hidden(t) = tanh( x(t) * Wx + hidden(t-1) * Wh + bh )
    output     = softmax( hidden(T) * Wy + by )

    Only the FINAL hidden state is used for classification.
    """

    def __init__(self, input_size=1, hidden_size=16,
                 output_size=2, learning_rate=0.01):

        self.lr = learning_rate  # learning rate
        self.hidden_size = hidden_size  # size of hidden state

        # RNN parameters
        self.Wx = np.random.randn(input_size, hidden_size) * 0.1  # input → hidden weights
        self.Wh = np.random.randn(hidden_size, hidden_size) * 0.1  # hidden → hidden weights
        self.bh = np.zeros((1, hidden_size))  # hidden bias

        # Output layer parameters
        self.Wy = np.random.randn(hidden_size, output_size) * 0.1  # hidden → output weights
        self.by = np.zeros((1, output_size))  # output bias


    # -----------------------------
    # FORWARD PASS
    # -----------------------------
    def forward(self, batch_sequences):
        """
        batch_sequences shape = (batch_size, seq_length)
        """

        batch_size, seq_length = batch_sequences.shape  # extract dimensions

        # store all hidden states for BPTT
        self.hidden_states = np.zeros((batch_size, seq_length + 1, self.hidden_size))  # initial hidden = 0

        # iterate through sequence
        for t in range(seq_length):
            xt = batch_sequences[:, t].reshape(batch_size, 1)  # input at time t
            prev_h = self.hidden_states[:, t, :]  # previous hidden state

            linear_hidden = xt @ self.Wx + prev_h @ self.Wh + self.bh  # linear transformation
            h_t = tanh(linear_hidden)  # apply tanh non-linearity

            self.hidden_states[:, t + 1, :] = h_t  # store hidden state

        # classification using final hidden state
        final_h = self.hidden_states[:, -1, :]  # last hidden state
        logits = final_h @ self.Wy + self.by  # compute logits
        self.probs = softmax(logits)  # convert to probabilities

        return self.probs  # return output probabilities


    # -----------------------------
    # BACKWARD PASS (BPTT)
    # -----------------------------
    def backward(self, batch_sequences, true_one_hot):
        batch_size, seq_length = batch_sequences.shape  # get batch and sequence length

        # gradient at output layer
        grad_logits = (self.probs - true_one_hot) / batch_size  # softmax + CE gradient
        final_h = self.hidden_states[:, -1, :]  # final hidden state

        grad_Wy = final_h.T @ grad_logits  # gradient of output weights
        grad_by = np.sum(grad_logits, axis=0, keepdims=True)  # gradient of output bias

        grad_hidden = grad_logits @ self.Wy.T  # gradient flowing into hidden state

        # initialize gradients
        grad_Wx = np.zeros_like(self.Wx)  # gradient of input weights
        grad_Wh = np.zeros_like(self.Wh)  # gradient of recurrent weights
        grad_bh = np.zeros_like(self.bh)  # gradient of hidden bias

        # backpropagation through time
        for t in reversed(range(seq_length)):
            h_t = self.hidden_states[:, t + 1, :]  # current hidden state
            h_prev = self.hidden_states[:, t, :]  # previous hidden state
            xt = batch_sequences[:, t].reshape(batch_size, 1)  # input at time t

            grad_linear = grad_hidden * tanh_derivative(h_t)  # tanh gradient

            grad_Wx += xt.T @ grad_linear  # accumulate input weight gradient
            grad_Wh += h_prev.T @ grad_linear  # accumulate recurrent weight gradient
            grad_bh += np.sum(grad_linear, axis=0, keepdims=True)  # accumulate bias gradient

            grad_hidden = grad_linear @ self.Wh.T  # propagate gradient backward in time

        # update parameters
        self.Wy -= self.lr * grad_Wy
        self.by -= self.lr * grad_by

        self.Wx -= self.lr * grad_Wx
        self.Wh -= self.lr * grad_Wh
        self.bh -= self.lr * grad_bh


    # -----------------------------
    # PREDICTION
    # -----------------------------
    def predict(self, batch_sequences):
        probs = self.forward(batch_sequences)  # forward pass
        return np.argmax(probs, axis=1)  # return predicted class


# ============================
# TRAINING LOOP
# ============================

model = SimpleRNN(hidden_size=16, learning_rate=0.05)  # initialize RNN model

epochs = 200  # number of epochs
batch_size = 32  # mini-batch size

for epoch in range(epochs):
    idx = np.random.permutation(len(X))  # shuffle indices
    X_shuffled = X[idx]  # shuffle sequences
    y_shuffled = y_one_hot[idx]  # shuffle labels

    for start in range(0, len(X), batch_size):
        end = start + batch_size  # batch end index

        batch_x = X_shuffled[start:end]  # mini-batch inputs
        batch_y = y_shuffled[start:end]  # mini-batch labels

        model.forward(batch_x)  # forward pass
        model.backward(batch_x, batch_y)  # backward pass

    # logging
    if (epoch + 1) % 25 == 0:
        probs = model.forward(X)  # evaluate on full dataset
        loss = cross_entropy_loss(y_one_hot, probs)  # compute loss
        preds = np.argmax(probs, axis=1)  # predicted labels
        acc = np.mean(preds == y)  # compute accuracy

        print(f"Epoch {epoch + 1}/{epochs} - Loss: {loss:.4f} - Acc: {acc:.3f}")
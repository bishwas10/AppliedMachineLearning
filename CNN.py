import numpy as np

np.random.seed(42)  # set seed for reproducibility


# =====================================================
# SYNTHETIC IMAGE DATASET (VERTICAL vs HORIZONTAL BARS)
# =====================================================

def generate_bar_images(num_samples=400, img_size=8):
    """
    Generates synthetic images with two classes:
    Class 0 -> vertical bar in the center
    Class 1 -> horizontal bar in the center
    """

    images = []  # list to store generated images
    labels = []  # list to store class labels

    for i in range(num_samples):  # loop over total samples
        img = np.zeros((img_size, img_size))  # initialize blank image

        if i < num_samples // 2:  # first half = class 0
            # CLASS 0: vertical bar
            mid = img_size // 2  # center column
            img[:, mid-1:mid+1] = 1  # draw vertical bar
            labels.append(0)  # assign label 0

        else:
            # CLASS 1: horizontal bar
            mid = img_size // 2  # center row
            img[mid-1:mid+1, :] = 1  # draw horizontal bar
            labels.append(1)  # assign label 1

        # add small random noise to image
        img += 0.05 * np.random.randn(img_size, img_size)

        images.append(img)  # append image to list

    images = np.array(images).reshape(num_samples, 1, img_size, img_size)  # reshape to (N, C, H, W)
    labels = np.array(labels)  # convert labels list to numpy array

    return images, labels  # return dataset


# generate dataset
images, labels = generate_bar_images(400)  # create 400 synthetic images

num_classes = 2  # binary classification
one_hot = np.eye(num_classes)[labels]  # convert labels to one-hot encoding


# ============================
# ACTIVATION & LOSS FUNCTIONS
# ============================

def relu(x):
    return np.maximum(0, x)  # ReLU activation

def relu_derivative(x):
    return (x > 0).astype(float)  # derivative of ReLU

def softmax(logits):
    shifted = logits - np.max(logits, axis=1, keepdims=True)  # numerical stability
    exps = np.exp(shifted)  # exponentiate logits
    return exps / np.sum(exps, axis=1, keepdims=True)  # normalize to probabilities

def cross_entropy_loss(true_one_hot, predicted_probs):
    eps = 1e-8  # small value to avoid log(0)
    return -np.mean(np.sum(true_one_hot * np.log(predicted_probs + eps), axis=1))  # CE loss


# ============================
# TINY CNN IMPLEMENTATION
# ============================

class TinyCNN:
    def __init__(self, img_size=8, learning_rate=0.01):
        self.lr = learning_rate  # learning rate

        # convolution filter: (1 output channel, 3x3 kernel)
        self.filter = np.random.randn(1, 3, 3) * 0.1  # initialize conv filter
        self.filter_bias = np.zeros((1, 1))  # bias for conv layer

        # fully connected layer (6x6 = 36 input features)
        self.fc_weights = np.random.randn(36, 2) * 0.1  # FC weights
        self.fc_bias = np.zeros((1, 2))  # FC bias


    # ---------------------------
    # FORWARD CONVOLUTION
    # ---------------------------
    def conv_forward(self, batch_images):
        batch_size = batch_images.shape[0]  # batch size
        output = np.zeros((batch_size, 1, 6, 6))  # conv output feature map

        for n in range(batch_size):  # iterate over batch
            for i in range(6):  # slide kernel vertically
                for j in range(6):  # slide kernel horizontally
                    region = batch_images[n, 0, i:i+3, j:j+3]  # 3x3 patch
                    output[n, 0, i, j] = np.sum(region * self.filter) + self.filter_bias  # convolution

        return output  # return conv output


    # ---------------------------
    # BACKWARD CONVOLUTION
    # ---------------------------
    def conv_backward(self, batch_images, grad_conv_output):
        grad_filter = np.zeros_like(self.filter)  # gradient of filter
        grad_filter_bias = np.zeros_like(self.filter_bias)  # gradient of bias
        batch_size = batch_images.shape[0]  # batch size

        for n in range(batch_size):
            for i in range(6):
                for j in range(6):
                    region = batch_images[n, 0, i:i+3, j:j+3]  # input patch
                    grad_filter += grad_conv_output[n, 0, i, j] * region  # accumulate gradients
                    grad_filter_bias += grad_conv_output[n, 0, i, j]  # bias gradient

        grad_filter /= batch_size  # average gradient
        grad_filter_bias /= batch_size  # average gradient

        self.filter -= self.lr * grad_filter  # update filter
        self.filter_bias -= self.lr * grad_filter_bias  # update bias


    # ---------------------------
    # FULL FORWARD PASS
    # ---------------------------
    def forward(self, batch_images):
        self.conv_out = self.conv_forward(batch_images)  # convolution
        self.hidden = relu(self.conv_out)  # apply ReLU

        batch_size = batch_images.shape[0]
        flattened = self.hidden.reshape(batch_size, -1)  # flatten feature map

        self.logits = flattened @ self.fc_weights + self.fc_bias  # FC layer
        self.probs = softmax(self.logits)  # softmax probabilities

        return self.probs  # return predictions


    # ---------------------------
    # FULL BACKWARD PASS
    # ---------------------------
    def backward(self, batch_images, true_one_hot):
        batch_size = batch_images.shape[0]

        grad_logits = (self.probs - true_one_hot) / batch_size  # gradient at output

        grad_fc_weights = self.hidden.reshape(batch_size, -1).T @ grad_logits  # FC weight gradient
        grad_fc_bias = np.sum(grad_logits, axis=0, keepdims=True)  # FC bias gradient

        self.fc_weights -= self.lr * grad_fc_weights  # update FC weights
        self.fc_bias -= self.lr * grad_fc_bias  # update FC bias

        grad_hidden_flat = grad_logits @ self.fc_weights.T  # backprop into hidden layer
        grad_hidden = grad_hidden_flat.reshape(self.hidden.shape)  # reshape

        grad_conv = grad_hidden * relu_derivative(self.conv_out)  # apply ReLU derivative

        self.conv_backward(batch_images, grad_conv)  # backprop conv layer


    def predict(self, images):
        return np.argmax(self.forward(images), axis=1)  # return predicted labels


# ============================
# TRAINING LOOP
# ============================

model = TinyCNN(learning_rate=0.05)  # initialize CNN

epochs = 200  # number of epochs
batch_size = 32  # mini-batch size

for epoch in range(epochs):
    indices = np.random.permutation(len(images))  # shuffle indices
    shuffled_imgs = images[indices]  # shuffle images
    shuffled_labels = one_hot[indices]  # shuffle labels

    for start in range(0, len(images), batch_size):
        end = start + batch_size  # batch end index

        batch_imgs = shuffled_imgs[start:end]  # mini-batch images
        batch_lbls = shuffled_labels[start:end]  # mini-batch labels

        model.forward(batch_imgs)  # forward pass
        model.backward(batch_imgs, batch_lbls)  # backward pass

    if (epoch + 1) % 25 == 0:
        probs = model.forward(images)  # evaluate full dataset
        loss = cross_entropy_loss(one_hot, probs)  # compute loss
        preds = np.argmax(probs, axis=1)  # predictions
        acc = np.mean(preds == labels)  # accuracy

        print(f"Epoch {epoch+1}/{epochs} - Loss: {loss:.4f} - Acc: {acc:.3f}")
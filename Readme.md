This repository contains three basic neural network models — ANN, CNN, and RNN — all implemented from scratch using NumPy.
No deep learning frameworks like TensorFlow or PyTorch are used.

Each model shows:
	•	How the forward pass works
	•	How backpropagation is done manually
	•	How gradients are calculated and used for training

This makes the repository very useful for learning how neural networks work internally.

📄 Project Files

1️⃣ ANN.py — Artificial Neural Network (2D Classification)

This file implements a simple feed-forward neural network with one hidden layer.
It is trained on a custom two-ring dataset, where the classes are not linearly separable.

Key Features:
	•	Manual forward and backward propagation
	•	ReLU activation in hidden layer and softmax output
	•	Cross-entropy loss function
	•	Xavier weight initialization
	•	Mini-batch gradient descent
	•	Shows how ANNs learn non-linear decision boundaries

2️⃣ CNN.py — Tiny Convolutional Neural Network

This file contains a small CNN built from scratch to classify 8×8 synthetic images.
The dataset includes:
	•	Circular blob patterns
	•	Diagonal line patterns

Key Features:
	•	Manual 3×3 convolution implementation
	•	Backpropagation through convolution layers
	•	ReLU activation and flattening
	•	Fully connected output layer with softmax
	•	Demonstrates how CNNs learn spatial features from images

3️⃣ RNN.py — Recurrent Neural Network (Sequence Classification)

This file implements a simple Elman RNN that reads binary sequences and predicts whether the number of 1s is even or odd (parity classification).

Key Features:
	•	Custom RNN cell using tanh activation
	•	Manual Backpropagation Through Time (BPTT)
	•	Softmax output for classification
	•	Processes sequences step-by-step
	•	Helps understand how RNNs store and use temporal information

Purpose of This Repository

This repository is meant to help learners:
	•	Understand the core ideas of neural networks
	•	See how ANN, CNN, and RNN differ internally
	•	Learn gradient descent and backpropagation without frameworks
	•	Build intuition using small synthetic datasets
	•	Understand deep learning from the ground up
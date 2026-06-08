import numpy as np

# Sigmoid activation function
def sigmoid(x):
    return 1 / (1 + np.exp(-x))

# Derivative of sigmoid
def sigmoid_derivative(x):
    return x * (1 - x)

# Training data
# Input: study hours
# Output: marks (scaled between 0 and 1)
X = np.array([[1], [2], [3], [4]]) / 4
Y = np.array([[0.3], [0.5], [0.7], [0.9]])

# Initialize weights
w1 = np.random.rand(1, 1)   # input → hidden
w2 = np.random.rand(1, 1)   # hidden → output

learning_rate = 0.5

# Training process
for epoch in range(5000):

    # -------- Forward Propagation --------
    hidden_input = np.dot(X, w1)
    hidden_output = sigmoid(hidden_input)

    final_input = np.dot(hidden_output, w2)
    final_output = sigmoid(final_input)

    # -------- Back Propagation --------
    error = Y - final_output

    d_output = error * sigmoid_derivative(final_output)
    d_hidden = d_output.dot(w2.T) * sigmoid_derivative(hidden_output)

    # -------- Update Weights --------
    w2 += hidden_output.T.dot(d_output) * learning_rate
    w1 += X.T.dot(d_hidden) * learning_rate

# Testing
hours = 3
input_test = np.array([[hours / 4]])
hidden_test = sigmoid(np.dot(input_test, w1))
output_test = sigmoid(np.dot(hidden_test, w2))

print("Study Hours:", hours)
print("Predicted Marks:", round(output_test[0][0] * 100, 2))






import numpy as np

class NeuralNetwork:
    def __init__(self):
        self.weights = np.random.rand(2, 1)
        self.bias = np.random.rand(1)

    def train(self, X, y, epochs):
        for i in range(epochs):
            output = self.predict(X)
            error = y - output
            #backward_prop
            delta = error * output * (1 - output)
            self.weights += np.dot(X.T, delta)
            self.bias += np.sum(delta)

    def predict(self, X):
        return 1 / (1 + np.exp(-(np.dot(X, self.weights) + self.bias))) #forward_Prop

X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
y = np.array([[0], [0], [0], [1]])

nn = NeuralNetwork()
nn.train(X, y, epochs=1000)

test_data = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
predictions = nn.predict(test_data)

for x, prediction in zip(test_data, predictions):
    print(f"Input: {x}, Prediction: {prediction}")
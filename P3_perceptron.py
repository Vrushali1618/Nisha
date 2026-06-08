import numpy as np

# Step activation function
def step(x):
    return 1 if x >= 0 else 0

# Perceptron weights (7-bit ASCII)
# Only last bit matters
weights = np.array([0, 0, 0, 0, 0, 0, -1])
bias = 0.5

# Input number
num = int(input("Enter a digit (0-9): "))

# Convert digit to ASCII binary (7-bit)
ascii_value = ord(str(num))
binary_input = np.array(list(map(int, format(ascii_value, '07b'))))

# Perceptron output
net = np.dot(binary_input, weights) + bias
output = step(net)

if output == 1:
    print(num, "is EVEN")
else:
    print(num, "is ODD")
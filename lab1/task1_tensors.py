# Task 1 — Tensor Manipulations (NumPy)
import numpy as np                        # import NumPy for array/tensor ops
np.set_printoptions(suppress=True)       # show floats without scientific notation for cleaner prints

# 1) Create two sample tensors
a = np.array([[1, 2, 3],                    # define a 2x3 matrix (dtype float32 for NN-friendly math)
              [4, 5, 6]], dtype=np.float32)     # rows are [1,2,3] and [4,5,6]
b = np.ones((2, 3), dtype=np.float32) * 10      # 2x3 matrix full of 10s, matches shape of 'a'
print("a:\n", a)                                # inspect 'a' to verify shape and values
print("b:\n", b)                                # inspect 'b' to verify shape and values

# 2) Element-wise addition
c_add = a + b                             # element-wise addition since shapes align (2x3)
print("a + b:\n", c_add)                        # result: each entry is a_ij + b_ij

# 3) Element-wise multiplication
c_mul = a * b                             # element-wise multiplication (Hadamard product)
print("a * b:\n", c_mul)                        # each entry is a_ij * b_ij

# 4) Reshape a tensor
r = np.reshape(a, (3, 2))                # reshape without changing data: (2,3) -> (3,2)
# r = a.reshape(3, 2)                               # equivalent method call on the array
print("reshape (3,2):\n", r)                     # confirm new shape and layout

# 5) Slicing & indexing
print("first row:", a[0])                 # index row 0 -> [1,2,3]
print("second column:", a[:, 1])              # slice all rows, column index 1 -> [2,5]
print("submatrix:\n", a[0:2, 1:3])           # rows [0..1], cols [1..2] -> [[2,3],[5,6]]

# 6) Combining tensors (concatenate / stack)
# concatenate vs stack: concatenate joins along an existing axis; stack creates a new axis
cat_cols = np.concatenate([a, b], axis=1)      # concat columns -> shapes must match except axis=1 (now (2,6))
cat_rows = np.concatenate([a, b], axis=0)      # concat rows    -> result is (4,3)
stack0  = np.stack([a, b], axis=0)             # stack on new axis 0 -> shape (2,2,3)
stack2  = np.stack([a, b], axis=2)             # stack on new axis 2 -> shape (2,3,2)
print("concat cols:\n", cat_cols)             # visualize concatenated columns
print("concat rows:\n", cat_rows)             # visualize concatenated rows
print("stack axis=0 shape:", stack0.shape)     # check shape to understand added axis
print("stack axis=2 shape:", stack2.shape)     # check shape to understand added axis

# 7) Splitting tensors
x = np.arange(12).reshape(3, 4)          # numbers 0..11 reshaped into 3x4 grid
left, right = np.split(x, 2, axis=1)            # split columns into 2 equal parts -> (3,2) and (3,2)
top, middle_bottom = np.split(x, [1], axis=0)   # split rows at index 1 -> (1,4) and (2,4)
print("left:\n", left)                          # left half of columns
print("right:\n", right)                        # right half of columns

# 8) Basic math ops
print("sum:", a.sum())                      # reduce over all elements -> scalar
print("mean (axis=0):", a.mean(axis=0))        # column-wise mean -> shape (3,)
print("max:", a.max())                         # global maximum value
print("transpose a^T:\n", a.T)                # swap axes: (2,3) -> (3,2)
w = np.arange(6, dtype=np.float32).reshape(3, 2)  # make a 3x2 matrix for matmul
print("matrix multiply (2x3) @ (3x2):\n", a @ w) # matrix product -> result (2,2)
print("elementwise relu:", np.maximum(a, 0))   # ReLU nonlinearity: negative -> 0, positive -> itself

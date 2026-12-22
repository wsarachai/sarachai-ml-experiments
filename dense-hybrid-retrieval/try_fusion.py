from fusion import rrf, weighted

dense = {"A": 0.88, "C": 0.86, "B": 0.85}
sparse = {"C": 14.2, "D": 9.1, "A": 3.0}

print("RRF     ", rrf([list(dense), list(sparse)]))
for alpha in (0.2, 0.5, 0.8):
    print("weighted", alpha, weighted(dense, sparse, alpha))

import mlx.core as mx
import mlx.nn as nn
import numpy as np

print(f"MLX version: {mx.__version__}")
print(f"Metal device: {mx.default_device()}")

# Test 1: Basic matrix multiplication determinism (run-to-run)
print("\n=== Test 1: Run-to-run determinism for matrix multiplication ===")
def test_matmul_determinism():
    mx.random.seed(42)
    A = mx.random.normal((2048, 2048))
    B = mx.random.normal((2048, 2048))
    
    ref = mx.matmul(A, B)
    ref_val = ref.item() if ref.size == 1 else ref[0, 0].item()
    
    all_identical = True
    for i in range(100):
        result = mx.matmul(A, B)
        result_val = result.item() if result.size == 1 else result[0, 0].item()
        max_diff = mx.abs(result - ref).max().item()
        if max_diff != 0:
            all_identical = False
            print(f"  Iteration {i}: max difference = {max_diff}")
            break
    
    if all_identical:
        print("  ✓ Matrix multiplication is run-to-run deterministic")
    else:
        print("  ✗ Matrix multiplication shows nondeterminism")

test_matmul_determinism()

# Test 2: Batch invariance in matrix multiplication
print("\n=== Test 2: Batch invariance in matrix multiplication ===")
def test_batch_invariance():
    mx.random.seed(42)
    B = 2048
    D = 4096
    
    # Create input tensors
    a = mx.linspace(-1000, 1000, B * D).reshape(B, D)
    b = mx.linspace(-1000, 1000, D * D).reshape(D, D)
    
    # Matrix-vector multiplication (batch size 1)
    out1 = mx.matmul(a[:1], b)
    
    # Matrix-matrix multiplication, then take first element
    out2 = mx.matmul(a, b)[:1]
    
    max_diff = mx.abs(out1 - out2).max().item()
    print(f"  Maximum difference between batch=1 and batch={B}: {max_diff}")
    
    if max_diff == 0:
        print("  ✓ Matrix multiplication is batch-invariant")
    else:
        print(f"  ✗ Matrix multiplication is NOT batch-invariant (diff: {max_diff})")

test_batch_invariance()

# Test 3: Floating-point non-associativity
print("\n=== Test 3: Floating-point non-associativity ===")
def test_float_associativity():
    # Test in pure Python first
    result1 = (0.1 + 1e20) - 1e20
    result2 = 0.1 + (1e20 - 1e20)
    print(f"  Python: (0.1 + 1e20) - 1e20 = {result1}")
    print(f"  Python: 0.1 + (1e20 - 1e20) = {result2}")
    
    # Test in MLX
    a = mx.array(0.1)
    b = mx.array(1e20)
    c = mx.array(-1e20)
    
    result1_mlx = (a + b) + c
    result2_mlx = a + (b + c)
    print(f"  MLX: (0.1 + 1e20) - 1e20 = {result1_mlx.item()}")
    print(f"  MLX: 0.1 + (1e20 - 1e20) = {result2_mlx.item()}")

test_float_associativity()

# Test 4: Order-dependent summation
print("\n=== Test 4: Order-dependent summation ===")
def test_order_dependent_sum():
    import random
    
    vals = [1e-10, 1e-5, 1e-2, 1]
    vals = vals + [-v for v in vals]
    
    results_python = []
    results_mlx = []
    
    random.seed(42)
    for _ in range(100):
        random.shuffle(vals)
        # Python sum
        results_python.append(sum(vals))
        # MLX sum
        arr = mx.array(vals)
        results_mlx.append(mx.sum(arr).item())
    
    unique_python = len(set(results_python))
    unique_mlx = len(set(results_mlx))
    
    print(f"  Python: {unique_python} unique results from 100 shuffles")
    print(f"  MLX: {unique_mlx} unique results from 100 shuffles")
    
    if unique_mlx == 1:
        print("  ✓ MLX sum appears to be order-independent")
    else:
        print(f"  ✗ MLX sum is order-dependent")
        print(f"    Range: [{min(results_mlx):.2e}, {max(results_mlx):.2e}]")

test_order_dependent_sum()

# Test 5: RMSNorm batch invariance
print("\n=== Test 5: RMSNorm-style operation batch invariance ===")
def rms_norm_style(x):
    """Simplified RMSNorm-style operation"""
    mean_sq = mx.mean(x * x, axis=-1, keepdims=True)
    return x * mx.rsqrt(mean_sq + 1e-6)

def test_rmsnorm_invariance():
    mx.random.seed(42)
    batch_sizes = [1, 8, 32, 128]
    hidden_dim = 1024
    
    # Create consistent input
    full_input = mx.random.normal((max(batch_sizes), hidden_dim))
    
    results = {}
    for bs in batch_sizes:
        result = rms_norm_style(full_input[:bs])
        results[bs] = result[0]  # Take first element
    
    print("  Comparing first element across different batch sizes:")
    reference = results[1]
    for bs in batch_sizes[1:]:
        diff = mx.abs(results[bs] - reference).max().item()
        print(f"    Batch size {bs}: max diff = {diff}")
        
    max_overall_diff = max(mx.abs(results[bs] - reference).max().item() 
                           for bs in batch_sizes[1:])
    if max_overall_diff < 1e-6:
        print("  ✓ RMSNorm-style operation appears batch-invariant")
    else:
        print(f"  ✗ RMSNorm-style operation shows batch variance")

test_rmsnorm_invariance()

# Test 6: Different shaped matmuls (simulating attention-like patterns)
print("\n=== Test 6: Attention-like matmul patterns ===")
def test_attention_patterns():
    mx.random.seed(42)
    
    # Simulate different sequence lengths (like in attention)
    seq_lens = [128, 512, 1024, 2048]
    hidden_dim = 768
    
    # Create query and key matrices
    max_seq = max(seq_lens)
    q = mx.random.normal((1, max_seq, hidden_dim))
    k = mx.random.normal((1, max_seq, hidden_dim))
    
    print("  Testing QK^T computation with different sequence lengths:")
    results = {}
    for seq_len in seq_lens:
        qk = mx.matmul(q[:, :seq_len, :], k[:, :seq_len, :].transpose(0, 2, 1))
        results[seq_len] = qk[:, :128, :128]  # Compare first 128x128 block
    
    reference = results[128]
    for seq_len in seq_lens[1:]:
        diff = mx.abs(results[seq_len] - reference).max().item()
        print(f"    Seq length {seq_len}: max diff in first 128x128 block = {diff}")

test_attention_patterns()

print("\n" + "="*60)
print("Summary:")
print("- If you see non-zero differences in Tests 2, 5, or 6, MLX exhibits")
print("  the same batch-invariance issues described in the blog post.")
print("- This would mean deterministic inference requires similar fixes")
print("  to what Thinking Machines implemented for GPUs.")

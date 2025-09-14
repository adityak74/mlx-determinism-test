import mlx.core as mx
import numpy as np

print("=== Investigating MLX's batch-invariance behavior ===\n")

# Test different matrix sizes to understand the pattern
def test_matmul_sizes():
    print("Testing various matrix sizes for batch invariance:")
    
    test_configs = [
        (512, 512),    # Small
        (1024, 1024),  # Medium
        (2048, 2048),  # Large (original test)
        (4096, 4096),  # Extra large
    ]
    
    for rows, cols in test_configs:
        mx.random.seed(42)
        batch = rows
        
        a = mx.linspace(-1000, 1000, batch * cols).reshape(batch, cols)
        b = mx.linspace(-1000, 1000, cols * cols).reshape(cols, cols)
        
        # Single row matmul
        out1 = mx.matmul(a[:1], b)
        # Full batch matmul, take first row
        out2 = mx.matmul(a, b)[:1]
        
        diff = mx.abs(out1 - out2).max().item()
        print(f"  [{rows}x{cols}] x [{cols}x{cols}]: max_diff = {diff:.4f}")

test_matmul_sizes()

# Test with different data types
print("\nTesting different data types:")
def test_dtypes():
    dtypes = [mx.float16, mx.float32]
    
    for dtype in dtypes:
        mx.random.seed(42)
        B, D = 1024, 1024
        
        a = mx.linspace(-100, 100, B * D, dtype=dtype).reshape(B, D)
        b = mx.linspace(-100, 100, D * D, dtype=dtype).reshape(D, D)
        
        out1 = mx.matmul(a[:1], b)
        out2 = mx.matmul(a, b)[:1]
        
        diff = mx.abs(out1 - out2).max().item()
        print(f"  {dtype}: max_diff = {diff:.6f}")

test_dtypes()

# Test with different value ranges
print("\nTesting different value ranges:")
def test_value_ranges():
    ranges = [(-1, 1), (-10, 10), (-100, 100), (-1000, 1000), (-10000, 10000)]
    
    for min_val, max_val in ranges:
        mx.random.seed(42)
        B, D = 1024, 1024
        
        a = mx.linspace(min_val, max_val, B * D).reshape(B, D)
        b = mx.linspace(min_val, max_val, D * D).reshape(D, D)
        
        out1 = mx.matmul(a[:1], b)
        out2 = mx.matmul(a, b)[:1]
        
        diff = mx.abs(out1 - out2).max().item()
        rel_diff = diff / mx.abs(out1).max().item() if mx.abs(out1).max().item() > 0 else 0
        
        print(f"  Range [{min_val}, {max_val}]: abs_diff={diff:.2e}, rel_diff={rel_diff:.2e}")

test_value_ranges()

# Test batch sizes that are powers of 2
print("\nTesting powers of 2 batch sizes:")
def test_power_of_2_batches():
    batch_sizes = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024]
    D = 512
    
    mx.random.seed(42)
    base_matrix = mx.linspace(-1000, 1000, 1024 * D).reshape(1024, D)
    weight = mx.linspace(-1000, 1000, D * D).reshape(D, D)
    
    results = {}
    for bs in batch_sizes:
        if bs > 1024:
            continue
        out = mx.matmul(base_matrix[:bs], weight)
        results[bs] = out[0]  # Store first row
    
    print("  Comparing first row across different batch sizes:")
    reference = results[1]
    for bs in batch_sizes[1:]:
        if bs in results:
            diff = mx.abs(results[bs] - reference).max().item()
            print(f"    Batch {bs}: max_diff = {diff:.2e}")

test_power_of_2_batches()

# Test gradual increase in precision requirements
print("\nTesting precision requirements:")
def test_precision_requirements():
    mx.random.seed(42)
    B, D = 1024, 1024
    
    # Generate with high precision then cast down
    a_base = mx.linspace(-1000, 1000, B * D).reshape(B, D)
    b_base = mx.linspace(-1000, 1000, D * D).reshape(D, D)
    
    precisions = [mx.float16, mx.float32]
    
    for dtype in precisions:
        a = a_base.astype(dtype)
        b = b_base.astype(dtype)
        
        out1 = mx.matmul(a[:1], b)
        out2 = mx.matmul(a, b)[:1]
        
        diff = mx.abs(out1 - out2).max().item()
        print(f"  {dtype}: max_diff = {diff:.6e}")

test_precision_requirements()

# Test different operation types
print("\nTesting different operation types:")
def test_operation_types():
    mx.random.seed(42)
    
    # Create test data
    a = mx.random.normal((1024, 512))
    b = mx.random.normal((512, 512))
    
    operations = {
        "matmul": lambda x, y: mx.matmul(x, y),
        "add": lambda x, y: x + y[:x.shape[0], :],
        "multiply": lambda x, y: x * y[:x.shape[0], :],
    }
    
    for op_name, op_func in operations.items():
        try:
            out1 = op_func(a[:1], b)
            out2 = op_func(a, b)[:1]
            
            diff = mx.abs(out1 - out2).max().item()
            print(f"  {op_name}: max_diff = {diff:.6e}")
        except Exception as e:
            print(f"  {op_name}: Error - {e}")

test_operation_types()

print("\n" + "="*50)
print("Analysis complete. Look for patterns in where differences occur:")
print("- Matrix size thresholds")
print("- Data type dependencies") 
print("- Value range sensitivities")
print("- Batch size effects")

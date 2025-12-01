"""
Quick test script to verify Nemotron dataset loading
"""
from nemotron_dataset import load_nemotron_dataset, get_nemotron_statistics

print("Testing Nemotron dataset loading...")
print("=" * 60)

# Test loading with a small sample
try:
    # Load dataset
    print("\n1. Loading Nemotron dataset (code and math splits)...")
    conversations = load_nemotron_dataset(splits=["code", "math"])
    
    print(f"\n✓ Successfully loaded {len(conversations)} conversation pairs")
    
    # Show sample conversations
    print("\n2. Sample conversations:")
    print("-" * 60)
    for i, (user_input, response) in enumerate(conversations[:3]):
        print(f"\nExample {i+1}:")
        print(f"User: {user_input[:100]}...")
        print(f"Assistant: {response[:100]}...")
    
    # Get statistics
    print("\n3. Dataset statistics:")
    print("-" * 60)
    stats = get_nemotron_statistics(splits=["code", "math"])
    for key, value in stats.items():
        print(f"{key}: {value}")
    
    print("\n" + "=" * 60)
    print("✓ All tests passed!")
    
except Exception as e:
    print(f"\n✗ Error: {e}")
    import traceback
    traceback.print_exc()

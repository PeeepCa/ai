"""
Helper script to login to HuggingFace
"""
from huggingface_hub import login
import sys

print("=" * 70)
print("HuggingFace Login")
print("=" * 70)
print("\nPlease paste your HuggingFace token below.")
print("(You can find it at: https://huggingface.co/settings/tokens)")
print()

try:
    token = input("Token: ").strip()
    
    if not token:
        print("\n❌ No token provided. Exiting.")
        sys.exit(1)
    
    print("\nLogging in...")
    login(token=token, add_to_git_credential=True)
    
    print("\n" + "=" * 70)
    print("✅ Successfully logged in to HuggingFace!")
    print("=" * 70)
    print("\nYou can now use the Nemotron dataset.")
    print("Try running: python test_nemotron.py")
    
except KeyboardInterrupt:
    print("\n\n❌ Login cancelled.")
    sys.exit(1)
except Exception as e:
    print(f"\n❌ Error during login: {e}")
    sys.exit(1)

# check_structure.py
import os

def check_current_structure():
    print("Checking current folder structure...")
    print("="*60)
    
    # Check current directory
    current_dir = os.getcwd()
    print(f"Current directory: {current_dir}")
    print(f"Current directory contents: {os.listdir(current_dir)}")
    
    # Check for dataset
    possible_paths = [
        "dataset/raw images",
        "dataset",
        "raw images",
        "dataset\\raw images",
        "./dataset/raw images",
    ]
    
    print("\nLooking for dataset...")
    found = False
    for path in possible_paths:
        if os.path.exists(path):
            print(f"✓ Found: {path}")
            print(f"  Contents: {os.listdir(path) if os.path.isdir(path) else 'Not a directory'}")
            found = True
            
            # If it's a directory, show subdirectories
            if os.path.isdir(path):
                for item in os.listdir(path):
                    item_path = os.path.join(path, item)
                    if os.path.isdir(item_path):
                        print(f"    📁 {item}/")
                        # Count images
                        images = [f for f in os.listdir(item_path) 
                                 if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp'))]
                        print(f"      Images: {len(images)}")
                        if images:
                            print(f"      Sample: {images[:3]}")  # Show first 3
                    else:
                        print(f"    📄 {item}")
    
    if not found:
        print("✗ No dataset found!")
        print("\nPlease make sure your dataset is in one of these locations:")
        for path in possible_paths:
            print(f"  - {path}")
    
    print("\n" + "="*60)

if __name__ == "__main__":
    check_current_structure()
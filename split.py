import os
import shutil
import random
from pathlib import Path

# ============== CONFIGURATION ==============
BASE_DIR = r"C:\Users\Benimaru Shinmon\Desktop\UPM\CCSE\SEM 7\AI\ASSIGMENT AI\Mini Project"

# Target numbers (70/20/10 split)
TARGET_TRAIN = 7000
TARGET_VALID = 2000
TARGET_TEST = 1000

# ============== SCRIPT ==============

def get_image_label_pairs(folder):
    """Get all image-label pairs from a folder"""
    images_dir = os.path.join(folder, "images")
    labels_dir = os.path.join(folder, "labels")
    
    pairs = []
    
    if not os.path.exists(images_dir):
        print(f"Warning: {images_dir} not found")
        return pairs
    
    for img_file in os.listdir(images_dir):
        if img_file.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
            img_path = os.path.join(images_dir, img_file)
            
            label_name = os.path.splitext(img_file)[0] + ".txt"
            label_path = os.path.join(labels_dir, label_name)
            
            if os.path.exists(label_path):
                pairs.append((img_path, label_path))
            else:
                pairs.append((img_path, None))
    
    return pairs

def copy_pairs_to_folder(pairs, dest_folder, desc=""):
    """Copy image-label pairs to destination folder with progress"""
    images_dir = os.path.join(dest_folder, "images")
    labels_dir = os.path.join(dest_folder, "labels")
    
    os.makedirs(images_dir, exist_ok=True)
    os.makedirs(labels_dir, exist_ok=True)
    
    total = len(pairs)
    for i, (img_path, label_path) in enumerate(pairs):
        # Progress indicator
        if (i + 1) % 500 == 0 or (i + 1) == total:
            print(f"    {desc}: {i + 1}/{total}")
        
        # Copy image
        img_name = os.path.basename(img_path)
        shutil.copy2(img_path, os.path.join(images_dir, img_name))
        
        # Copy label if exists
        if label_path:
            label_name = os.path.basename(label_path)
            shutil.copy2(label_path, os.path.join(labels_dir, label_name))

def main():
    print("=" * 50)
    print("DATASET RESHUFFLER - Stray Dog Detection (FIXED)")
    print("=" * 50)
    
    # Check for backup folder first
    backup_dir = os.path.join(BASE_DIR, "backup_before_reshuffle")
    
    if os.path.exists(backup_dir):
        print("\n✓ Found backup folder - will use backup as source")
        TRAIN_SOURCE = os.path.join(backup_dir, "train")
        VALID_SOURCE = os.path.join(backup_dir, "valid")
        TEST_SOURCE = os.path.join(backup_dir, "test")
    else:
        print("\n→ No backup found - will create backup first")
        TRAIN_SOURCE = os.path.join(BASE_DIR, "train")
        VALID_SOURCE = os.path.join(BASE_DIR, "valid")
        TEST_SOURCE = os.path.join(BASE_DIR, "test")
        
        # Create backup
        print("Creating backup...")
        os.makedirs(backup_dir)
        for folder in ["train", "valid", "test"]:
            src = os.path.join(BASE_DIR, folder)
            dst = os.path.join(backup_dir, folder)
            if os.path.exists(src):
                print(f"  Backing up {folder}...")
                shutil.copytree(src, dst)
        print("Backup completed!\n")
        
        # Now use backup as source
        TRAIN_SOURCE = os.path.join(backup_dir, "train")
        VALID_SOURCE = os.path.join(backup_dir, "valid")
        TEST_SOURCE = os.path.join(backup_dir, "test")
    
    # Destination folders
    TRAIN_DEST = os.path.join(BASE_DIR, "train")
    VALID_DEST = os.path.join(BASE_DIR, "valid")
    TEST_DEST = os.path.join(BASE_DIR, "test")
    
    print(f"\nTarget split:")
    print(f"  Train: {TARGET_TRAIN}")
    print(f"  Valid: {TARGET_VALID}")
    print(f"  Test:  {TARGET_TEST}")
    print(f"  Total: {TARGET_TRAIN + TARGET_VALID + TARGET_TEST}\n")
    
    # Step 1: Collect all pairs from BACKUP folders
    print("Collecting all image-label pairs from backup...")
    all_pairs = []
    
    for folder in [TRAIN_SOURCE, VALID_SOURCE, TEST_SOURCE]:
        pairs = get_image_label_pairs(folder)
        all_pairs.extend(pairs)
        print(f"  {os.path.basename(folder)}: {len(pairs)} pairs")
    
    print(f"\nTotal pairs collected: {len(all_pairs)}")
    
    # Check if we have enough data
    total_needed = TARGET_TRAIN + TARGET_VALID + TARGET_TEST
    if len(all_pairs) < total_needed:
        print(f"\n⚠️ WARNING: Not enough data!")
        print(f"   Available: {len(all_pairs)}")
        print(f"   Needed: {total_needed}")
        print(f"\nAdjusting to available data with 70/20/10 ratio...")
        
        TARGET_TRAIN_ADJ = int(len(all_pairs) * 0.7)
        TARGET_VALID_ADJ = int(len(all_pairs) * 0.2)
        TARGET_TEST_ADJ = len(all_pairs) - TARGET_TRAIN_ADJ - TARGET_VALID_ADJ
        
        print(f"  New Train: {TARGET_TRAIN_ADJ}")
        print(f"  New Valid: {TARGET_VALID_ADJ}")
        print(f"  New Test:  {TARGET_TEST_ADJ}")
    else:
        TARGET_TRAIN_ADJ = TARGET_TRAIN
        TARGET_VALID_ADJ = TARGET_VALID
        TARGET_TEST_ADJ = TARGET_TEST
    
    # Step 2: Shuffle all pairs
    print("\nShuffling data...")
    random.seed(42)
    random.shuffle(all_pairs)
    
    # Step 3: Split data
    train_pairs = all_pairs[:TARGET_TRAIN_ADJ]
    valid_pairs = all_pairs[TARGET_TRAIN_ADJ:TARGET_TRAIN_ADJ + TARGET_VALID_ADJ]
    test_pairs = all_pairs[TARGET_TRAIN_ADJ + TARGET_VALID_ADJ:TARGET_TRAIN_ADJ + TARGET_VALID_ADJ + TARGET_TEST_ADJ]
    
    # Step 4: Clear destination folders
    print("Clearing destination folders...")
    for folder in [TRAIN_DEST, VALID_DEST, TEST_DEST]:
        if os.path.exists(folder):
            shutil.rmtree(folder)
    
    # Step 5: Copy files to new locations
    print("\nCopying files (this may take a few minutes)...")
    
    print(f"\n  → Train ({len(train_pairs)} files):")
    copy_pairs_to_folder(train_pairs, TRAIN_DEST, "train")
    
    print(f"\n  → Valid ({len(valid_pairs)} files):")
    copy_pairs_to_folder(valid_pairs, VALID_DEST, "valid")
    
    print(f"\n  → Test ({len(test_pairs)} files):")
    copy_pairs_to_folder(test_pairs, TEST_DEST, "test")
    
    # Step 6: Summary
    print("\n" + "=" * 50)
    print("✓ COMPLETED!")
    print("=" * 50)
    print(f"\nNew dataset split:")
    print(f"  Train: {len(train_pairs)} images")
    print(f"  Valid: {len(valid_pairs)} images")
    print(f"  Test:  {len(test_pairs)} images")
    print(f"  Total: {len(train_pairs) + len(valid_pairs) + len(test_pairs)} images")
    print(f"\nBackup preserved in: backup_before_reshuffle/")
    print(f"Your data.yaml paths remain valid!")

if __name__ == "__main__":
    main()
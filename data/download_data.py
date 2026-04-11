import urllib.request
import argparse
import os

def download_file(url, save_path):
    try:
        # Add User-Agent to prevent server blocking
        req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
        with urllib.request.urlopen(req) as response, open(save_path, 'wb') as out_file:
            out_file.write(response.read())
        print(f"     [Success] {os.path.basename(save_path)}")
    except urllib.error.HTTPError as e:
        print(f"     [Failed] File not found or server error ({e.code})")
    except Exception as e:
        print(f"     [Failed] Network error ({e})")

def main():
    # Setup argument parser
    parser = argparse.ArgumentParser(description="Download files from the uni-ham dataset.")
    parser.add_argument("-n", "--num", type=int, required=True, help="Number of items to download (Required)")
    parser.add_argument("-e", "--ext", type=str, help="Specific file extension to download (e.g., out, dat). Downloads all 4 types if not specified.")
    args = parser.parse_args()

    index_url = "https://ai4m.nscc-gz.cn/datasets/public/uni-ham/index.txt"
    base_url = "https://ai4m.nscc-gz.cn/datasets/public/uni-ham"

    # 1. Check and download index file
    if not os.path.exists("index.txt"):
        print("index.txt not found. Downloading index file...")
        download_file(index_url, "index.txt")
    
    # 2. Read all IDs from index.txt
    with open("index.txt", "r") as f:
        item_ids = [line.strip() for line in f if line.strip()]

    # Prevent requesting more items than available
    num_items = min(args.num, len(item_ids))
    target_ids = item_ids[:num_items]
    
    # 3. Determine extensions to download
    exts = [args.ext] if args.ext else ["dat", "out", "scfout", "std"]
    
    print(f"Preparing to download the first {num_items} items.")
    print(f"Target file types: {', '.join(exts)}")

    # 4. Loop through and download
    for item_id in target_ids:
        print("-" * 40)
        print(f"Processing ID: {item_id}")
        
        # Create separate folder to prevent overwriting
        os.makedirs(item_id, exist_ok=True)
        
        for ext in exts:
            file_url = f"{base_url}/{item_id}/openmx.{ext}"
            save_path = os.path.join(item_id, f"openmx.{ext}")
            print(f"  -> Downloading openmx.{ext} ...")
            download_file(file_url, save_path)
            
    print("-" * 40)
    print("All download tasks completed!")

if __name__ == "__main__":
    main()
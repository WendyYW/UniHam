# Data Directory

## Overview
Due to size constraints, this repository includes **10 example structures** from the test set as a preview. These examples are located in the subdirectories named by their corresponding `item_id`.

## How to Get More Data
If you need more than the 10 provided examples, please use the download scripts located in the **root directory** of this project.

### Step-by-Step Instructions
1. **Get the full index**: The download scripts will automatically fetch `index.txt`, which contains all available `item_id`s.
2. **Run the script**:
   - To download a specific number of structures (e.g., 50 items):
     ```bash
     python ../download_data.py -n 50
     ```
   - To download only specific file types (e.g., `openmx.out` to save space):
     ```bash
     python ../download_data.py -n 50 -e out
     ```

## File Structure
Each downloaded item will be stored in its own folder named after its ID. The expected structure is as follows:

```text
data/
├── cod-1000051-K1N1O3/
│   ├── openmx.dat
│   ├── openmx.out
│   ├── openmx.scfout
│   └── openmx.std
└── ...
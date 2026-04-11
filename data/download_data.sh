#!/bin/bash

# Check if at least one argument (number of items) is provided
if [ -z "$1" ]; then
    echo "Usage: $0 <number_of_items> [file_type]"
    echo "Example 1 (Download all files for the first 5 items): $0 5"
    echo "Example 2 (Download only .out files for the first 10 items): $0 10 out"
    echo "Example 3 (Download only .dat files for the first 3 items): $0 3 dat"
    exit 1
fi

NUM_ITEMS=$1
EXT_FILTER=$2

INDEX_URL="https://ai4m.nscc-gz.cn/datasets/public/uni-ham/index.txt"
BASE_URL="https://ai4m.nscc-gz.cn/datasets/public/uni-ham"

# 1. Download index file if it doesn't exist in the current directory
if [ ! -f "index.txt" ]; then
    echo "index.txt not found. Downloading index file..."
    wget -q -O index.txt "$INDEX_URL"
fi

# 2. Determine which file types to download
if [ -z "$EXT_FILTER" ]; then
    EXTS=("dat" "out" "scfout" "std")
    echo "No specific type provided. Downloading all types: ${EXTS[*]}"
else
    EXTS=("$EXT_FILTER")
    echo "Only downloading specified type: openmx.$EXT_FILTER"
fi

# 3. Read the first N IDs and execute downloads
echo "Preparing to download the first $NUM_ITEMS items..."
head -n "$NUM_ITEMS" index.txt | while read -r ITEM_ID; do
    # Skip empty lines
    if [ -z "$ITEM_ID" ]; then continue; fi

    echo "----------------------------------------"
    echo "Processing ID: $ITEM_ID"
    
    # Create a separate folder for each ID to prevent files from being overwritten
    mkdir -p "$ITEM_ID"
    
    for EXT in "${EXTS[@]}"; do
        FILE_URL="$BASE_URL/$ITEM_ID/openmx.$EXT"
        SAVE_PATH="$ITEM_ID/openmx.$EXT"
        
        echo "  -> Downloading openmx.$EXT"
        # -q for quiet mode, -c for resuming broken downloads
        wget -q -c -O "$SAVE_PATH" "$FILE_URL"
        
        if [ $? -eq 0 ]; then
            echo "     [Success]"
        else
            echo "     [Failed] (File may not exist or network issue)"
        fi
    done
done

echo "----------------------------------------"
echo "All download tasks completed! Files are saved in their respective ID folders."
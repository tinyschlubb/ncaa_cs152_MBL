#!/bin/zsh

# Pipeline script to run data_process.py and GAT.py sequentially
# Author: Michael Lange

setopt errexit  # Exit immediately if a command exits with a non-zero status (zsh equivalent of set -e)

echo "========================================"
echo "Starting Pipeline"
echo "========================================"
echo "Start time: $(date)"
echo ""

# Step 1: Run BACPI/code/data_process.py
echo "Step 1: Running data_process.py..."
echo "----------------------------------------"
python BACPI/code/data_process.py
if [ $? -eq 0 ]; then
    echo "✓ data_process.py completed successfully"
else
    echo "✗ data_process.py failed with exit code $?"
    exit 1
fi
echo ""

# Step 2: Run GAT.py
echo "Step 2: Running GAT.py..."
echo "----------------------------------------"
python GAT.py
if [ $? -eq 0 ]; then
    echo "✓ GAT.py completed successfully"
else
    echo "✗ GAT.py failed with exit code $?"
    exit 1
fi
echo ""

# Completion
echo "========================================"
echo "Pipeline Completed Successfully!"
echo "========================================"
echo "End time: $(date)"

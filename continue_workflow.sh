#!/bin/bash

# NBA Points Prediction Model - Complete Workflow Script
# This script will continue with the remaining steps after data collection

echo "NBA Points Prediction Model - Workflow Continuation"
echo "=================================================="

# Check if data collection is complete
if [ ! -f "data/raw/all_player_games.csv" ]; then
    echo "❌ Data collection not complete yet."
    echo "📊 Checking current progress..."
    
    COUNT=$(ls data/raw/player_games_*.csv 2>/dev/null | wc -l)
    echo "✓ Found $COUNT season files"
    
    if [ $COUNT -ge 4 ]; then
        echo "⚠️  Data collection still in progress for 2023-24 season"
        echo "⏱️  Please wait for it to complete (check with: tail -f nba_model.log)"
    else
        echo "⚠️  Data collection incomplete. Please run: python3 main.py collect"
        exit 1
    fi
fi

# Step 1: Process Data
echo ""
echo "Step 1: Processing and engineering features..."
python3 main.py process

if [ $? -eq 0 ]; then
    echo "✅ Data processing complete"
else
    echo "❌ Data processing failed"
    exit 1
fi

# Step 2: Train Models
echo ""
echo "Step 2: Training models (this will take 30-60 minutes)..."
python3 main.py train

if [ $? -eq 0 ]; then
    echo "✅ Model training complete"
else
    echo "❌ Model training failed"
    exit 1
fi

# Step 3: Evaluate Models
echo ""
echo "Step 3: Evaluating models..."
python3 main.py evaluate

if [ $? -eq 0 ]; then
    echo "✅ Model evaluation complete"
else
    echo "⚠️  Model evaluation had issues (check logs)"
fi

echo ""
echo "=================================================="
echo "✅ Workflow Complete!"
echo ""
echo "Results are available in:"
echo "  - Evaluations: evaluations/"
echo "  - Models: models/"
echo "  - Metrics: evaluations/model_comparison.csv"
echo ""


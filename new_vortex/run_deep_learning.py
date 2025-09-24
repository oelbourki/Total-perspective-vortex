#!/usr/bin/env python3
"""
Run Deep Learning Models
Simple script to run EEGNet, 1D-CNN, and CNN+Bi-LSTM.
"""

import sys
import time
from deep_learning_models import main as dl_main

def main():
    """Main function."""
    
    print("🧠 Deep Learning Models for BCI")
    print("=" * 50)
    print("Models: EEGNet, 1D-CNN, CNN+Bi-LSTM")
    print("=" * 50)
    
    # Run deep learning models
    start_time = time.time()
    results = dl_main()
    total_time = time.time() - start_time
    
    print(f"\n⏱️  Total time: {total_time:.2f} seconds")
    
    if results:
        print(f"\n🏆 DEEP LEARNING RESULTS SUMMARY:")
        print("-" * 40)
        
        for result in results:
            print(f"{result['model_name']:12s}: {result['final_test_accuracy']:6.2f}% "
                  f"(Time: {result['training_time']:6.2f}s)")
        
        # Find best
        best = max(results, key=lambda x: x['final_test_accuracy'])
        print(f"\n🥇 BEST DEEP LEARNING MODEL: {best['model_name']}")
        print(f"   Accuracy: {best['final_test_accuracy']:.2f}%")
        print(f"   Training Time: {best['training_time']:.2f}s")
    
    return results

if __name__ == "__main__":
    results = main()


#!/usr/bin/env python3
"""
Run Fast Training
Simple script to run optimized training with different speed options.
"""

import sys
import time
from performance_config import configure_performance, get_optimal_settings

def main():
    """Main function with speed options."""
    
    print("🚀 Fast BCI Training Launcher")
    print("=" * 50)
    
    # Configure performance
    optimal_threads = configure_performance()
    
    # Get command line arguments
    if len(sys.argv) > 1:
        speed_mode = sys.argv[1].lower()
    else:
        speed_mode = 'medium'
    
    print(f"\n🎯 Speed Mode: {speed_mode.upper()}")
    
    if speed_mode == 'fast':
        print("⚡ ULTRA FAST MODE")
        print("   - 2 subjects only")
        print("   - 3 pipelines")
        print("   - No hyperparameter tuning")
        print("   - Estimated time: 2-3 minutes")
        
        from quick_pipeline_test import test_all_pipelines_quick
        results_df, best_pipeline, best_score = test_all_pipelines_quick()
        
    elif speed_mode == 'medium':
        print("🏃 MEDIUM SPEED MODE")
        print("   - 5 subjects")
        print("   - 8 pipelines")
        print("   - Basic hyperparameter tuning")
        print("   - Estimated time: 5-10 minutes")
        
        from fast_training import main as fast_main
        results = fast_main()
        
    elif speed_mode == 'gpu':
        print("🚀 GPU ACCELERATED MODE")
        print("   - 5 subjects")
        print("   - Neural networks")
        print("   - GPU acceleration")
        print("   - Estimated time: 3-5 minutes")
        
        from gpu_neural_network import main as gpu_main
        results = gpu_main()
        
    elif speed_mode == 'full':
        print("🔬 FULL OPTIMIZATION MODE")
        print("   - 5 subjects")
        print("   - All pipelines")
        print("   - Complete hyperparameter tuning")
        print("   - Estimated time: 15-30 minutes")
        
        from tune_best_pipelines import main as tune_main
        results = tune_main()
        
    else:
        print("❌ Invalid speed mode!")
        print("Available modes: fast, medium, gpu, full")
        return
    
    print(f"\n✅ Training completed!")
    print(f"   Mode: {speed_mode}")
    print(f"   Threads used: {optimal_threads}")

if __name__ == "__main__":
    main()



#!/usr/bin/env python3
"""
Performance Configuration
Optimize settings for maximum training speed.
"""

import os
import multiprocessing as mp
import numpy as np

# Set optimal performance settings
def configure_performance():
    """Configure system for maximum performance."""
    
    print("⚡ Configuring system for maximum performance...")
    
    # 1. Set optimal number of threads
    n_cores = mp.cpu_count()
    optimal_threads = min(n_cores, 8)  # Cap at 8 to avoid overhead
    
    # Set environment variables for optimal performance
    os.environ['OMP_NUM_THREADS'] = str(optimal_threads)
    os.environ['MKL_NUM_THREADS'] = str(optimal_threads)
    os.environ['NUMEXPR_NUM_THREADS'] = str(optimal_threads)
    os.environ['OPENBLAS_NUM_THREADS'] = str(optimal_threads)
    
    print(f"   CPU cores: {n_cores}")
    print(f"   Optimal threads: {optimal_threads}")
    
    # 2. Configure NumPy for performance
    np.seterr(all='ignore')  # Suppress warnings for speed
    
    # 3. Set memory optimization
    os.environ['PYTHONHASHSEED'] = '0'  # For reproducibility
    os.environ['PYTHONUNBUFFERED'] = '1'  # Unbuffered output
    
    # 4. Configure sklearn for parallel processing
    try:
        from sklearn.utils import parallel_backend
    except ImportError:
        pass  # parallel_backend not available in this sklearn version
    
    print("   ✅ Performance configuration complete")
    
    return optimal_threads

# Performance monitoring
class PerformanceMonitor:
    """Monitor training performance."""
    
    def __init__(self):
        self.start_time = None
        self.memory_usage = []
        self.training_times = []
    
    def start_training(self):
        """Start monitoring training."""
        self.start_time = time.time()
        print(f"⏱️  Training started at {time.strftime('%H:%M:%S')}")
    
    def end_training(self, pipeline_name: str):
        """End monitoring training."""
        if self.start_time:
            training_time = time.time() - self.start_time
            self.training_times.append((pipeline_name, training_time))
            print(f"   ✅ {pipeline_name}: {training_time:.2f}s")
    
    def get_summary(self):
        """Get performance summary."""
        if not self.training_times:
            return "No training data"
        
        times = [t[1] for t in self.training_times]
        total_time = sum(times)
        avg_time = np.mean(times)
        
        print(f"\n📊 PERFORMANCE SUMMARY")
        print(f"   Total training time: {total_time:.2f}s")
        print(f"   Average time per pipeline: {avg_time:.2f}s")
        print(f"   Fastest pipeline: {min(self.training_times, key=lambda x: x[1])[0]}")
        print(f"   Slowest pipeline: {max(self.training_times, key=lambda x: x[1])[0]}")

# Optimized training settings
OPTIMAL_SETTINGS = {
    'cpu': {
        'n_jobs': -1,  # Use all cores
        'cv_folds': 3,  # Reduced for speed
        'n_iter': 50,  # Reduced iterations
        'batch_size': 32,
        'chunk_size': 1000
    },
    'gpu': {
        'batch_size': 64,  # Larger batches for GPU
        'n_epochs': 100,
        'learning_rate': 0.001,
        'patience': 10,
        'n_iter': 100  # More iterations for GPU
    },
    'memory': {
        'max_subjects': 5,  # Limit subjects to avoid OOM
        'chunk_size': 500,  # Process in chunks
        'use_memory_mapping': True
    }
}

def get_optimal_settings(use_gpu: bool = False, memory_limit: str = 'medium'):
    """Get optimal settings based on system capabilities."""
    
    settings = OPTIMAL_SETTINGS['cpu'].copy()
    
    if use_gpu:
        settings.update(OPTIMAL_SETTINGS['gpu'])
    
    if memory_limit == 'low':
        settings.update({
            'max_subjects': 2,
            'chunk_size': 200,
            'n_iter': 20
        })
    elif memory_limit == 'high':
        settings.update({
            'max_subjects': 10,
            'chunk_size': 2000,
            'n_iter': 200
        })
    
    return settings

if __name__ == "__main__":
    # Configure performance
    optimal_threads = configure_performance()
    
    # Show optimal settings
    print(f"\n⚙️  OPTIMAL SETTINGS:")
    print(f"   CPU threads: {optimal_threads}")
    print(f"   Memory limit: medium")
    print(f"   GPU available: {torch.cuda.is_available() if 'torch' in globals() else 'Unknown'}")
    
    # Show configuration options
    print(f"\n🔧 CONFIGURATION OPTIONS:")
    print("   Low memory: max_subjects=2, chunk_size=200")
    print("   Medium memory: max_subjects=5, chunk_size=1000") 
    print("   High memory: max_subjects=10, chunk_size=2000")

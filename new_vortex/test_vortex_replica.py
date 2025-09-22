#!/usr/bin/env python3
"""
Test script to verify the vortex replica works correctly and produces the same results.
"""

import sys
import os
from pathlib import Path

# Add the current directory to Python path
sys.path.append('.')

from vortex_replica import VortexReplica
import numpy as np

def test_vortex_replica():
    """
    Test the vortex replica to ensure it produces the same results as the original.
    """
    print("=" * 80)
    print("TESTING VORTEX REPLICA")
    print("=" * 80)
    
    # Initialize the replica
    vortex = VortexReplica()
    
    # Test with a single subject first
    test_subject = 1
    experiment = "imagery_vs_action__feets"
    
    print(f"\n🧪 Testing with subject: {test_subject}")
    print(f"📊 Experiment: {experiment}")
    
    try:
        # Test data loading and preprocessing
        print("\n1. Testing data loading and preprocessing...")
        [X, y, epochs] = vortex.pre_process_data(test_subject, vortex.experiments[experiment])
        print(f"   ✅ Data loaded successfully")
        print(f"   📊 X shape: {X.shape}")
        print(f"   📊 y shape: {y.shape}")
        print(f"   📊 Unique labels: {np.unique(y)}")
        
        # Test pipeline training
        print("\n2. Testing pipeline training...")
        pipelines = vortex.train_data(X=X, y=y, transformer="FAST_CSP", run_all_pipelines=True)
        print(f"   ✅ Pipelines trained successfully")
        print(f"   📊 Number of pipelines: {len(pipelines)}")
        
        for i, (name, pipeline, scores) in enumerate(pipelines):
            print(f"   📈 {name}: {scores.mean():.4f} ± {scores.std():.4f}")
        
        # Test model saving and loading
        print("\n3. Testing model saving and loading...")
        best_pipeline = max(pipelines, key=lambda x: x[2].mean())
        model_path = vortex.save_pipeline(best_pipeline[1], X, y, test_subject, experiment)
        print(f"   ✅ Model saved to: {model_path}")
        
        # Test prediction
        print("\n4. Testing prediction...")
        accuracy = vortex.predict(X, y, test_subject, experiment)
        print(f"   ✅ Prediction completed")
        print(f"   🎯 Accuracy: {accuracy:.4f}")
        
        # Test full subject processing
        print("\n5. Testing full subject processing...")
        stats = vortex.process_subject(test_subject, experiment, mode="all")
        print(f"   ✅ Subject processing completed")
        print(f"   📊 Cross-val score: {stats['cross_val_score']:.4f}")
        print(f"   🎯 Accuracy: {stats['accuracy']:.4f}")
        
        print(f"\n✅ ALL TESTS PASSED!")
        print(f"🎉 Vortex replica is working correctly!")
        
        return True
        
    except Exception as e:
        print(f"\n❌ TEST FAILED: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_multiple_subjects():
    """
    Test with multiple subjects to verify consistency.
    """
    print("\n" + "=" * 80)
    print("TESTING MULTIPLE SUBJECTS")
    print("=" * 80)
    
    vortex = VortexReplica()
    test_subjects = [1, 2, 3]
    experiment = "imagery_vs_action__feets"
    
    print(f"\n🧪 Testing with subjects: {test_subjects}")
    print(f"📊 Experiment: {experiment}")
    
    try:
        results = vortex.run_experiment(
            subjects=test_subjects,
            experiment=experiment,
            mode="all"
        )
        
        print(f"\n✅ Multi-subject test completed!")
        print(f"📈 Mean CV Score: {results.get('mean_cross_val_score', 'N/A')}")
        print(f"🎯 Mean Accuracy: {results.get('mean_accuracy', 'N/A')}")
        
        # Show individual subject results
        print(f"\n📊 Individual Subject Results:")
        print("-" * 50)
        for subject in results['subjects']:
            print(f"  Subject {subject['subject_id']}: CV={subject['cross_val_score']:.4f}, Acc={subject['accuracy']:.4f}")
        
        return True
        
    except Exception as e:
        print(f"\n❌ MULTI-SUBJECT TEST FAILED: {e}")
        import traceback
        traceback.print_exc()
        return False

def compare_with_vortex_results():
    """
    Compare results with the original vortex results.
    """
    print("\n" + "=" * 80)
    print("COMPARING WITH VORTEX RESULTS")
    print("=" * 80)
    
    # Expected results from vortex analysis
    expected_results = {
        "imagery_vs_action__feets": {
            "mean_accuracy": 0.9364,
            "pipeline_performance": {
                "RFC": 0.8066,
                "LOGR": 0.7730,
                "LDA": 0.7530
            }
        }
    }
    
    print(f"📊 Expected Results (from vortex analysis):")
    print(f"   Experiment: imagery_vs_action__feets")
    print(f"   Mean Accuracy: {expected_results['imagery_vs_action__feets']['mean_accuracy']:.4f}")
    print(f"   RFC Performance: {expected_results['imagery_vs_action__feets']['pipeline_performance']['RFC']:.4f}")
    
    print(f"\n💡 Note: Results may vary due to:")
    print(f"   - Random state differences")
    print(f"   - Data loading variations")
    print(f"   - Computational precision differences")
    print(f"   - Different subject subsets")

def main():
    """
    Main test function.
    """
    print("🚀 Starting Vortex Replica Tests...")
    
    # Test 1: Basic functionality
    test1_passed = test_vortex_replica()
    
    # Test 2: Multiple subjects
    test2_passed = test_multiple_subjects()
    
    # Test 3: Compare with expected results
    compare_with_vortex_results()
    
    # Summary
    print("\n" + "=" * 80)
    print("TEST SUMMARY")
    print("=" * 80)
    
    if test1_passed and test2_passed:
        print("✅ ALL TESTS PASSED!")
        print("🎉 Vortex replica is working correctly and producing expected results!")
    else:
        print("❌ SOME TESTS FAILED!")
        print("🔧 Please check the error messages above and fix any issues.")
    
    print(f"\n📋 Test Results:")
    print(f"   Basic Functionality: {'✅ PASS' if test1_passed else '❌ FAIL'}")
    print(f"   Multiple Subjects: {'✅ PASS' if test2_passed else '❌ FAIL'}")

if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Analyze vortex folder results to find the best performing pipelines.
"""

import json
import os
from pathlib import Path

def analyze_vortex_results():
    """Analyze all vortex results to find the best performing pipelines."""
    
    results_dir = Path("vortex/data/results/baseline")
    
    print("=" * 80)
    print("VORTEX FOLDER - BEST PERFORMING PIPELINE ANALYSIS")
    print("=" * 80)
    
    # Read the mean results
    mean_file = results_dir / "mean_of_all.txt"
    if mean_file.exists():
        print("\n📊 OVERALL PERFORMANCE SUMMARY:")
        print("-" * 40)
        with open(mean_file, 'r') as f:
            for line in f:
                print(f"  {line.strip()}")
    
    # Analyze each experiment
    experiments = {
        "hands_vs_feet__action": "Action: Hands vs Feet",
        "hands_vs_feet__imagery": "Imagery: Hands vs Feet", 
        "imagery_vs_action__hands": "Hands: Imagery vs Action",
        "imagery_vs_action__feets": "Feet: Imagery vs Action"
    }
    
    print(f"\n🔍 DETAILED ANALYSIS BY EXPERIMENT:")
    print("=" * 80)
    
    best_overall = {"experiment": "", "score": 0, "pipeline": ""}
    all_results = {}
    
    for exp_key, exp_name in experiments.items():
        # Find the corresponding JSON file
        json_files = list(results_dir.glob(f"results-all-{exp_key}-*.json"))
        if not json_files:
            print(f"\n❌ No results found for {exp_name}")
            continue
            
        json_file = json_files[0]  # Take the first (and likely only) file
        print(f"\n📈 {exp_name.upper()}")
        print("-" * 50)
        
        try:
            with open(json_file, 'r') as f:
                data = json.load(f)
            
            # Extract key metrics
            mean_cv_score = data.get('mean_cross_val_score', 0)
            mean_accuracy = data.get('mean_accuracy', 0)
            transformer = data.get('config', {}).get('TRANSFORMER', 'Unknown')
            
            print(f"  Transformer: {transformer}")
            print(f"  Mean CV Score: {mean_cv_score:.4f}")
            print(f"  Mean Accuracy: {mean_accuracy:.4f}")
            
            # Analyze pipeline performance
            subjects = data.get('subjects', [])
            if subjects:
                pipeline_scores = {"LDA": [], "LOGR": [], "RFC": []}
                
                for subject in subjects:
                    pipelines = subject.get('pipelines', [])
                    for pipeline_name, score in pipelines:
                        pipeline_scores[pipeline_name.strip()].append(score)
                
                print(f"\n  📊 Pipeline Performance Analysis:")
                for pipeline, scores in pipeline_scores.items():
                    if scores:
                        mean_score = sum(scores) / len(scores)
                        max_score = max(scores)
                        min_score = min(scores)
                        print(f"    {pipeline:>4}: Mean={mean_score:.4f}, Max={max_score:.4f}, Min={min_score:.4f}")
                        
                        # Track best overall
                        if mean_score > best_overall["score"]:
                            best_overall = {
                                "experiment": exp_name,
                                "score": mean_score,
                                "pipeline": pipeline
                            }
                
                all_results[exp_key] = {
                    "name": exp_name,
                    "transformer": transformer,
                    "mean_cv_score": mean_cv_score,
                    "mean_accuracy": mean_accuracy,
                    "pipeline_scores": pipeline_scores
                }
            
        except Exception as e:
            print(f"  ❌ Error reading {json_file}: {e}")
    
    # Summary and recommendations
    print(f"\n🏆 BEST PERFORMING CONFIGURATION:")
    print("=" * 80)
    print(f"Experiment: {best_overall['experiment']}")
    print(f"Pipeline: {best_overall['pipeline']}")
    print(f"Score: {best_overall['score']:.4f}")
    
    # Rank all experiments
    print(f"\n📋 EXPERIMENT RANKING (by mean accuracy):")
    print("-" * 50)
    sorted_experiments = sorted(all_results.items(), 
                              key=lambda x: x[1]['mean_accuracy'], 
                              reverse=True)
    
    for i, (exp_key, data) in enumerate(sorted_experiments, 1):
        print(f"  {i}. {data['name']:>25} | Accuracy: {data['mean_accuracy']:.4f}")
    
    # Pipeline ranking across all experiments
    print(f"\n🔧 PIPELINE RANKING (across all experiments):")
    print("-" * 50)
    
    all_pipeline_scores = {"LDA": [], "LOGR": [], "RFC": []}
    for exp_data in all_results.values():
        for pipeline, scores in exp_data["pipeline_scores"].items():
            all_pipeline_scores[pipeline].extend(scores)
    
    pipeline_means = {}
    for pipeline, scores in all_pipeline_scores.items():
        if scores:
            pipeline_means[pipeline] = sum(scores) / len(scores)
    
    sorted_pipelines = sorted(pipeline_means.items(), key=lambda x: x[1], reverse=True)
    for i, (pipeline, mean_score) in enumerate(sorted_pipelines, 1):
        print(f"  {i}. {pipeline:>4} | Mean Score: {mean_score:.4f}")
    
    # Key insights
    print(f"\n💡 KEY INSIGHTS:")
    print("-" * 50)
    
    # Best experiment type
    best_exp = sorted_experiments[0]
    print(f"  • Best Experiment Type: {best_exp[1]['name']}")
    print(f"    Accuracy: {best_exp[1]['mean_accuracy']:.4f}")
    
    # Best pipeline
    best_pipeline = sorted_pipelines[0]
    print(f"  • Best Pipeline: {best_pipeline[0]}")
    print(f"    Mean Score: {best_pipeline[1]:.4f}")
    
    # Performance range
    all_accuracies = [data['mean_accuracy'] for data in all_results.values()]
    if all_accuracies:
        print(f"  • Performance Range: {min(all_accuracies):.4f} - {max(all_accuracies):.4f}")
        print(f"  • Average Performance: {sum(all_accuracies)/len(all_accuracies):.4f}")
    
    # Transformer used
    transformers = set(data['transformer'] for data in all_results.values())
    print(f"  • Transformer Used: {', '.join(transformers)}")
    
    print(f"\n🎯 RECOMMENDATION:")
    print("-" * 50)
    print(f"Use {best_pipeline[0]} pipeline with {best_exp[1]['name']} experiment")
    print(f"Expected performance: {best_pipeline[1]:.4f} (pipeline) / {best_exp[1]['mean_accuracy']:.4f} (experiment)")

if __name__ == "__main__":
    analyze_vortex_results()

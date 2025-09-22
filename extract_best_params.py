#!/usr/bin/env python3
"""
Extract and summarize the best hyperparameters from the fast_csp + random_forest search results.
"""

# Best hyperparameters found from the search results
best_params_by_experiment = {
    0: {
        'fast_csp__n_components': 10,
        'clf__n_estimators': 200,
        'clf__min_samples_split': 2,
        'clf__min_samples_leaf': 2,
        'clf__max_features': None,
        'clf__max_depth': None,
        'best_score': 0.7200
    },
    1: {
        'fast_csp__n_components': 16,
        'clf__n_estimators': 100,
        'clf__min_samples_split': 5,
        'clf__min_samples_leaf': 4,
        'clf__max_features': None,
        'clf__max_depth': 50,
        'best_score': 0.5600
    },
    2: {
        'fast_csp__n_components': 16,
        'clf__n_estimators': 500,
        'clf__min_samples_split': 2,
        'clf__min_samples_leaf': 1,
        'clf__max_features': 'log2',
        'clf__max_depth': 20,
        'best_score': 0.5867
    },
    3: {
        'fast_csp__n_components': 6,
        'clf__n_estimators': 300,
        'clf__min_samples_split': 5,
        'clf__min_samples_leaf': 2,
        'clf__max_features': None,
        'clf__max_depth': 50,
        'best_score': 0.5600
    },
    4: {
        'fast_csp__n_components': 8,
        'clf__n_estimators': 50,
        'clf__min_samples_split': 5,
        'clf__min_samples_leaf': 2,
        'clf__max_features': 'log2',
        'clf__max_depth': 50,
        'best_score': 0.6400
    },
    5: {
        'fast_csp__n_components': 10,
        'clf__n_estimators': 200,
        'clf__min_samples_split': 2,
        'clf__min_samples_leaf': 2,
        'clf__max_features': None,
        'clf__max_depth': None,
        'best_score': 0.5267
    }
}

def analyze_hyperparameters():
    print("=" * 80)
    print("FAST_CSP + RANDOM FOREST HYPERPARAMETER ANALYSIS")
    print("=" * 80)
    
    # Extract parameter values
    n_components = [params['fast_csp__n_components'] for params in best_params_by_experiment.values()]
    n_estimators = [params['clf__n_estimators'] for params in best_params_by_experiment.values()]
    min_samples_split = [params['clf__min_samples_split'] for params in best_params_by_experiment.values()]
    min_samples_leaf = [params['clf__min_samples_leaf'] for params in best_params_by_experiment.values()]
    max_features = [params['clf__max_features'] for params in best_params_by_experiment.values()]
    max_depth = [params['clf__max_depth'] for params in best_params_by_experiment.values()]
    scores = [params['best_score'] for params in best_params_by_experiment.values()]
    
    print(f"\nExperiment Results:")
    for exp, params in best_params_by_experiment.items():
        print(f"  Experiment {exp}: Score = {params['best_score']:.4f}")
        print(f"    n_components: {params['fast_csp__n_components']}")
        print(f"    n_estimators: {params['clf__n_estimators']}")
        print(f"    min_samples_split: {params['clf__min_samples_split']}")
        print(f"    min_samples_leaf: {params['clf__min_samples_leaf']}")
        print(f"    max_features: {params['clf__max_features']}")
        print(f"    max_depth: {params['clf__max_depth']}")
        print()
    
    print(f"\nParameter Analysis:")
    print(f"  n_components: {n_components} (range: {min(n_components)}-{max(n_components)})")
    print(f"  n_estimators: {n_estimators} (range: {min(n_estimators)}-{max(n_estimators)})")
    print(f"  min_samples_split: {min_samples_split} (range: {min(min_samples_split)}-{max(min_samples_split)})")
    print(f"  min_samples_leaf: {min_samples_leaf} (range: {min(min_samples_leaf)}-{max(min_samples_leaf)})")
    print(f"  max_features: {max_features}")
    print(f"  max_depth: {max_depth}")
    
    # Find most common values
    from collections import Counter
    print(f"\nMost Common Values:")
    print(f"  n_components: {Counter(n_components).most_common()}")
    print(f"  n_estimators: {Counter(n_estimators).most_common()}")
    print(f"  min_samples_split: {Counter(min_samples_split).most_common()}")
    print(f"  min_samples_leaf: {Counter(min_samples_leaf).most_common()}")
    print(f"  max_features: {Counter(max_features).most_common()}")
    print(f"  max_depth: {Counter(max_depth).most_common()}")
    
    # Find best overall configuration
    best_exp = max(best_params_by_experiment.keys(), key=lambda x: best_params_by_experiment[x]['best_score'])
    best_params = best_params_by_experiment[best_exp]
    
    print(f"\n" + "=" * 80)
    print("RECOMMENDED HYPERPARAMETERS (Best Overall Performance)")
    print("=" * 80)
    print(f"Best Experiment: {best_exp} (Score: {best_params['best_score']:.4f})")
    print(f"\nRecommended Configuration:")
    print(f"  fast_csp__n_components: {best_params['fast_csp__n_components']}")
    print(f"  clf__n_estimators: {best_params['clf__n_estimators']}")
    print(f"  clf__min_samples_split: {best_params['clf__min_samples_split']}")
    print(f"  clf__min_samples_leaf: {best_params['clf__min_samples_leaf']}")
    print(f"  clf__max_features: {best_params['clf__max_features']}")
    print(f"  clf__max_depth: {best_params['clf__max_depth']}")
    
    # Alternative configurations based on most common values
    print(f"\n" + "=" * 80)
    print("ALTERNATIVE CONFIGURATIONS")
    print("=" * 80)
    
    # Most common n_components
    most_common_n_components = Counter(n_components).most_common(1)[0][0]
    print(f"\nConfiguration 1 (Most Common n_components={most_common_n_components}):")
    print(f"  fast_csp__n_components: {most_common_n_components}")
    print(f"  clf__n_estimators: 200")
    print(f"  clf__min_samples_split: 2")
    print(f"  clf__min_samples_leaf: 2")
    print(f"  clf__max_features: None")
    print(f"  clf__max_depth: None")
    
    # Balanced configuration
    print(f"\nConfiguration 2 (Balanced):")
    print(f"  fast_csp__n_components: 8")
    print(f"  clf__n_estimators: 200")
    print(f"  clf__min_samples_split: 2")
    print(f"  clf__min_samples_leaf: 2")
    print(f"  clf__max_features: None")
    print(f"  clf__max_depth: None")

if __name__ == "__main__":
    analyze_hyperparameters()

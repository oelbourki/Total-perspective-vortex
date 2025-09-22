#!/usr/bin/env python3
"""
Vortex Replica Script
Replicates the exact functionality of the vortex folder to achieve the same results.
"""

import numpy as np
import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt

import mne
from mne.io import concatenate_raws
from mne.io.edf import read_raw_edf
from mne.datasets import eegbci
from mne import events_from_annotations, pick_types
from mne.channels import make_standard_montage
from mne.preprocessing import ICA

from sklearn.pipeline import make_pipeline
from sklearn.model_selection import ShuffleSplit, cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA

from joblib import dump
import json
import time
import os
from pathlib import Path

# Set MNE log level to critical to reduce output
mne.set_log_level("CRITICAL")

# Import the custom CSP implementation
import sys
sys.path.append('vortex/code')
from CSP import CSP

class VortexReplica:
    """
    Replicates the exact functionality of the vortex folder implementation.
    """
    
    def __init__(self, data_path="../data/"):
        self.data_path = data_path
        self.experiments = {
            "hands_vs_feet__action": ['do/hands', 'do/feet'],
            "hands_vs_feet__imagery": ['imagine/hands', 'imagine/feet'],
            "imagery_vs_action__hands": ['do/hands', 'imagine/hands'],
            "imagery_vs_action__feets": ['do/feet', 'imagine/feet'],
        }
        
    def fetch_data(self, subj_number):
        """
        Fetch data for a specific subject - replicates vortex/code/process.py fetch_data()
        """
        # Use the exact same runs as vortex
        run_execution = [5, 9, 13]  # (open and close both fists or both feet)
        run_imagery = [6, 10, 14]  # (imagine opening and closing both fists or both feet)
        
        raw_files = []
        
        for i, j in zip(run_execution, run_imagery):
            # Load EEG data for executing motor tasks
            raw_files_execution = [read_raw_edf(f, preload=True, stim_channel='auto') for f in
                                   eegbci.load_data(subj_number, i, self.data_path, update_path=True)]
            raw_execution = concatenate_raws(raw_files_execution)
            
            # Load EEG data for imagining motor tasks
            raw_files_imagery = [read_raw_edf(f, preload=True, stim_channel='auto') for f in
                                 eegbci.load_data(subj_number, j, self.data_path, update_path=True)]
            raw_imagery = concatenate_raws(raw_files_imagery)
            
            # Extract events and create annotations for executing motor tasks
            events, _ = mne.events_from_annotations(raw_execution, event_id=dict(T0=1, T1=2, T2=3))
            mapping = {1: 'rest', 2: 'do/feet', 3: 'do/hands'}
            annot_from_events = mne.annotations_from_events(
                events=events, event_desc=mapping, sfreq=raw_execution.info['sfreq'],
                orig_time=raw_execution.info['meas_date'])
            raw_execution.set_annotations(annot_from_events)
            
            # Extract events and create annotations for imagining motor tasks
            events, _ = mne.events_from_annotations(raw_imagery, event_id=dict(T0=1, T1=2, T2=3))
            mapping = {1: 'rest', 2: 'imagine/feet', 3: 'imagine/hands'}
            annot_from_events = mne.annotations_from_events(
                events=events, event_desc=mapping, sfreq=raw_imagery.info['sfreq'],
                orig_time=raw_imagery.info['meas_date'])
            raw_imagery.set_annotations(annot_from_events)
            
            # Append the processed raw data to the list
            raw_files.append(raw_execution)
            raw_files.append(raw_imagery)
            
        raw = concatenate_raws(raw_files)
        
        event, event_dict = events_from_annotations(raw)
        picks = pick_types(raw.info, meg=False, eeg=True, stim=False, eog=False, exclude='bads')
        
        return [raw, event, event_dict, picks]
    
    def prepare_data(self, raw, plot_it=False):
        """
        Prepare data - replicates vortex/code/process.py prepare_data()
        """
        eegbci.standardize(raw)  # set channel names
        montage = make_standard_montage("biosemi64")
        raw.set_montage(montage, on_missing='ignore')
        
        # plot
        if plot_it:
            montage = raw.get_montage()
            p = montage.plot()
            p = mne.viz.plot_raw(raw, scalings={"eeg": 75e-6})
            
        return raw
    
    def filter_data(self, raw, plot_it=None):
        """
        Filter data - replicates vortex/code/process.py filter_data()
        """
        raw.filter(7, 30, fir_design='firwin', skip_by_annotation='edge')
        if plot_it:
            p = mne.viz.plot_raw(raw, scalings={"eeg": 75e-6})
            plt.show()
        return raw
    
    def filter_eye_artifacts(self, raw, picks, method, plot_it=None):
        """
        Filter eye artifacts - replicates vortex/code/process.py filter_eye_artifacts()
        """
        raw_corrected = raw.copy()
        n_components = 20
        
        ica = ICA(n_components=n_components, method=method, fit_params=None, random_state=97)
        
        ica.fit(raw_corrected, picks=picks)
        
        [eog_indicies, scores] = ica.find_bads_eog(raw, ch_name='Fpz', threshold=1.5)
        ica.exclude.extend(eog_indicies)
        ica.apply(raw_corrected, n_pca_components=n_components, exclude=ica.exclude)
        
        if plot_it:
            ica.plot_components()
            ica.plot_scores(scores, exclude=eog_indicies)
            plt.show()
            
        return raw_corrected
    
    def fetch_events(self, data_filtered, tmin=-1., tmax=4.):
        """
        Fetch events - replicates vortex/code/process.py fetch_events()
        """
        events, event_ids = events_from_annotations(data_filtered)
        picks = mne.pick_types(data_filtered.info, meg=False, eeg=True, stim=False, eog=False, exclude='bads')
        epochs = mne.Epochs(data_filtered, events, event_ids, tmin, tmax, proj=True,
                            picks=picks, baseline=None, preload=True)
        labels = epochs.events[:, -1]
        return labels, epochs, picks
    
    def pre_process_data(self, subject_id, experiments):
        """
        Pre-process data - replicates vortex/code/process.py pre_process_data()
        """
        [raw, event, event_dict, picks] = self.fetch_data(subject_id)
        
        raw_prepared = self.prepare_data(raw)
        
        raw_filtered = self.filter_data(raw_prepared)
        
        # filter_eye_artifacts(raw_filtered, picks, "fastica")  # Commented out like in original
        
        labels, epochs, picks = self.fetch_events(raw_filtered)
        
        # Extract only the epochs corresponding to the selected labels
        selected_epochs = epochs[experiments]
        
        # Get the data and events from the selected epochs
        X = selected_epochs.get_data()
        y = selected_epochs.events[:, -1] - 1
        
        return [X, y, epochs]
    
    def pipeline_creation(self, X, y, transformer1, transformer2=None, transformer3=None):
        """
        Create pipelines - replicates vortex/code/train.py pipeline_creation()
        """
        cv = ShuffleSplit(10, test_size=0.2, random_state=42)
        
        lda = LDA(solver='lsqr', shrinkage='auto')
        log_reg = LogisticRegression(penalty='l1', solver='liblinear', multi_class='auto')
        rfc = RandomForestClassifier(n_estimators=100, random_state=42)
        
        final_result = []
        
        pipeline1 = make_pipeline(transformer1, lda)
        scores1 = cross_val_score(pipeline1, X, y, cv=cv, n_jobs=1)
        final_result.append(('LDA ', pipeline1, scores1))
        
        if transformer2:
            pipeline2 = make_pipeline(transformer2, log_reg)
            scores2 = cross_val_score(pipeline2, X, y, cv=cv, n_jobs=1)
            final_result.append(('LOGR', pipeline2, scores2))
            
        if transformer3:
            pipeline3 = make_pipeline(transformer3, rfc)
            scores3 = cross_val_score(pipeline3, X, y, cv=cv, n_jobs=1)
            final_result.append(('RFC', pipeline3, scores3))
            
        return final_result
    
    def train_data(self, X, y, transformer="FAST_CSP", run_all_pipelines=False):
        """
        Train data - replicates vortex/code/train.py train_data()
        """
        if transformer == "FAST_CSP":
            # using custom CSP transformers
            csp1 = CSP()
            
            if run_all_pipelines:
                csp2 = CSP()
                csp3 = CSP()
                return self.pipeline_creation(X, y, csp1, csp2, csp3)
            
            return self.pipeline_creation(X, y, csp1)
        else:
            raise ValueError(f"Unknown transformer: {transformer}")
    
    def save_pipeline(self, pipe, epochs_data_train, labels, subject_id, experiment_name):
        """
        Save pipeline - replicates vortex/code/train.py save_pipeline()
        """
        pipe = pipe.fit(epochs_data_train, labels)
        os.makedirs("../data/models", exist_ok=True)
        file_name = f"../data/models/model_subject_{subject_id}_{experiment_name}.joblib"
        dump(pipe, file_name)
        return file_name
    
    def predict(self, X, y, subject_id, experiment_name, is_single_subject=False):
        """
        Predict - replicates vortex/code/predict.py functionality
        """
        # Load the saved model
        model_path = f"../data/models/model_subject_{subject_id}_{experiment_name}.joblib"
        
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model not found: {model_path}")
        
        from joblib import load
        model = load(model_path)
        
        # Make predictions
        y_pred = model.predict(X)
        
        # Calculate accuracy
        accuracy = np.mean(y_pred == y)
        
        return accuracy
    
    def process_subject(self, subject_id, experiment, mode="all", is_single_subject=False):
        """
        Process a single subject - replicates vortex/code/mybci.py process_subject()
        """
        start_time_inner = time.time()
        [X, y, epochs] = self.pre_process_data(subject_id, self.experiments[experiment])
        
        result_inner = [0, 0]
        output = []
        output.append(f"----------------------------------------------[Subject {subject_id}]")
        stats = {
            'subject_id': subject_id,
            'pipelines': [],
            'cross_val_score': 0,
            'accuracy': 0
        }
        
        if mode == "train" or mode == "all":
            pipelines = self.train_data(X=X, y=y, transformer="FAST_CSP", run_all_pipelines=True)
            best_pipeline = {'cross_val_score': -1}
            
            for pipel in pipelines:
                cross_val_score = pipel[2].mean()
                pipeline_name = pipel[0]
                pipeline = pipel[1]
                output.append(f":--- [S{subject_id}] {pipeline_name} cross_val_score : {cross_val_score.round(2)}")
                
                if cross_val_score > best_pipeline['cross_val_score']:
                    best_pipeline = {'name': pipeline_name, 'cross_val_score': cross_val_score, 'pipeline': pipeline}
                stats['pipelines'].append((pipeline_name, cross_val_score))
            
            self.save_pipeline(best_pipeline['pipeline'], X, y, subject_id, experiment)
            result_inner[0] = best_pipeline['cross_val_score']
            stats['cross_val_score'] = result_inner[0]
        
        if mode == "predict" or mode == "all":
            prediction_result = self.predict(X, y, subject_id, experiment, is_single_subject)
            output.append(
                f":--- [S{subject_id}] Prediction accuracy: {'{:.2%}'.format(prediction_result).rstrip('0').rstrip('.')}")
            result_inner[1] = prediction_result
            stats['accuracy'] = result_inner[1]
        
        end_time_inner = time.time()
        time_cost_inner = end_time_inner - start_time_inner
        stats['time_cost'] = time_cost_inner
        
        print(*output, sep="\n")
        print(f":--- [S{subject_id}] time cost: {round(stats['time_cost'], 2)} seconds")
        
        return stats
    
    def run_experiment(self, subjects, experiment, mode="all"):
        """
        Run experiment for multiple subjects - replicates vortex/code/mybci.py main()
        """
        start_time = time.time()
        
        print(f"Experiment in study: ({self.experiments[experiment][0]}) <--VS--> ({self.experiments[experiment][1]})")
        calc_mean_for_all = True if len(subjects) > 1 else False
        
        cross_val_scores = []
        accuracy_scores = []
        final_stats = {
            'subjects_hash': "all" if len(subjects) == 109 else ''.join(map(str, subjects)),
            'config': {
                'SUBJECTS': subjects,
                'MODE': mode,
                'TRANSFORMER': 'FAST_CSP',
                'EXPERIMENT': experiment
            },
            'events': self.experiments[experiment],
            'subjects': [],
            'time_unit': "seconds"
        }
        
        for subject_id in subjects:
            result = self.process_subject(subject_id, experiment, mode, is_single_subject=not calc_mean_for_all)
            
            if mode == "train" or mode == "all":
                cross_val_scores.append(result['cross_val_score'])
            
            if mode == "predict" or mode == "all":
                accuracy_scores.append(result['accuracy'])
            
            final_stats['subjects'].append(result)
        
        if calc_mean_for_all:
            self.calculate_all_means(cross_val_scores, accuracy_scores, final_stats)
        
        final_stats['time_cost'] = time.time() - start_time
        print(f":--- Time Elapsed for all : {round(final_stats['time_cost'], 2)}")
        
        # Save results
        self.save_results(final_stats, experiment)
        
        return final_stats
    
    def calculate_all_means(self, cross_val_scores, accuracy_scores, final_stats):
        """
        Calculate means for all subjects - replicates vortex/code/mybci.py calculate_all_means()
        """
        print("\n----------------------------[Mean Scores for all subjects]----------------------------")
        if len(cross_val_scores) > 1:
            print(f":--- Mean cross_val : {np.mean(cross_val_scores).round(2)}")
            final_stats['mean_cross_val_score'] = np.mean(cross_val_scores)
        if len(accuracy_scores) > 1:
            print(f":--- Mean accuracy  : {np.mean(accuracy_scores).round(2)}")
            final_stats['mean_accuracy'] = np.mean(accuracy_scores)
    
    def save_results(self, final_stats, experiment):
        """
        Save results to JSON file - replicates vortex/code/mybci.py dump_result_to_json()
        """
        os.makedirs("../data/results", exist_ok=True)
        results_filename = f"../data/results/results-{final_stats['config']['MODE']}-{experiment}-{time.time()}-{final_stats['config']['TRANSFORMER']}-{final_stats['subjects_hash']}.json"
        
        with open(results_filename, 'w', encoding='utf-8') as f:
            json.dump(final_stats, f, ensure_ascii=False, indent=4)
        
        print(f"result of training+prediction are stored in \n[{results_filename}]")


def main():
    """
    Main function to run the vortex replica
    """
    print("=" * 80)
    print("VORTEX REPLICA - EXACT REPLICATION OF VORTEX FUNCTIONALITY")
    print("=" * 80)
    
    # Initialize the replica
    vortex = VortexReplica()
    
    # Test with a few subjects first
    test_subjects = [1, 2, 3, 4, 5]
    experiment = "imagery_vs_action__feets"  # Best performing experiment
    
    print(f"\n🧪 Testing with subjects: {test_subjects}")
    print(f"📊 Experiment: {experiment}")
    print(f"🔬 Mode: all (train + predict)")
    
    # Run the experiment
    results = vortex.run_experiment(
        subjects=test_subjects,
        experiment=experiment,
        mode="all"
    )
    
    print(f"\n✅ Experiment completed successfully!")
    print(f"📈 Mean CV Score: {results.get('mean_cross_val_score', 'N/A')}")
    print(f"🎯 Mean Accuracy: {results.get('mean_accuracy', 'N/A')}")
    
    # Show pipeline performance
    print(f"\n📊 Pipeline Performance Summary:")
    print("-" * 50)
    
    pipeline_scores = {"LDA": [], "LOGR": [], "RFC": []}
    for subject in results['subjects']:
        pipelines = subject.get('pipelines', [])
        for pipeline_name, score in pipelines:
            pipeline_scores[pipeline_name.strip()].append(score)
    
    for pipeline, scores in pipeline_scores.items():
        if scores:
            mean_score = sum(scores) / len(scores)
            print(f"  {pipeline:>4}: {mean_score:.4f}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Real-time Prediction System for EEG BCI
Implements the mandatory real-time prediction requirement (0-2 seconds).
"""

import numpy as np
import time
import threading
from queue import Queue, Empty
from typing import Optional, Callable, Dict, Any, List
import warnings
warnings.filterwarnings('ignore')

from pipeline import BCI_Pipeline
from data_processor import DataProcessor

class RealTimePredictor:
    """
    Real-time EEG prediction system.
    Implements the mandatory requirement for real-time prediction within 0-2 seconds.
    """
    
    def __init__(self, pipeline: BCI_Pipeline, 
                 buffer_size: int = 1000,
                 prediction_interval: float = 0.1):
        """
        Initialize real-time predictor.
        
        Args:
            pipeline: Trained BCI pipeline
            buffer_size: Size of the data buffer
            prediction_interval: Interval between predictions (seconds)
        """
        self.pipeline = pipeline
        self.buffer_size = buffer_size
        self.prediction_interval = prediction_interval
        
        # Data buffer
        self.buffer = Queue(maxsize=buffer_size)
        self.buffer_lock = threading.Lock()
        
        # Prediction state
        self.is_running = False
        self.prediction_thread = None
        self.last_prediction = None
        self.last_prediction_time = None
        
        # Callbacks
        self.prediction_callback = None
        self.error_callback = None
        
        # Statistics
        self.prediction_count = 0
        self.total_prediction_time = 0.0
        self.prediction_times = []
    
    def start(self) -> None:
        """Start the real-time prediction system."""
        if self.is_running:
            print("Real-time predictor is already running")
            return
        
        self.is_running = True
        self.prediction_thread = threading.Thread(target=self._prediction_loop)
        self.prediction_thread.daemon = True
        self.prediction_thread.start()
        
        print("Real-time predictor started")
    
    def stop(self) -> None:
        """Stop the real-time prediction system."""
        if not self.is_running:
            print("Real-time predictor is not running")
            return
        
        self.is_running = False
        if self.prediction_thread:
            self.prediction_thread.join(timeout=1.0)
        
        print("Real-time predictor stopped")
    
    def add_data(self, data: np.ndarray) -> None:
        """
        Add new data to the buffer.
        
        Args:
            data: New EEG data (n_channels, n_times)
        """
        with self.buffer_lock:
            try:
                self.buffer.put_nowait(data)
            except:
                # Buffer is full, remove oldest data
                try:
                    self.buffer.get_nowait()
                    self.buffer.put_nowait(data)
                except Empty:
                    pass
    
    def get_latest_prediction(self) -> Optional[Dict[str, Any]]:
        """
        Get the latest prediction.
        
        Returns:
            Latest prediction dictionary or None
        """
        return self.last_prediction
    
    def set_prediction_callback(self, callback: Callable[[Dict[str, Any]], None]) -> None:
        """
        Set callback function for predictions.
        
        Args:
            callback: Function to call with prediction results
        """
        self.prediction_callback = callback
    
    def set_error_callback(self, callback: Callable[[Exception], None]) -> None:
        """
        Set callback function for errors.
        
        Args:
            callback: Function to call with error information
        """
        self.error_callback = callback
    
    def _prediction_loop(self) -> None:
        """Main prediction loop running in separate thread."""
        while self.is_running:
            try:
                # Get data from buffer
                data = self._get_buffered_data()
                
                if data is not None:
                    # Make prediction
                    start_time = time.time()
                    prediction = self._make_prediction(data)
                    prediction_time = time.time() - start_time
                    
                    # Update statistics
                    self.prediction_count += 1
                    self.total_prediction_time += prediction_time
                    self.prediction_times.append(prediction_time)
                    
                    # Store prediction
                    self.last_prediction = prediction
                    self.last_prediction_time = time.time()
                    
                    # Call prediction callback
                    if self.prediction_callback:
                        self.prediction_callback(prediction)
                    
                    # Check if prediction was made within 2 seconds
                    if prediction_time > 2.0:
                        print(f"Warning: Prediction took {prediction_time:.3f} seconds (exceeds 2s requirement)")
                
                # Wait for next prediction interval
                time.sleep(self.prediction_interval)
                
            except Exception as e:
                if self.error_callback:
                    self.error_callback(e)
                else:
                    print(f"Error in prediction loop: {e}")
    
    def _get_buffered_data(self) -> Optional[np.ndarray]:
        """
        Get data from buffer for prediction.
        
        Returns:
            Buffered data or None
        """
        with self.buffer_lock:
            if self.buffer.empty():
                return None
            
            # Get all available data
            data_list = []
            while not self.buffer.empty():
                try:
                    data = self.buffer.get_nowait()
                    data_list.append(data)
                except Empty:
                    break
            
            if not data_list:
                return None
            
            # Combine data
            if len(data_list) == 1:
                return data_list[0]
            else:
                return np.concatenate(data_list, axis=1)
    
    def _make_prediction(self, data: np.ndarray) -> Dict[str, Any]:
        """
        Make prediction on data.
        
        Args:
            data: Input data (n_channels, n_times)
            
        Returns:
            Prediction dictionary
        """
        # Reshape data for pipeline (add epoch dimension)
        data_reshaped = data.reshape(1, data.shape[0], data.shape[1])
        
        # Make prediction
        prediction = self.pipeline.predict(data_reshaped)[0]
        probabilities = self.pipeline.predict_proba(data_reshaped)[0]
        
        # Get prediction confidence
        confidence = np.max(probabilities)
        
        return {
            'prediction': prediction,
            'probabilities': probabilities,
            'confidence': confidence,
            'timestamp': time.time(),
            'data_shape': data.shape
        }
    
    def get_statistics(self) -> Dict[str, Any]:
        """
        Get prediction statistics.
        
        Returns:
            Statistics dictionary
        """
        if self.prediction_count == 0:
            return {
                'prediction_count': 0,
                'average_prediction_time': 0.0,
                'max_prediction_time': 0.0,
                'min_prediction_time': 0.0,
                'predictions_within_2s': 0,
                'predictions_within_2s_percentage': 0.0
            }
        
        predictions_within_2s = sum(1 for t in self.prediction_times if t <= 2.0)
        
        return {
            'prediction_count': self.prediction_count,
            'average_prediction_time': self.total_prediction_time / self.prediction_count,
            'max_prediction_time': max(self.prediction_times),
            'min_prediction_time': min(self.prediction_times),
            'predictions_within_2s': predictions_within_2s,
            'predictions_within_2s_percentage': (predictions_within_2s / self.prediction_count) * 100
        }

class SimulatedRealTimePredictor:
    """
    Simulated real-time predictor for testing and demonstration.
    """
    
    def __init__(self, pipeline: BCI_Pipeline, 
                 data_processor: DataProcessor,
                 subject_id: int,
                 experiment: str = "imagery_vs_action__feets"):
        """
        Initialize simulated real-time predictor.
        
        Args:
            pipeline: Trained BCI pipeline
            data_processor: Data processor for loading data
            subject_id: Subject ID
            experiment: Experiment type
        """
        self.pipeline = pipeline
        self.data_processor = data_processor
        self.subject_id = subject_id
        self.experiment = experiment
        
        # Load data for simulation
        self.data = self.data_processor.load_subject(subject_id, experiment)
        self.epochs = self.data['epochs']
        self.labels = self.data['y']
        
        # Simulation state
        self.current_epoch = 0
        self.is_running = False
        self.predictions = []
        self.prediction_times = []
    
    def simulate_realtime(self, duration: float = 60.0, 
                         epoch_interval: float = 2.0) -> List[Dict[str, Any]]:
        """
        Simulate real-time prediction.
        
        Args:
            duration: Simulation duration in seconds
            epoch_interval: Interval between epochs in seconds
            
        Returns:
            List of prediction results
        """
        self.is_running = True
        self.predictions = []
        self.prediction_times = []
        
        start_time = time.time()
        epoch_count = 0
        
        print(f"Starting real-time simulation for {duration} seconds...")
        print(f"Epoch interval: {epoch_interval} seconds")
        
        while self.is_running and (time.time() - start_time) < duration:
            if self.current_epoch >= len(self.epochs):
                print("All epochs processed")
                break
            
            # Get current epoch data
            epoch_data = self.epochs[self.current_epoch].get_data()[0]  # (n_channels, n_times)
            true_label = self.labels[self.current_epoch]
            
            # Make prediction
            prediction_start = time.time()
            prediction = self.pipeline.predict(epoch_data.reshape(1, epoch_data.shape[0], epoch_data.shape[1]))[0]
            probabilities = self.pipeline.predict_proba(epoch_data.reshape(1, epoch_data.shape[0], epoch_data.shape[1]))[0]
            prediction_time = time.time() - prediction_start
            
            # Store results
            result = {
                'epoch': self.current_epoch,
                'prediction': prediction,
                'true_label': true_label,
                'probabilities': probabilities,
                'confidence': np.max(probabilities),
                'prediction_time': prediction_time,
                'timestamp': time.time(),
                'correct': prediction == true_label
            }
            
            self.predictions.append(result)
            self.prediction_times.append(prediction_time)
            
            # Print results
            print(f"Epoch {self.current_epoch:2d}: "
                  f"Prediction={prediction}, "
                  f"True={true_label}, "
                  f"Correct={prediction == true_label}, "
                  f"Time={prediction_time:.3f}s, "
                  f"Confidence={np.max(probabilities):.3f}")
            
            # Check if prediction was made within 2 seconds
            if prediction_time > 2.0:
                print(f"  WARNING: Prediction took {prediction_time:.3f} seconds (exceeds 2s requirement)")
            
            self.current_epoch += 1
            epoch_count += 1
            
            # Wait for next epoch
            time.sleep(epoch_interval)
        
        self.is_running = False
        
        # Calculate statistics
        self._print_statistics()
        
        return self.predictions
    
    def _print_statistics(self) -> None:
        """Print simulation statistics."""
        if not self.predictions:
            print("No predictions made")
            return
        
        total_predictions = len(self.predictions)
        correct_predictions = sum(1 for p in self.predictions if p['correct'])
        accuracy = correct_predictions / total_predictions
        
        avg_prediction_time = np.mean(self.prediction_times)
        max_prediction_time = np.max(self.prediction_times)
        min_prediction_time = np.min(self.prediction_times)
        
        predictions_within_2s = sum(1 for t in self.prediction_times if t <= 2.0)
        within_2s_percentage = (predictions_within_2s / total_predictions) * 100
        
        print("\n" + "="*60)
        print("REAL-TIME PREDICTION STATISTICS")
        print("="*60)
        print(f"Total predictions: {total_predictions}")
        print(f"Correct predictions: {correct_predictions}")
        print(f"Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
        print(f"Average prediction time: {avg_prediction_time:.3f}s")
        print(f"Max prediction time: {max_prediction_time:.3f}s")
        print(f"Min prediction time: {min_prediction_time:.3f}s")
        print(f"Predictions within 2s: {predictions_within_2s}/{total_predictions} ({within_2s_percentage:.1f}%)")
        
        if within_2s_percentage >= 100:
            print("✅ REAL-TIME REQUIREMENT MET: All predictions made within 2 seconds")
        else:
            print("❌ REAL-TIME REQUIREMENT NOT MET: Some predictions exceeded 2 seconds")
        
        print("="*60)
    
    def stop_simulation(self) -> None:
        """Stop the simulation."""
        self.is_running = False
        print("Simulation stopped")




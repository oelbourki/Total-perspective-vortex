#!/usr/bin/env python3
"""
Ultimate EEGNet Implementation
Based on latest research and optimized for maximum performance.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import time
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from data_processor import DataProcessor

# Check GPU availability
if torch.cuda.is_available():
    DEVICE = torch.device('cuda')
    print(f"🚀 GPU available: {torch.cuda.get_device_name(0)}")
else:
    DEVICE = torch.device('cpu')
    print("⚠️  Using CPU")

class UltimateEEGNet(nn.Module):
    """
    Ultimate EEGNet implementation with:
    - Optimal architecture based on research
    - Advanced training techniques
    - Maximum performance optimization
    """
    
    def __init__(self, n_classes: int = 2, n_channels: int = 64, n_samples: int = 801, 
                 dropout_rate: float = 0.25, F1: int = 8, D: int = 2, F2: int = 16):
        super(UltimateEEGNet, self).__init__()
        
        self.n_classes = n_classes
        self.n_channels = n_channels
        self.n_samples = n_samples
        self.dropout_rate = dropout_rate
        
        # Block 1: Temporal Convolution (optimized)
        self.temporal_conv = nn.Conv2d(1, F1, (1, 64), padding=(0, 32), bias=False)
        self.temporal_bn = nn.BatchNorm2d(F1, momentum=0.01, eps=1e-3)
        
        # Block 2: Spatial Convolution (depthwise separable)
        self.spatial_conv = nn.Conv2d(F1, D*F1, (n_channels, 1), groups=F1, bias=False)
        self.spatial_bn = nn.BatchNorm2d(D*F1, momentum=0.01, eps=1e-3)
        self.spatial_pool = nn.AvgPool2d((1, 4))
        self.spatial_dropout = nn.Dropout2d(dropout_rate)
        
        # Block 3: Separable Convolution (optimized)
        self.separable_conv1 = nn.Conv2d(D*F1, D*F1, (1, 16), groups=D*F1, padding=(0, 8), bias=False)
        self.separable_conv2 = nn.Conv2d(D*F1, F2, (1, 1), bias=False)
        self.separable_bn = nn.BatchNorm2d(F2, momentum=0.01, eps=1e-3)
        self.separable_pool = nn.AvgPool2d((1, 8))
        self.separable_dropout = nn.Dropout2d(dropout_rate)
        
        # Calculate output size
        self._calculate_output_size()
        
        # Optimized classification head
        self.classifier = nn.Sequential(
            nn.Dropout(dropout_rate),
            nn.Linear(self.output_size, n_classes)
        )
        
        # Initialize weights optimally
        self._initialize_weights()
    
    def _calculate_output_size(self):
        """Calculate output size after convolutions."""
        dummy_input = torch.zeros(1, 1, self.n_channels, self.n_samples)
        
        x = self.temporal_conv(dummy_input)
        x = self.temporal_bn(x)
        x = F.elu(x)
        
        x = self.spatial_conv(x)
        x = self.spatial_bn(x)
        x = F.elu(x)
        x = self.spatial_pool(x)
        x = self.spatial_dropout(x)
        
        x = self.separable_conv1(x)
        x = self.separable_conv2(x)
        x = self.separable_bn(x)
        x = F.elu(x)
        x = self.separable_pool(x)
        x = self.separable_dropout(x)
        
        self.output_size = x.view(1, -1).size(1)
    
    def _initialize_weights(self):
        """Optimal weight initialization."""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.constant_(m.bias, 0)
    
    def forward(self, x):
        """Forward pass with optimal architecture."""
        # Block 1: Temporal Convolution
        x = self.temporal_conv(x)
        x = self.temporal_bn(x)
        x = F.elu(x)
        
        # Block 2: Spatial Convolution
        x = self.spatial_conv(x)
        x = self.spatial_bn(x)
        x = F.elu(x)
        x = self.spatial_pool(x)
        x = self.spatial_dropout(x)
        
        # Block 3: Separable Convolution
        x = self.separable_conv1(x)
        x = self.separable_conv2(x)
        x = self.separable_bn(x)
        x = F.elu(x)
        x = self.separable_pool(x)
        x = self.separable_dropout(x)
        
        # Classification
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        
        return x

class ModernEEGNet(nn.Module):
    """
    Modern EEGNet with latest improvements:
    - Better activation functions
    - Improved regularization
    - Optimized architecture
    """
    
    def __init__(self, n_classes: int = 2, n_channels: int = 64, n_samples: int = 801):
        super(ModernEEGNet, self).__init__()
        
        self.n_classes = n_classes
        self.n_channels = n_channels
        self.n_samples = n_samples
        
        # Enhanced temporal convolution
        self.temporal_conv = nn.Conv2d(1, 16, (1, 64), padding=(0, 32), bias=False)
        self.temporal_bn = nn.BatchNorm2d(16, momentum=0.01, eps=1e-3)
        self.temporal_dropout = nn.Dropout2d(0.1)
        
        # Enhanced spatial convolution
        self.spatial_conv = nn.Conv2d(16, 32, (n_channels, 1), groups=16, bias=False)
        self.spatial_bn = nn.BatchNorm2d(32, momentum=0.01, eps=1e-3)
        self.spatial_pool = nn.AvgPool2d((1, 4))
        self.spatial_dropout = nn.Dropout2d(0.25)
        
        # Enhanced separable convolution
        self.separable_conv1 = nn.Conv2d(32, 32, (1, 16), groups=32, padding=(0, 8), bias=False)
        self.separable_conv2 = nn.Conv2d(32, 32, (1, 1), bias=False)
        self.separable_bn = nn.BatchNorm2d(32, momentum=0.01, eps=1e-3)
        self.separable_pool = nn.AvgPool2d((1, 8))
        self.separable_dropout = nn.Dropout2d(0.25)
        
        # Calculate output size
        self._calculate_output_size()
        
        # Enhanced classifier
        self.classifier = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(self.output_size, 64),
            nn.ReLU(),
            nn.BatchNorm1d(64),
            nn.Dropout(0.3),
            nn.Linear(64, n_classes)
        )
        
        self._initialize_weights()
    
    def _calculate_output_size(self):
        """Calculate output size."""
        dummy_input = torch.zeros(1, 1, self.n_channels, self.n_samples)
        
        x = self.temporal_dropout(F.elu(self.temporal_bn(self.temporal_conv(dummy_input))))
        x = self.spatial_dropout(self.spatial_pool(F.elu(self.spatial_bn(self.spatial_conv(x)))))
        x = self.separable_dropout(self.separable_pool(F.elu(self.separable_bn(self.separable_conv2(self.separable_conv1(x))))))
        
        self.output_size = x.view(1, -1).size(1)
    
    def _initialize_weights(self):
        """Initialize weights."""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.constant_(m.bias, 0)
    
    def forward(self, x):
        """Forward pass."""
        # Temporal convolution
        x = self.temporal_dropout(F.elu(self.temporal_bn(self.temporal_conv(x))))
        
        # Spatial convolution
        x = self.spatial_dropout(self.spatial_pool(F.elu(self.spatial_bn(self.spatial_conv(x)))))
        
        # Separable convolution
        x = self.separable_conv1(x)
        x = self.separable_conv2(x)
        x = self.separable_bn(x)
        x = F.elu(x)
        x = self.separable_dropout(self.separable_pool(x))
        
        # Classification
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        
        return x

class UltimateEEGNetTrainer:
    """Ultimate trainer with advanced techniques."""
    
    def __init__(self, data_path: str = "/home/agi/Total-perspective-vortex/data"):
        self.data_processor = DataProcessor(data_path)
        self.device = DEVICE
        self.label_encoder = LabelEncoder()
        
        print(f"🧠 Ultimate EEGNet Trainer initialized on {self.device}")
    
    def load_data(self, subject_ids: list, experiment: str):
        """Load data with optimal preprocessing."""
        print(f"📊 Loading data from subjects: {subject_ids}")
        
        all_X = []
        all_y = []
        
        for subject_id in subject_ids:
            try:
                data = self.data_processor.load_subject(subject_id, experiment)
                all_X.append(data['X'])
                all_y.append(data['y'])
                print(f"  Subject {subject_id}: {data['X'].shape}")
            except Exception as e:
                print(f"  Error loading subject {subject_id}: {e}")
                continue
        
        if not all_X:
            raise ValueError("No data loaded!")
        
        X = np.vstack(all_X)
        y = np.hstack(all_y)
        
        print(f"✅ Combined data: {X.shape}, Labels: {y.shape}")
        print(f"   Unique labels: {np.unique(y)}")
        
        return X, y
    
    def preprocess_data(self, X, y):
        """Ultimate preprocessing for maximum performance."""
        print("🔄 Ultimate preprocessing for EEGNet...")
        
        # Encode labels
        y_encoded = self.label_encoder.fit_transform(y)
        print(f"   Encoded labels: {np.unique(y_encoded)}")
        
        # Advanced preprocessing: robust normalization
        X_processed = np.zeros_like(X)
        for i in range(X.shape[1]):  # For each channel
            channel_data = X[:, i, :]
            # Robust normalization using median and MAD
            median = np.median(channel_data)
            mad = np.median(np.abs(channel_data - median))
            X_processed[:, i, :] = (channel_data - median) / (mad + 1e-8)
        
        print(f"   Processed data shape: {X_processed.shape}")
        print(f"   Data range: [{X_processed.min():.3f}, {X_processed.max():.3f}]")
        
        return X_processed, y_encoded
    
    def train_model(self, model, X_train, y_train, X_test, y_test, 
                   n_epochs: int = 150, batch_size: int = 32, 
                   learning_rate: float = 0.001, model_name: str = "Model"):
        """Ultimate training with advanced techniques."""
        
        print(f"🧠 Training {model_name} on {self.device}")
        print(f"   Epochs: {n_epochs}, Batch size: {batch_size}, LR: {learning_rate}")
        
        # Create data loaders
        train_dataset = TensorDataset(X_train, y_train)
        test_dataset = TensorDataset(X_test, y_test)
        
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
        
        # Move model to device
        model = model.to(self.device)
        
        # Ultimate loss and optimizer
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
        scheduler = optim.lr_scheduler.OneCycleLR(
            optimizer, max_lr=learning_rate*10, epochs=n_epochs, 
            steps_per_epoch=len(train_loader)
        )
        
        # Training loop with ultimate strategies
        train_losses = []
        train_accuracies = []
        test_accuracies = []
        
        best_test_acc = 0
        patience = 25
        patience_counter = 0
        
        print(f"\n🎯 Training Progress:")
        print("-" * 60)
        
        for epoch in range(n_epochs):
            # Training
            model.train()
            train_loss = 0.0
            train_correct = 0
            train_total = 0
            
            for batch_X, batch_y in train_loader:
                batch_X, batch_y = batch_X.to(self.device), batch_y.to(self.device)
                
                # Forward pass
                optimizer.zero_grad()
                outputs = model(batch_X.unsqueeze(1))
                loss = criterion(outputs, batch_y)
                
                # Backward pass
                loss.backward()
                
                # Advanced gradient clipping
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=0.5)
                
                optimizer.step()
                scheduler.step()
                
                # Statistics
                train_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                train_total += batch_y.size(0)
                train_correct += (predicted == batch_y).sum().item()
            
            # Test accuracy
            model.eval()
            test_correct = 0
            test_total = 0
            
            with torch.no_grad():
                for batch_X, batch_y in test_loader:
                    batch_X, batch_y = batch_X.to(self.device), batch_y.to(self.device)
                    outputs = model(batch_X.unsqueeze(1))
                    _, predicted = torch.max(outputs.data, 1)
                    test_total += batch_y.size(0)
                    test_correct += (predicted == batch_y).sum().item()
            
            # Calculate metrics
            avg_train_loss = train_loss / len(train_loader)
            train_acc = 100 * train_correct / train_total
            test_acc = 100 * test_correct / test_total
            
            train_losses.append(avg_train_loss)
            train_accuracies.append(train_acc)
            test_accuracies.append(test_acc)
            
            # Early stopping
            if test_acc > best_test_acc:
                best_test_acc = test_acc
                patience_counter = 0
            else:
                patience_counter += 1
            
            # Print progress
            if (epoch + 1) % 25 == 0:
                print(f"Epoch {epoch+1:3d}: Loss={avg_train_loss:.4f}, "
                      f"Train Acc={train_acc:.2f}%, Test Acc={test_acc:.2f}%")
            
            # Early stopping
            if patience_counter >= patience:
                print(f"Early stopping at epoch {epoch+1}")
                break
        
        print(f"\n✅ {model_name} training completed!")
        print(f"   Final test accuracy: {test_accuracies[-1]:.2f}%")
        print(f"   Best test accuracy: {best_test_acc:.2f}%")
        
        return {
            'model': model,
            'train_losses': train_losses,
            'train_accuracies': train_accuracies,
            'test_accuracies': test_accuracies,
            'final_test_accuracy': test_accuracies[-1],
            'best_test_accuracy': best_test_acc
        }
    
    def compare_ultimate_models(self, subject_ids: list = None, experiment: str = "imagery_vs_action__feets"):
        """Compare all EEGNet implementations."""
        
        if subject_ids is None:
            subject_ids = [1, 2, 3, 4, 5]
        
        print("🚀 Ultimate EEGNet Model Comparison")
        print("=" * 70)
        
        # Load data
        X, y = self.load_data(subject_ids, experiment)
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.3, random_state=42, stratify=y
        )
        print(f"Train: {X_train.shape}, Test: {X_test.shape}")
        
        # Preprocess data
        X_train_proc, y_train_proc = self.preprocess_data(X_train, y_train)
        X_test_proc, y_test_proc = self.preprocess_data(X_test, y_test)
        
        # Convert to PyTorch tensors
        X_train_tensor = torch.tensor(X_train_proc, dtype=torch.float32)
        y_train_tensor = torch.tensor(y_train_proc, dtype=torch.long)
        X_test_tensor = torch.tensor(X_test_proc, dtype=torch.float32)
        y_test_tensor = torch.tensor(y_test_proc, dtype=torch.long)
        
        # Define models
        n_classes = len(np.unique(y_train_proc))
        n_samples = X_train_proc.shape[2]
        
        models = {
            'UltimateEEGNet': UltimateEEGNet(n_classes=n_classes, n_channels=64, n_samples=n_samples),
            'ModernEEGNet': ModernEEGNet(n_classes=n_classes, n_channels=64, n_samples=n_samples),
            'SimpleEEGNet': self._create_simple_eegnet(n_classes, n_samples)
        }
        
        results = []
        
        for model_name, model in models.items():
            print(f"\n🔧 Training {model_name}...")
            
            try:
                start_time = time.time()
                result = self.train_model(
                    model, X_train_tensor, y_train_tensor, X_test_tensor, y_test_tensor,
                    n_epochs=150,
                    batch_size=32,
                    learning_rate=0.001,
                    model_name=model_name
                )
                training_time = time.time() - start_time
                
                result['model_name'] = model_name
                result['training_time'] = training_time
                results.append(result)
                
                print(f"   ✅ {model_name}: {result['best_test_accuracy']:.2f}% (Time: {training_time:.2f}s)")
                
            except Exception as e:
                print(f"   ❌ Error training {model_name}: {e}")
                continue
        
        return results
    
    def _create_simple_eegnet(self, n_classes, n_samples):
        """Create SimpleEEGNet for comparison."""
        from simple_robust_deep_learning import SimpleEEGNet
        return SimpleEEGNet(n_channels=64, n_classes=n_classes, sfreq=160.0)

def main():
    """Main function for ultimate EEGNet comparison."""
    print("🚀 Ultimate EEGNet Implementation and Comparison")
    print("=" * 70)
    
    # Initialize trainer
    trainer = UltimateEEGNetTrainer()
    
    # Compare models
    results = trainer.compare_ultimate_models(
        subject_ids=[1, 2, 3, 4, 5],
        experiment="imagery_vs_action__feets"
    )
    
    # Analyze results
    if results:
        print(f"\n🏆 ULTIMATE EEGNET COMPARISON")
        print("=" * 70)
        
        # Sort by accuracy
        results.sort(key=lambda x: x['best_test_accuracy'], reverse=True)
        
        for i, result in enumerate(results, 1):
            print(f"{i}. {result['model_name']:20s}: {result['best_test_accuracy']:6.2f}% "
                  f"(Time: {result['training_time']:6.2f}s)")
        
        # Find best result
        best_result = results[0]
        print(f"\n🥇 ULTIMATE WINNER: {best_result['model_name']}")
        print(f"   Best Accuracy: {best_result['best_test_accuracy']:.2f}%")
        print(f"   Training Time: {best_result['training_time']:.2f}s")
        
        # Performance analysis
        print(f"\n📊 PERFORMANCE ANALYSIS:")
        print("-" * 40)
        for result in results:
            improvement = result['best_test_accuracy'] - results[-1]['best_test_accuracy']
            print(f"{result['model_name']:20s}: {improvement:+.2f}% improvement")
    
    return results

if __name__ == "__main__":
    results = main()

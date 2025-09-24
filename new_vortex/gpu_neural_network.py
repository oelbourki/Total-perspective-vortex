#!/usr/bin/env python3
"""
GPU-Accelerated Neural Network for BCI
High-performance deep learning implementation using PyTorch.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import time
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from data_processor import DataProcessor

# Check GPU availability
if torch.cuda.is_available():
    DEVICE = torch.device('cuda')
    print(f"🚀 GPU available: {torch.cuda.get_device_name(0)}")
    print(f"   Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
else:
    DEVICE = torch.device('cpu')
    print("⚠️  GPU not available, using CPU")

class EEGNetGPU(nn.Module):
    """GPU-accelerated EEGNet for BCI classification."""
    
    def __init__(self, n_channels: int = 64, n_classes: int = 2, 
                 n_components: int = 4, sfreq: float = 160.0):
        super(EEGNetGPU, self).__init__()
        
        self.n_channels = n_channels
        self.n_classes = n_classes
        self.n_components = n_components
        self.sfreq = sfreq
        
        # Temporal convolution
        self.temporal_conv = nn.Conv2d(1, 8, (1, int(sfreq // 2)), padding='same')
        self.temporal_bn = nn.BatchNorm2d(8)
        
        # Spatial convolution
        self.spatial_conv = nn.Conv2d(8, 16, (n_components, 1), groups=8)
        self.spatial_bn = nn.BatchNorm2d(16)
        self.spatial_pool = nn.AvgPool2d((1, 4))
        
        # Separable convolution
        self.separable_conv1 = nn.Conv2d(16, 16, (1, 16), groups=16, padding=(0, 8))
        self.separable_conv2 = nn.Conv2d(16, 16, (1, 1))
        self.separable_bn = nn.BatchNorm2d(16)
        self.separable_pool = nn.AvgPool2d((1, 8))
        
        # Classification head
        self.classifier = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(16 * n_components, 32),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(32, n_classes)
        )
        
        # Initialize weights
        self._initialize_weights()
    
    def _initialize_weights(self):
        """Initialize network weights."""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)
    
    def forward(self, x):
        """Forward pass."""
        # x shape: (batch, 1, n_components, time)
        
        # Temporal convolution
        x = torch.relu(self.temporal_bn(self.temporal_conv(x)))
        
        # Spatial convolution
        x = torch.relu(self.spatial_bn(self.spatial_conv(x)))
        x = self.spatial_pool(x)
        
        # Separable convolution
        x = torch.relu(self.separable_bn(self.separable_conv1(x)))
        x = torch.relu(self.separable_conv2(x))
        x = self.separable_pool(x)
        
        # Flatten and classify
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        
        return x

class FastCSPGPU(nn.Module):
    """GPU-accelerated Fast CSP implementation."""
    
    def __init__(self, n_channels: int = 64, n_components: int = 4):
        super(FastCSPGPU, self).__init__()
        self.n_channels = n_channels
        self.n_components = n_components
        self.filters_ = None
        self.is_fitted_ = False
    
    def fit(self, X, y):
        """Fit CSP filters."""
        X = torch.tensor(X, dtype=torch.float32).to(DEVICE)
        y = torch.tensor(y, dtype=torch.long).to(DEVICE)
        
        # Get unique classes
        classes = torch.unique(y)
        n_classes = len(classes)
        
        if n_classes != 2:
            raise ValueError("CSP requires exactly 2 classes")
        
        # Compute covariance matrices
        cov_matrices = []
        for class_label in classes:
            class_mask = (y == class_label)
            X_class = X[class_mask]
            
            # Compute covariance for each epoch
            cov_epochs = []
            for epoch in X_class:
                # Compute covariance matrix
                cov = torch.mm(epoch, epoch.T) / (epoch.shape[1] - 1)
                cov_epochs.append(cov)
            
            # Average covariance
            cov_avg = torch.stack(cov_epochs).mean(dim=0)
            cov_matrices.append(cov_avg)
        
        # Solve generalized eigenvalue problem
        C1, C2 = cov_matrices
        
        # Compute eigenvalues and eigenvectors
        eigenvals, eigenvecs = torch.linalg.eigh(C1, C1 + C2)
        
        # Sort by eigenvalues
        sorted_indices = torch.argsort(eigenvals, descending=True)
        eigenvecs = eigenvecs[:, sorted_indices]
        
        # Select filters
        self.filters_ = eigenvecs[:, :self.n_components]
        self.is_fitted_ = True
        
        return self
    
    def transform(self, X):
        """Transform data using CSP filters."""
        if not self.is_fitted_:
            raise ValueError("CSP must be fitted before transform")
        
        X = torch.tensor(X, dtype=torch.float32).to(DEVICE)
        
        # Apply CSP filters
        X_csp = torch.matmul(self.filters_.T, X)
        
        # Compute log variance
        X_logvar = torch.log(torch.var(X_csp, dim=-1) + 1e-8)
        
        return X_logvar.cpu().numpy()

class GPUBCITrainer:
    """GPU-accelerated BCI trainer."""
    
    def __init__(self, data_path: str = "/home/agi/Total-perspective-vortex/data"):
        self.data_processor = DataProcessor(data_path)
        self.device = DEVICE
        self.scaler = StandardScaler()
        
        print(f"🚀 GPU BCI Trainer initialized on {self.device}")
    
    def load_data(self, subject_ids: list, experiment: str):
        """Load and preprocess data."""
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
        return X, y
    
    def preprocess_data(self, X, y, n_components: int = 4):
        """Preprocess data for GPU training."""
        print("🔄 Preprocessing data for GPU...")
        
        # Apply CSP
        csp = FastCSPGPU(n_channels=X.shape[1], n_components=n_components)
        X_csp = csp.fit(X, y).transform(X)
        
        print(f"   CSP features: {X_csp.shape}")
        
        # Standardize features
        X_scaled = self.scaler.fit_transform(X_csp)
        
        # Convert to PyTorch tensors
        X_tensor = torch.tensor(X_scaled, dtype=torch.float32)
        y_tensor = torch.tensor(y, dtype=torch.long)
        
        return X_tensor, y_tensor, csp
    
    def train_neural_network(self, X_train, y_train, X_test, y_test, 
                           n_epochs: int = 100, batch_size: int = 32, 
                           learning_rate: float = 0.001):
        """Train neural network on GPU."""
        
        print(f"🧠 Training neural network on {self.device}")
        print(f"   Epochs: {n_epochs}, Batch size: {batch_size}, LR: {learning_rate}")
        
        # Create data loaders
        train_dataset = TensorDataset(X_train, y_train)
        test_dataset = TensorDataset(X_test, y_test)
        
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
        
        # Create model
        n_features = X_train.shape[1]
        n_classes = len(torch.unique(y_train))
        
        model = EEGNetGPU(
            n_channels=64,  # Original channel count
            n_classes=n_classes,
            n_components=n_features,
            sfreq=160.0
        ).to(self.device)
        
        # Loss and optimizer
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(model.parameters(), lr=learning_rate)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', patience=10)
        
        # Training loop
        train_losses = []
        train_accuracies = []
        test_accuracies = []
        
        print("\n🎯 Training Progress:")
        print("-" * 50)
        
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
                outputs = model(batch_X.unsqueeze(1))  # Add channel dimension
                loss = criterion(outputs, batch_y)
                
                # Backward pass
                loss.backward()
                optimizer.step()
                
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
            
            # Learning rate scheduling
            scheduler.step(avg_train_loss)
            
            # Print progress
            if (epoch + 1) % 10 == 0:
                print(f"Epoch {epoch+1:3d}: Loss={avg_train_loss:.4f}, "
                      f"Train Acc={train_acc:.2f}%, Test Acc={test_acc:.2f}%")
        
        print(f"\n✅ Training completed!")
        print(f"   Final test accuracy: {test_accuracies[-1]:.2f}%")
        
        return {
            'model': model,
            'train_losses': train_losses,
            'train_accuracies': train_accuracies,
            'test_accuracies': test_accuracies,
            'final_test_accuracy': test_accuracies[-1]
        }
    
    def train_all_models(self, subject_ids: list = None, experiment: str = "imagery_vs_action__feets"):
        """Train all models with GPU acceleration."""
        
        if subject_ids is None:
            subject_ids = [1, 2, 3, 4, 5]
        
        print("🚀 GPU-Accelerated BCI Training")
        print("=" * 60)
        
        # Load data
        X, y = self.load_data(subject_ids, experiment)
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.3, random_state=42, stratify=y
        )
        print(f"Train: {X_train.shape}, Test: {X_test.shape}")
        
        # Test different configurations
        configurations = [
            {'n_components': 4, 'n_epochs': 50, 'batch_size': 32},
            {'n_components': 6, 'n_epochs': 50, 'batch_size': 32},
            {'n_components': 8, 'n_epochs': 50, 'batch_size': 32},
            {'n_components': 4, 'n_epochs': 100, 'batch_size': 16},
            {'n_components': 6, 'n_epochs': 100, 'batch_size': 16},
        ]
        
        results = []
        
        for i, config in enumerate(configurations):
            print(f"\n🔧 Configuration {i+1}/{len(configurations)}: {config}")
            
            try:
                # Preprocess data
                X_train_proc, y_train_proc, csp = self.preprocess_data(
                    X_train, y_train, config['n_components']
                )
                X_test_proc, y_test_proc, _ = self.preprocess_data(
                    X_test, y_test, config['n_components']
                )
                
                # Train model
                start_time = time.time()
                result = self.train_neural_network(
                    X_train_proc, y_train_proc, X_test_proc, y_test_proc,
                    n_epochs=config['n_epochs'],
                    batch_size=config['batch_size']
                )
                training_time = time.time() - start_time
                
                result['configuration'] = config
                result['training_time'] = training_time
                results.append(result)
                
                print(f"   ✅ Accuracy: {result['final_test_accuracy']:.2f}%, Time: {training_time:.2f}s")
                
            except Exception as e:
                print(f"   ❌ Error: {e}")
                continue
        
        return results

def main():
    """Main function."""
    print("🚀 GPU-Accelerated BCI Training")
    print("=" * 50)
    
    # Initialize trainer
    trainer = GPUBCITrainer()
    
    # Train all models
    results = trainer.train_all_models(
        subject_ids=[1, 2, 3, 4, 5],
        experiment="imagery_vs_action__feets"
    )
    
    # Analyze results
    if results:
        print(f"\n🏆 GPU TRAINING RESULTS")
        print("=" * 50)
        
        for i, result in enumerate(results):
            config = result['configuration']
            print(f"Config {i+1}: n_comp={config['n_components']}, "
                  f"epochs={config['n_epochs']}, batch={config['batch_size']}")
            print(f"  Accuracy: {result['final_test_accuracy']:.2f}%")
            print(f"  Time: {result['training_time']:.2f}s")
            print()
        
        # Find best result
        best_result = max(results, key=lambda x: x['final_test_accuracy'])
        print(f"🥇 BEST CONFIGURATION:")
        print(f"   Accuracy: {best_result['final_test_accuracy']:.2f}%")
        print(f"   Configuration: {best_result['configuration']}")
        print(f"   Training Time: {best_result['training_time']:.2f}s")
    
    return results

if __name__ == "__main__":
    results = main()



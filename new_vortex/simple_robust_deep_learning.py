#!/usr/bin/env python3
"""
Simple and Robust Deep Learning Models for BCI
Simplified implementations that work reliably.
"""

import numpy as np
import torch
import torch.nn as nn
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

class SimpleEEGNet(nn.Module):
    """Simple and robust EEGNet implementation."""
    
    def __init__(self, n_channels: int = 64, n_classes: int = 2, sfreq: float = 160.0):
        super(SimpleEEGNet, self).__init__()
        
        self.n_channels = n_channels
        self.n_classes = n_classes
        self.sfreq = sfreq
        
        # Temporal convolution
        self.temporal_conv = nn.Conv2d(1, 8, (1, int(sfreq // 2)), padding='same')
        self.temporal_bn = nn.BatchNorm2d(8)
        
        # Spatial convolution
        self.spatial_conv = nn.Conv2d(8, 16, (n_channels, 1), groups=8)
        self.spatial_bn = nn.BatchNorm2d(16)
        self.spatial_pool = nn.AvgPool2d((1, 4))
        
        # Separable convolution
        self.separable_conv1 = nn.Conv2d(16, 16, (1, 16), groups=16, padding=(0, 8))
        self.separable_conv2 = nn.Conv2d(16, 16, (1, 1))
        self.separable_bn = nn.BatchNorm2d(16)
        self.separable_pool = nn.AvgPool2d((1, 8))
        
        # Calculate output size
        self._calculate_output_size()
        
        # Classification head
        self.classifier = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(self.output_size, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, n_classes)
        )
        
        self._initialize_weights()
    
    def _calculate_output_size(self):
        """Calculate the output size after convolutions."""
        dummy_input = torch.zeros(1, 1, self.n_channels, int(self.sfreq * 5))
        
        x = torch.relu(self.temporal_bn(self.temporal_conv(dummy_input)))
        x = torch.relu(self.spatial_bn(self.spatial_conv(x)))
        x = self.spatial_pool(x)
        x = torch.relu(self.separable_bn(self.separable_conv1(x)))
        x = torch.relu(self.separable_conv2(x))
        x = self.separable_pool(x)
        
        self.output_size = x.view(1, -1).size(1)
    
    def _initialize_weights(self):
        """Initialize network weights."""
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

class SimpleCNN1D(nn.Module):
    """Simple and robust 1D CNN implementation."""
    
    def __init__(self, n_channels: int = 64, n_classes: int = 2, sequence_length: int = 801):
        super(SimpleCNN1D, self).__init__()
        
        self.n_channels = n_channels
        self.n_classes = n_classes
        self.sequence_length = sequence_length
        
        # Simple 1D Convolutional layers
        self.conv1 = nn.Conv1d(n_channels, 32, kernel_size=15, padding=7)
        self.bn1 = nn.BatchNorm1d(32)
        self.pool1 = nn.MaxPool1d(4)
        
        self.conv2 = nn.Conv1d(32, 64, kernel_size=15, padding=7)
        self.bn2 = nn.BatchNorm1d(64)
        self.pool2 = nn.MaxPool1d(4)
        
        self.conv3 = nn.Conv1d(64, 128, kernel_size=15, padding=7)
        self.bn3 = nn.BatchNorm1d(128)
        self.pool3 = nn.MaxPool1d(4)
        
        # Calculate output size
        self.output_size = self._get_conv_output_size()
        
        # Classification head
        self.classifier = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(self.output_size, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, n_classes)
        )
        
        self._initialize_weights()
    
    def _get_conv_output_size(self):
        """Calculate the output size after convolutional layers."""
        x = torch.zeros(1, self.n_channels, self.sequence_length)
        x = self.pool1(torch.relu(self.bn1(self.conv1(x))))
        x = self.pool2(torch.relu(self.bn2(self.conv2(x))))
        x = self.pool3(torch.relu(self.bn3(self.conv3(x))))
        return x.view(1, -1).size(1)
    
    def _initialize_weights(self):
        """Initialize network weights."""
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.constant_(m.bias, 0)
    
    def forward(self, x):
        """Forward pass."""
        # Convolutional layers
        x = self.pool1(torch.relu(self.bn1(self.conv1(x))))
        x = self.pool2(torch.relu(self.bn2(self.conv2(x))))
        x = self.pool3(torch.relu(self.bn3(self.conv3(x))))
        
        # Flatten and classify
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        
        return x

class SimpleCNN_BiLSTM(nn.Module):
    """Simple and robust CNN + BiLSTM implementation."""
    
    def __init__(self, n_channels: int = 64, n_classes: int = 2, 
                 sequence_length: int = 801, lstm_hidden_size: int = 64, lstm_layers: int = 1):
        super(SimpleCNN_BiLSTM, self).__init__()
        
        self.n_channels = n_channels
        self.n_classes = n_classes
        self.sequence_length = sequence_length
        self.lstm_hidden_size = lstm_hidden_size
        self.lstm_layers = lstm_layers
        
        # Simple CNN feature extractor
        self.conv1 = nn.Conv1d(n_channels, 16, kernel_size=15, padding=7)
        self.bn1 = nn.BatchNorm1d(16)
        self.pool1 = nn.MaxPool1d(4)
        
        self.conv2 = nn.Conv1d(16, 32, kernel_size=15, padding=7)
        self.bn2 = nn.BatchNorm1d(32)
        self.pool2 = nn.MaxPool1d(4)
        
        # Calculate CNN output size
        self.cnn_output_size = self._get_cnn_output_size()
        
        # Bidirectional LSTM
        self.lstm = nn.LSTM(
            input_size=self.cnn_output_size,
            hidden_size=lstm_hidden_size,
            num_layers=lstm_layers,
            batch_first=True,
            bidirectional=True,
            dropout=0.3 if lstm_layers > 1 else 0
        )
        
        # Classification head
        self.classifier = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(lstm_hidden_size * 2, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 32),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(32, n_classes)
        )
        
        self._initialize_weights()
    
    def _get_cnn_output_size(self):
        """Calculate the output size after CNN layers."""
        x = torch.zeros(1, self.n_channels, self.sequence_length)
        x = self.pool1(torch.relu(self.bn1(self.conv1(x))))
        x = self.pool2(torch.relu(self.bn2(self.conv2(x))))
        return x.size(1)
    
    def _initialize_weights(self):
        """Initialize network weights."""
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.LSTM):
                for name, param in m.named_parameters():
                    if 'weight' in name:
                        nn.init.xavier_normal_(param)
                    elif 'bias' in name:
                        nn.init.constant_(param, 0)
    
    def forward(self, x):
        """Forward pass."""
        # CNN feature extraction
        x = self.pool1(torch.relu(self.bn1(self.conv1(x))))
        x = self.pool2(torch.relu(self.bn2(self.conv2(x))))
        
        # Reshape for LSTM: (batch, time, features)
        x = x.transpose(1, 2)
        
        # LSTM processing
        lstm_out, (hidden, cell) = self.lstm(x)
        
        # Use the last output from LSTM
        x = lstm_out[:, -1, :]
        
        # Classification
        x = self.classifier(x)
        
        return x

class SimpleDeepLearningTrainer:
    """Simple and robust trainer for deep learning models."""
    
    def __init__(self, data_path: str = "/home/agi/Total-perspective-vortex/data"):
        self.data_processor = DataProcessor(data_path)
        self.device = DEVICE
        self.label_encoder = LabelEncoder()
        
        print(f"🧠 Simple Deep Learning Trainer initialized on {self.device}")
    
    def load_data(self, subject_ids: list, experiment: str):
        """Load and preprocess data for deep learning."""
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
        """Simple data preprocessing for deep learning models."""
        print("🔄 Simple preprocessing for deep learning...")
        
        # Encode labels to start from 0
        y_encoded = self.label_encoder.fit_transform(y)
        print(f"   Encoded labels: {np.unique(y_encoded)}")
        
        # Simple normalization per channel
        X_processed = np.zeros_like(X)
        for i in range(X.shape[1]):  # For each channel
            X_processed[:, i, :] = (X[:, i, :] - X[:, i, :].mean()) / (X[:, i, :].std() + 1e-8)
        
        print(f"   Processed data shape: {X_processed.shape}")
        
        return X_processed, y_encoded
    
    def train_model(self, model, X_train, y_train, X_test, y_test, 
                   n_epochs: int = 50, batch_size: int = 32, 
                   learning_rate: float = 0.001, model_name: str = "Model"):
        """Simple training with early stopping."""
        
        print(f"🧠 Training {model_name} on {self.device}")
        print(f"   Epochs: {n_epochs}, Batch size: {batch_size}, LR: {learning_rate}")
        
        # Create data loaders
        train_dataset = TensorDataset(X_train, y_train)
        test_dataset = TensorDataset(X_test, y_test)
        
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
        
        # Move model to device
        model = model.to(self.device)
        
        # Loss and optimizer
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-4)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', patience=10, factor=0.5)
        
        # Training loop with early stopping
        train_losses = []
        train_accuracies = []
        test_accuracies = []
        
        best_test_acc = 0
        patience = 15
        patience_counter = 0
        
        print(f"\n🎯 Training Progress:")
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
                
                # Reshape for different models
                if isinstance(model, SimpleEEGNet):
                    outputs = model(batch_X.unsqueeze(1))
                else:
                    outputs = model(batch_X)
                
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
                    
                    if isinstance(model, SimpleEEGNet):
                        outputs = model(batch_X.unsqueeze(1))
                    else:
                        outputs = model(batch_X)
                    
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
            
            # Early stopping
            if test_acc > best_test_acc:
                best_test_acc = test_acc
                patience_counter = 0
            else:
                patience_counter += 1
            
            # Print progress
            if (epoch + 1) % 10 == 0:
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
    
    def train_all_models(self, subject_ids: list = None, experiment: str = "imagery_vs_action__feets"):
        """Train all simple deep learning models."""
        
        if subject_ids is None:
            subject_ids = [1, 2, 3, 4, 5]
        
        print("🚀 Simple Deep Learning Model Training")
        print("=" * 60)
        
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
        
        # Define simple models
        n_classes = len(np.unique(y_train_proc))
        print(f"Number of classes: {n_classes}")
        
        models = {
            'SimpleEEGNet': SimpleEEGNet(n_channels=64, n_classes=n_classes, sfreq=160.0),
            'SimpleCNN1D': SimpleCNN1D(n_channels=64, n_classes=n_classes, sequence_length=801),
            'SimpleCNN_BiLSTM': SimpleCNN_BiLSTM(n_channels=64, n_classes=n_classes, sequence_length=801)
        }
        
        results = []
        
        for model_name, model in models.items():
            print(f"\n🔧 Training {model_name}...")
            
            try:
                start_time = time.time()
                result = self.train_model(
                    model, X_train_tensor, y_train_tensor, X_test_tensor, y_test_tensor,
                    n_epochs=50,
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

def main():
    """Main function."""
    print("🚀 Simple and Robust Deep Learning Models for BCI")
    print("=" * 60)
    
    # Initialize trainer
    trainer = SimpleDeepLearningTrainer()
    
    # Train all models
    results = trainer.train_all_models(
        subject_ids=[1, 2, 3, 4, 5],
        experiment="imagery_vs_action__feets"
    )
    
    # Analyze results
    if results:
        print(f"\n🏆 SIMPLE DEEP LEARNING RESULTS")
        print("=" * 50)
        
        for result in results:
            print(f"{result['model_name']:20s}: {result['best_test_accuracy']:6.2f}% "
                  f"(Time: {result['training_time']:6.2f}s)")
        
        # Find best result
        best_result = max(results, key=lambda x: x['best_test_accuracy'])
        print(f"\n🥇 BEST SIMPLE MODEL: {best_result['model_name']}")
        print(f"   Best Accuracy: {best_result['best_test_accuracy']:.2f}%")
        print(f"   Training Time: {best_result['training_time']:.2f}s")
    
    return results

if __name__ == "__main__":
    results = main()


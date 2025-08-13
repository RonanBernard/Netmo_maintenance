import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.optimizers import Adam
import numpy as np

def create_model(input_dim=45):
    """
    Create a basic neural network for forecasting with 45 features
    
    Args:
        input_dim (int): Number of input features (default: 45)
        
    Returns:
        model: Compiled TensorFlow model
    """
    model = Sequential([
        # Input layer
        Dense(128, activation='relu', input_dim=input_dim),
        Dropout(0.2),  # Add dropout to prevent overfitting
        
        # Hidden layers
        Dense(64, activation='relu'),
        Dropout(0.2),
        
        Dense(32, activation='relu'),
        Dropout(0.1),
        
        # Output layer - single unit for regression
        Dense(1)
    ])
    
    # Compile the model
    model.compile(
        optimizer=Adam(learning_rate=0.001),
        loss='mean_squared_error',
        metrics=['mae']  # Mean Absolute Error
    )
    
    return model

def train_model(X_train, y_train, X_val=None, y_val=None, epochs=100, batch_size=32):
    """
    Train the forecasting model
    
    Args:
        X_train: Training features
        y_train: Training target values
        X_val: Validation features (optional)
        y_val: Validation target values (optional)
        epochs: Number of training epochs
        batch_size: Batch size for training
        
    Returns:
        model: Trained model
        history: Training history
    """
    # Create and compile the model
    model = create_model()
    
    # Prepare validation data if provided
    validation_data = (X_val, y_val) if X_val is not None and y_val is not None else None
    
    # Train the model
    history = model.fit(
        X_train, y_train,
        epochs=epochs,
        batch_size=batch_size,
        validation_data=validation_data,
        verbose=1
    )
    
    return model, history

# Example usage
if __name__ == "__main__":
    # Generate some dummy data for demonstration
    np.random.seed(42)
    X = np.random.randn(1000, 45)  # 1000 samples, 45 features
    y = np.sum(X, axis=1) * 0.5 + np.random.randn(1000) * 0.1  # Simple linear combination with noise
    
    # Split into train and validation sets
    train_size = int(0.8 * len(X))
    X_train, X_val = X[:train_size], X[train_size:]
    y_train, y_val = y[:train_size], y[train_size:]
    
    # Train the model
    model, history = train_model(X_train, y_train, X_val, y_val, epochs=50)
    
    # Print model summary
    model.summary()

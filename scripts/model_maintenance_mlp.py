"""Multi-layer perceptron model implementation for power price forecasting."""

import os
import json
import datetime
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
import tensorflow.keras as kr
from tensorflow.keras import Input, Model
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping, TensorBoard
import tensorflow.keras.backend as K

from scripts.config import MODELS_PATH


def max_absolute_error(y_true, y_pred):
    """Calculate maximum absolute error between true and predicted values."""
    return tf.reduce_max(tf.abs(y_true - y_pred))


class MLPModel:
    """Multi-layer perceptron model for power price forecasting.

    The model architecture consists of:
    1. Input layer matching feature dimension
    2. Multiple dense layers with decreasing units
    3. Optional dropout and batch normalization
    4. Final dense layer for regression output

    Parameters
    ----------
    input_dim : int
        Number of input features
    dense_units : list
        List of units for each dense layer
        (default: [1024, 512, 256, 128, 64, 32, 16])
    dropout : float, optional
        Dropout rate between [0, 1]
    batch_normalization : bool, optional
        Whether to use batch normalization
    learning_rate : float, optional
        Learning rate for optimizer
    verbose : bool, optional
        Whether to print training progress
    epochs_early_stopping : int, optional
        Number of epochs for early stopping
    scaler : object, optional
        Scaler for output denormalization
    loss : str, optional
        Loss function name
    metrics : list, optional
        List of metric names
    optimizer : str, optional
        Optimizer name
    regularization : str, optional
        Type of regularization ('l1', 'l2', or 'l1_l2')
    lambda_reg : float, optional
        Weight of the regularization
    """

    def __init__(
            self,
            input_dim,
            dense_units=None,
            dropout=0,
            batch_normalization=False,
            learning_rate=None,
            verbose=False,
            epochs_early_stopping=10,
            scaler=None,
            loss='mse',
            metrics=None,
            optimizer='adam',
            regularization=None,
            lambda_reg=0
    ):
        if dense_units is None:
            dense_units = [1024, 512, 256, 128, 64, 32, 16]
        if metrics is None:
            metrics = ['mae', max_absolute_error]
        self.input_dim = input_dim
        self.dense_units = dense_units
        self.dropout = dropout
        self.batch_normalization = batch_normalization
        self.verbose = verbose
        self.epochs_early_stopping = epochs_early_stopping
        self.scaler = scaler
        self.loss = loss
        self.metrics = metrics
        self.regularization = regularization
        self.lambda_reg = lambda_reg

        if self.dropout > 1 or self.dropout < 0:
            raise ValueError('Dropout parameter must be between 0 and 1')

        self.model = self._build_model()

        if learning_rate is None:
            opt = optimizer
        else:
            if optimizer == 'adam':
                opt = kr.optimizers.Adam(learning_rate=learning_rate)
            elif optimizer == 'rmsprop':
                opt = kr.optimizers.RMSprop(learning_rate=learning_rate)
            elif optimizer == 'adagrad':
                opt = kr.optimizers.Adagrad(learning_rate=learning_rate)
            elif optimizer == 'adadelta':
                opt = kr.optimizers.Adadelta(learning_rate=learning_rate)
            else:
                raise ValueError(f"Unsupported optimizer: {optimizer}")

        self.model.compile(optimizer=opt, loss=loss, metrics=metrics)

    def _reg(self, lambda_reg):
        """Build regularizer based on specified type.

        Parameters
        ----------
        lambda_reg : float
            Weight of the regularization

        Returns
        -------
        tensorflow.keras.regularizers.Regularizer
            The regularizer object
        """
        if self.regularization == 'l2':
            return kr.regularizers.l2(lambda_reg)
        if self.regularization == 'l1':
            return kr.regularizers.l1(lambda_reg)
        if self.regularization == 'l1_l2':
            return kr.regularizers.l1_l2(lambda_reg)
        return None

    def _build_model(self):
        """Define the structure of the MLP model.

        Returns
        -------
        tensorflow.keras.models.Model
            A neural network model using keras and tensorflow
        """
    # Define input layer
        inputs = Input(shape=(self.input_dim,))
        x = inputs

        # Add dense layers
        for units in self.dense_units:
            x = Dense(
                units,
                activation='relu',
                kernel_regularizer=self._reg(self.lambda_reg)
            )(x)

            if self.batch_normalization:
                x = kr.layers.BatchNormalization()(x)

            if self.dropout > 0:
                x = Dropout(self.dropout)(x)

        # Output layer
        outputs = Dense(1)(x)  # No activation for regression

        return Model(inputs=inputs, outputs=outputs)

    def fit(self, X_train, y_train, X_val=None, y_val=None, model_name=None):
        """Train the MLP model.

        Parameters
        ----------
        X_train : numpy.array
            Training input data
        y_train : numpy.array
            Training target data
        X_val : numpy.array, optional
            Validation input data
        y_val : numpy.array, optional
            Validation target data
        model_name : str, optional
            Name for the model (used in saving)

        Returns
        -------
        history : tensorflow.keras.callbacks.History
            Training history containing metrics for each epoch
        """
        # Create log directory for TensorBoard
        if model_name is None:
            model_name = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
        log_dir = MODELS_PATH / "MLP" / "logs" / "fit" / model_name
        log_dir.mkdir(parents=True, exist_ok=True)

        # Save model parameters
        params = {
            k: str(v) if isinstance(v, (np.ndarray, list)) else v
            for k, v in self.__dict__.items()
            if k not in ['model', 'history']
        }

        # Save parameters in logs directory
        with open(log_dir / "parameters.json", "w") as f:
            json.dump(params, f, indent=4)

        # Setup callbacks
        tensorboard_callback = TensorBoard(
            log_dir=log_dir,
            histogram_freq=1,
            write_graph=True,
            write_images=True,
            update_freq='epoch'
        )

        early_stopping = EarlyStopping(
            monitor='val_loss',
            patience=self.epochs_early_stopping,
            restore_best_weights=True,
            verbose=self.verbose
        )

        # Add learning rate scheduler
        lr_scheduler = kr.callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=5,
            min_lr=1e-6,
            verbose=self.verbose
        )

        # Train the model
        if X_val is None or y_val is None:
            history = self.model.fit(
                X_train,
                y_train,
                epochs=1000,
                batch_size=32,
                validation_split=0.2,
                callbacks=[early_stopping, tensorboard_callback, lr_scheduler],
                verbose=self.verbose
            )
        else:
            history = self.model.fit(
                X_train,
                y_train,
                epochs=1000,
                batch_size=32,
                validation_data=(X_val, y_val),
                callbacks=[early_stopping, tensorboard_callback, lr_scheduler],
                verbose=self.verbose
            )

        self.history = history
        self.plot_history(history)

        # Calculate and log final metrics
        if X_val is not None and y_val is not None:
            val_results = self.model.evaluate(X_val, y_val)
            val_loss = val_results[0]
            val_metrics = val_results[1:]

            train_results = self.model.evaluate(X_train, y_train)
            train_loss = train_results[0]
            train_metrics = train_results[1:]

            if self.verbose:
                print("\nFinal Training Metrics:")
                if self.loss == 'mse':
                    print(f"RMSE: {np.sqrt(train_loss):.4f}")
                else:
                    print(f"{self.loss}: {train_loss:.4f}")
                print(f"{self.metrics}: {train_metrics}")
                print("\nFinal Validation Metrics:")
                if self.loss == 'mse':
                    print(f"RMSE: {np.sqrt(val_loss):.4f}")
                else:
                    print(f"{self.loss}: {val_loss:.4f}")
                print(f"{self.metrics}: {val_metrics}")

            # Save final results
            final_results = {
                'train_loss': train_loss,
                'train_metrics': train_metrics,
                'val_loss': val_loss,
                'val_metrics': val_metrics
            }

            param_results = {
                'parameters': params,
                'model_name': model_name,
                'final_results': final_results
            }

            # Save parameters and final results
            model_dir = os.path.join(MODELS_PATH, "MLP")
            os.makedirs(model_dir, exist_ok=True)
            param_results_path = os.path.join(
                model_dir, f"{model_name}_param_results.json"
            )
            with open(param_results_path, "w") as f:
                json.dump(param_results, f, indent=4)

            # Save the model
            model_path = os.path.join(model_dir, f"{model_name}.keras")
            self.model.save(model_path)

        return history

    def plot_history(self, history):
        """Plot training history showing loss and metrics.

        Parameters
        ----------
        history : tensorflow.keras.callbacks.History
            Training history containing metrics for each epoch
        """
        n_metrics = len(self.metrics) + 1  # +1 for loss
        fig, axes = plt.subplots(1, n_metrics, figsize=(5*n_metrics, 4))

        if n_metrics == 1:
            axes = [axes]

        # Plot loss
        if self.loss == 'mse':
            axes[0].plot(
                np.sqrt(history.history['loss']),
                label='Train RMSE',
                linestyle='--'
            )
            axes[0].plot(
                np.sqrt(history.history['val_loss']),
                label='Val RMSE',
                linestyle='--'
            )
            axes[0].set_title('Loss RMSE')
        else:
            axes[0].plot(history.history['loss'], label='Train loss')
            axes[0].plot(history.history['val_loss'], label='Val loss')
            axes[0].set_title(f'Loss ({self.loss})')
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('Loss')
        axes[0].legend()
        axes[0].grid(True)

        # Plot additional metrics
        for i, metric in enumerate(self.metrics, 1):
            metric_name = (
                metric if isinstance(metric, str)
                else metric.__name__
            )
            axes[i].plot(
                history.history[metric_name],
                label=f'Train {metric_name}'
            )
            axes[i].plot(
                history.history[f'val_{metric_name}'],
                label=f'Val {metric_name}'
            )
            axes[i].set_title(f'Metric: {metric_name}')
            axes[i].set_xlabel('Epoch')
            axes[i].set_ylabel(metric_name)
            axes[i].legend()
            axes[i].grid(True)

        plt.tight_layout()
        plt.show()

    def predict(self, X):
        """Make predictions with the trained model.

        Parameters
        ----------
        X : numpy.array
            Input data

        Returns
        -------
        numpy.array
            Model predictions
        """
        return self.model.predict(X, verbose=0)

    @classmethod
    def from_saved_model(cls, model_name):
        """Create an MLPModel instance from a saved model.

        Parameters
        ----------
        model_name : str
            Name of the model (e.g. "20240315-123456")

        Returns
        -------
        MLPModel
            A new instance initialized with the correct parameters
        """
        # Construct paths
        model_dir = os.path.join(MODELS_PATH, "MLP")
        model_path = os.path.join(model_dir, f"{model_name}.keras")

        # Try to find parameters file
        params_path = os.path.join(model_dir, f"{model_name}_parameters.json")
        if not os.path.exists(params_path):
            params_path = os.path.join(
                MODELS_PATH, "MLP", "logs", "fit", model_name, "parameters.json"
            )

        # Check if files exist
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model file not found: {model_path}")
        if not os.path.exists(params_path):
            param_results_path = os.path.join(
                model_dir, f'{model_name}_param_results.json'
            )
            logs_path = os.path.join(
                MODELS_PATH, "MLP", "logs", "fit", model_name, 'parameters.json'
            )
            raise FileNotFoundError(
                "Parameters file not found in either:\n"
                f"1. {param_results_path}\n"
                f"2. {logs_path}"
            )

        # Load parameters
        with open(params_path, 'r') as f:
            params = json.load(f)

        # Create instance with loaded parameters
        instance = cls(
            input_dim=params['input_dim'],
            # Convert string back to list
            dense_units=eval(params['dense_units']),
            dropout=params.get('dropout', 0),
            batch_normalization=params.get('batch_normalization', False),
            regularization=params.get('regularization', None),
            lambda_reg=params.get('lambda_reg', 0)
        )

        # Load the model weights
        instance.model = kr.models.load_model(model_path)
        return instance

    def load_model(self, model_path):
        """Load a previously saved model.

        Parameters
        ----------
        model_path : str or Path
            Path to the saved model file

        Returns
        -------
        self : MLPModel
            The instance with loaded model
        """
        # Handle relative paths
        if not os.path.isabs(model_path):
            model_path = os.path.join(MODELS_PATH, "MLP", model_path)

        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model file not found: {model_path}")

        # Load the model
        self.model = kr.models.load_model(model_path)

        # Update model parameters from the loaded model
        self.input_dim = self.model.input_shape[1]

        return self

    def clear_session(self):
        """Clear the tensorflow session.

        Used to avoid RAM memory leakages during retraining.
        """
        K.clear_session()

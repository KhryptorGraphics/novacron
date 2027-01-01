"""
Anomaly detection system for NovaCron.

Detects security and performance anomalies with an ensemble of isolation
forest, LOF and one-class SVM (plus autoencoder and LSTM detectors when their
libraries are installed) and per-feature statistical fences.
"""

import logging
import asyncio
from datetime import datetime, timedelta
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.metrics import classification_report, f1_score, precision_recall_curve
from scipy import stats

if TYPE_CHECKING:
    # Optional heavy detector stack (requirements-ml.txt). Imported lazily at the
    # point of use so a core-only install can still boot the API and serve the
    # scikit-learn based detectors.
    import tensorflow as tf
    from pyod.models.auto_encoder import AutoEncoder
    from pyod.models.lof import LOF
    from pyod.models.ocsvm import OCSVM

from ..models.base import BaseMLModel, ModelMetadata, ModelType, PredictionRequest, PredictionResponse
from ..integrations.novacron_client import NovaCronAPIError, NovaCronClient, fetch_metric_rows
from ..utils.metrics import MetricsCalculator
from ..utils.feature_engineering import AnomalyFeatureExtractor
from ..utils.clock import utc_now, utc_now_naive


logger = logging.getLogger(__name__)


class AnomalyType:
    """Enumeration of anomaly types."""
    PERFORMANCE = "performance"
    SECURITY = "security"
    RESOURCE = "resource"
    NETWORK = "network"
    HARDWARE = "hardware"
    BEHAVIORAL = "behavioral"


class AnomalyDetectionModel(BaseMLModel):
    """Multi-modal anomaly detection model using ensemble methods."""
    
    def __init__(self, model_metadata: ModelMetadata):
        """Initialize anomaly detection model."""
        super().__init__(model_metadata)
        
        # Ensemble detectors
        self._isolation_forest: Optional[IsolationForest] = None
        self._lof_detector: Optional[LOF] = None
        self._ocsvm_detector: Optional[OCSVM] = None
        self._autoencoder: Optional[AutoEncoder] = None
        self._lstm_detector: Optional[tf.keras.Model] = None
        
        # Statistical detectors
        self._statistical_thresholds: Dict[str, Dict[str, float]] = {}
        # Training decision_function range per detector. Request min/max
        # collapses a one-row detect to 0.5 and drops the detector score.
        self._detector_score_range: Dict[str, Tuple[float, float]] = {}
        # Score above which a row is an anomaly; fitted on labelled training
        # data (best F1), 0.5 for unlabelled training.
        self._decision_threshold: float = 0.5

        # Feature processing
        self._scaler: Optional[StandardScaler] = None
        self._feature_extractor = AnomalyFeatureExtractor()
        
        # Model configuration
        self._contamination_rate = 0.05  # Expected anomaly rate
        self._ensemble_weights = {
            'isolation_forest': 0.25,
            'lof': 0.20,
            'ocsvm': 0.20,
            'autoencoder': 0.20,
            'lstm': 0.15
        }
        
        # Anomaly type classifiers
        self._anomaly_classifiers: Dict[str, Any] = {}
    
    def train(self, X: pd.DataFrame, y: Optional[pd.Series] = None,
              validation_data: Optional[Tuple[pd.DataFrame, Optional[pd.Series]]] = None) -> Dict[str, float]:
        """
        Train the anomaly detection model.
        
        Args:
            X: Training features (normal + anomalous samples)
            y: Optional binary labels (0 = normal, 1 = anomaly)
            validation_data: Optional validation dataset
            
        Returns:
            Training metrics
        """
        logger.info(f"Training anomaly detection model with {len(X)} samples")
        start_time = utc_now()
        
        try:
            # Extract advanced features
            logger.info("Extracting anomaly detection features...")
            X_features = self._feature_extractor.extract_features(X)
            
            # Handle unlabeled data (semi-supervised learning)
            if y is None:
                # Assume most data is normal for unsupervised training
                logger.info("Training in unsupervised mode")
                is_supervised = False
                y_train = None
            else:
                is_supervised = True
                y_train = y
            
            # Split data if validation not provided
            if validation_data is None and is_supervised:
                from sklearn.model_selection import train_test_split
                X_train, X_val, y_train_split, y_val = train_test_split(
                    X_features, y_train, test_size=0.2, random_state=42, stratify=y_train
                )
                y_train = y_train_split
            else:
                X_train = X_features
                if validation_data is not None:
                    X_val_features = self._feature_extractor.extract_features(validation_data[0])
                    X_val, y_val = X_val_features, validation_data[1]
                else:
                    X_val, y_val = None, None
            
            # Scale features
            self._scaler = StandardScaler()
            X_train_scaled = self._scaler.fit_transform(X_train)
            
            # Store feature names
            self._feature_names = X_train.columns.tolist()
            
            # Train ensemble models
            metrics = self._train_ensemble_detectors(
                X_train_scaled, y_train, X_val, y_val, is_supervised
            )
            
            # Train statistical anomaly detectors
            self._train_statistical_detectors(X_train_scaled)

            # With labels, place the decision threshold where the full
            # ensemble (statistical detectors included) separates the
            # training classes best, then re-measure on the held-out set.
            if is_supervised:
                self._decision_threshold = self._fit_threshold(
                    self._score_scaled(X_train_scaled), np.asarray(y_train))
                if X_val is not None and y_val is not None:
                    metrics = self._classification_metrics(
                        self._score_scaled(self._scaler.transform(X_val)), np.asarray(y_val))
            
            # Train anomaly type classifiers if supervised
            if is_supervised:
                self._train_anomaly_classifiers(X_train_scaled, y_train)
            
            # Update metadata
            training_duration = (utc_now() - start_time).total_seconds()
            self.update_metadata(
                training_status="completed",
                trained_at=utc_now_naive(),
                training_duration=training_duration,
                training_samples=len(X_train),
                validation_samples=len(X_val) if X_val is not None else 0,
                feature_count=len(self._feature_names),
                **metrics
            )
            
            self.mark_trained(self._isolation_forest)
            logger.info(f"Model training completed in {training_duration:.2f} seconds")
            
            return metrics
            
        except Exception as e:
            logger.error(f"Model training failed: {str(e)}")
            self.update_metadata(training_status="failed")
            raise
    
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """
        Predict anomalies in the input data.
        
        Args:
            X: Input features
            
        Returns:
            Binary predictions (1 = anomaly, 0 = normal)
        """
        anomaly_scores = self.decision_function(X)
        return (anomaly_scores > self._decision_threshold).astype(int)

    @staticmethod
    def _fit_threshold(scores: np.ndarray, labels: np.ndarray) -> float:
        """Threshold with the best F1 on (scores, labels); 0.5 without positives."""
        if labels.sum() == 0 or labels.sum() == len(labels):
            return 0.5
        candidates = np.unique(scores)
        best, best_f1 = 0.5, -1.0
        for threshold in candidates[:-1]:
            f1 = f1_score(labels, (scores > threshold).astype(int), zero_division=0)
            if f1 > best_f1:
                best, best_f1 = float(threshold), f1
        return best

    def _classification_metrics(self, scores: np.ndarray, labels: np.ndarray) -> Dict[str, float]:
        from sklearn.metrics import accuracy_score, precision_score, recall_score

        predicted = (scores > self._decision_threshold).astype(int)
        return {
            'accuracy': accuracy_score(labels, predicted),
            'precision': precision_score(labels, predicted, zero_division=0),
            'recall': recall_score(labels, predicted, zero_division=0),
            'f1_score': f1_score(labels, predicted, zero_division=0),
        }
    
    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """
        Get anomaly probabilities.
        
        Args:
            X: Input features
            
        Returns:
            Probability matrix [normal_prob, anomaly_prob]
        """
        anomaly_scores = self.decision_function(X)
        anomaly_prob = anomaly_scores
        normal_prob = 1 - anomaly_scores
        
        return np.column_stack([normal_prob, anomaly_prob])
    
    def decision_function(self, X: pd.DataFrame) -> np.ndarray:
        """
        Get anomaly scores for the input data.
        
        Args:
            X: Input features
            
        Returns:
            Anomaly scores (higher = more anomalous)
        """
        _, X_scaled = self._prepare(X)
        return self._score_scaled(X_scaled)

    def _prepare(self, X: pd.DataFrame) -> Tuple[pd.DataFrame, np.ndarray]:
        """Extracted features of X aligned to the training columns, and scaled."""
        if not self.is_trained:
            raise ValueError("Model must be trained before making predictions")
        
        # Requests may carry fewer or more metrics than training did: align to
        # the training columns.
        features = self._feature_extractor.extract_features(X)
        features = features.reindex(columns=self._feature_names, fill_value=0.0)
        return features, self._scaler.transform(features)

    def _score_scaled(self, X_scaled: np.ndarray) -> np.ndarray:
        """Ensemble anomaly scores for already extracted and scaled rows."""
        # Get ensemble predictions. Optional detectors (autoencoder, LSTM)
        # are often absent. Divide by the weights that voted so a missing
        # detector does not shrink every anomaly score.
        weighted_scores = []
        active_weight = 0.0

        def add_detector(name: str, values: np.ndarray) -> None:
            nonlocal active_weight
            weight = float(self._ensemble_weights[name])
            weighted_scores.append(weight * np.asarray(values, dtype=float))
            active_weight += weight
        
        # Isolation Forest
        if self._isolation_forest:
            iso_scores = self._isolation_forest.decision_function(X_scaled)
            # sklearn scores are higher for inliers. pyod detectors already
            # score higher for outliers, so only this detector is inverted.
            iso_scores = 1.0 - self._normalize_scores(iso_scores, "isolation_forest")
            add_detector("isolation_forest", iso_scores)
        
        # Local Outlier Factor
        if self._lof_detector:
            lof_scores = self._lof_detector.decision_function(X_scaled)
            lof_scores = self._normalize_scores(lof_scores, "lof")
            add_detector("lof", lof_scores)
        
        # One-Class SVM
        if self._ocsvm_detector:
            svm_scores = self._ocsvm_detector.decision_function(X_scaled)
            svm_scores = self._normalize_scores(svm_scores, "ocsvm")
            add_detector("ocsvm", svm_scores)
        
        # Autoencoder
        if self._autoencoder:
            ae_scores = self._autoencoder.decision_function(X_scaled)
            ae_scores = self._normalize_scores(ae_scores, "autoencoder")
            add_detector("autoencoder", ae_scores)
        
        # LSTM detector
        if self._lstm_detector:
            lstm_scores = self._predict_lstm_anomalies(X_scaled)
            lstm_scores = self._normalize_scores(lstm_scores, "lstm")
            add_detector("lstm", lstm_scores)
        
        # Statistical thresholds were fit on the scaled training matrix.
        stat_scores = self._detect_statistical_anomalies(
            pd.DataFrame(X_scaled, columns=self._feature_names)
        )
        
        # Combine all scores
        if weighted_scores and active_weight > 0:
            ensemble_scores = np.sum(weighted_scores, axis=0) / active_weight
            # Combine with statistical scores
            final_scores = 0.8 * ensemble_scores + 0.2 * stat_scores
        else:
            final_scores = stat_scores
        
        return final_scores
    
    def detect_anomaly_type(self, X: pd.DataFrame) -> List[Dict[str, Any]]:
        """
        Detect and classify anomaly types.
        
        Args:
            X: Input features
            
        Returns:
            List of anomaly classification results
        """
        features, X_scaled = self._prepare(X)
        anomaly_scores = self._score_scaled(X_scaled)
        
        results = []
        for i, score in enumerate(anomaly_scores):
            if score > self._decision_threshold:
                # Classify anomaly type
                anomaly_types = self._classify_anomaly_type(features.iloc[i], X_scaled[i])
                
                result = {
                    'index': i,
                    'anomaly_score': float(score),
                    'anomaly_types': anomaly_types,
                    'severity': self._calculate_severity(score),
                    'confidence': min(score * 2, 1.0),  # Simple confidence calculation
                    'timestamp': utc_now_naive().isoformat()
                }
            else:
                result = {
                    'index': i,
                    'anomaly_score': float(score),
                    'anomaly_types': [],
                    'severity': 'normal',
                    'confidence': 1.0 - score,
                    'timestamp': utc_now_naive().isoformat()
                }
            
            results.append(result)
        
        return results
    
    def _train_ensemble_detectors(self, X_train: np.ndarray, y_train: Optional[pd.Series],
                                X_val: Optional[np.ndarray], y_val: Optional[pd.Series],
                                is_supervised: bool) -> Dict[str, float]:
        """Train ensemble of anomaly detectors."""
        from pyod.models.lof import LOF
        from pyod.models.ocsvm import OCSVM

        metrics = {}
        
        # Isolation Forest
        logger.info("Training Isolation Forest...")
        self._isolation_forest = IsolationForest(
            contamination=self._contamination_rate,
            n_estimators=200,
            max_samples='auto',
            random_state=42,
            n_jobs=-1
        )
        self._isolation_forest.fit(X_train)
        self._remember_score_range(
            "isolation_forest", self._isolation_forest.decision_function(X_train)
        )
        
        # Local Outlier Factor
        logger.info("Training LOF detector...")
        self._lof_detector = LOF(
            contamination=self._contamination_rate,
            n_neighbors=20
        )
        self._lof_detector.fit(X_train)
        self._remember_score_range(
            "lof", self._lof_detector.decision_function(X_train)
        )
        
        # One-Class SVM
        logger.info("Training One-Class SVM...")
        self._ocsvm_detector = OCSVM(
            contamination=self._contamination_rate,
            kernel='rbf',
            gamma='scale'
        )
        self._ocsvm_detector.fit(X_train)
        self._remember_score_range(
            "ocsvm", self._ocsvm_detector.decision_function(X_train)
        )
        
        # Autoencoder (pyod >= 2 backs this detector with torch, not keras, so it
        # is optional in the same way as the LSTM detector below)
        logger.info("Training Autoencoder...")
        try:
            from pyod.models.auto_encoder import AutoEncoder

            self._autoencoder = AutoEncoder(
                contamination=self._contamination_rate,
                hidden_neuron_list=[128, 64, 32, 64, 128],
                epoch_num=100,
                batch_size=32,
                verbose=0
            )
            self._autoencoder.fit(X_train)
            self._remember_score_range(
                "autoencoder", self._autoencoder.decision_function(X_train)
            )
        except ImportError as e:
            logger.warning(f"Autoencoder detector unavailable ({e}); skipping it")
            self._autoencoder = None
        
        # LSTM for time-series anomalies
        logger.info("Training LSTM detector...")
        self._lstm_detector = self._build_lstm_detector(X_train.shape[1])
        if self._lstm_detector:
            self._train_lstm_detector(X_train, y_train)
            self._remember_score_range(
                "lstm", self._predict_lstm_anomalies(X_train)
            )
        
        # Calculate validation metrics if available
        if is_supervised and X_val is not None and y_val is not None:
            self.mark_trained(self._isolation_forest)
            # X_val is already extracted; score it without extracting again.
            X_val_scaled = self._scaler.transform(X_val)
            val_predictions = (self._score_scaled(X_val_scaled) > 0.5).astype(int)
            
            from sklearn.metrics import accuracy_score, precision_score, recall_score
            
            metrics = {
                'accuracy': accuracy_score(y_val, val_predictions),
                'precision': precision_score(y_val, val_predictions, zero_division=0),
                'recall': recall_score(y_val, val_predictions, zero_division=0),
                'f1_score': f1_score(y_val, val_predictions, zero_division=0)
            }
            
            logger.info(f"Validation metrics: {metrics}")
        
        return metrics
    
    def _train_statistical_detectors(self, X_train: np.ndarray) -> None:
        """Train statistical anomaly detectors."""
        logger.info("Training statistical detectors...")
        
        # Calculate statistical thresholds for each feature
        for i, feature_name in enumerate(self._feature_names):
            feature_data = X_train[:, i]
            
            # Z-score thresholds
            mean_val = np.mean(feature_data)
            std_val = np.std(feature_data)
            
            # IQR thresholds
            q1 = np.percentile(feature_data, 25)
            q3 = np.percentile(feature_data, 75)
            iqr = q3 - q1
            
            self._statistical_thresholds[feature_name] = {
                'mean': mean_val,
                'std': std_val,
                'z_threshold': 3.0,  # 3-sigma rule
                'q1': q1,
                'q3': q3,
                'iqr_multiplier': 1.5,
                'lower_bound': q1 - 1.5 * iqr,
                'upper_bound': q3 + 1.5 * iqr
            }
    
    def _build_lstm_detector(self, input_dim: int) -> "Optional[tf.keras.Model]":
        """Build LSTM model for time-series anomaly detection."""
        try:
            from tensorflow.keras.layers import LSTM, Dense, Dropout
            from tensorflow.keras.models import Sequential

            model = Sequential([
                LSTM(64, return_sequences=True, input_shape=(1, input_dim)),
                Dropout(0.2),
                LSTM(32, return_sequences=False),
                Dropout(0.2),
                Dense(16, activation='relu'),
                Dense(input_dim, activation='linear')  # Reconstruction
            ])
            
            model.compile(optimizer='adam', loss='mse')
            return model
            
        except Exception as e:
            logger.warning(f"Failed to build LSTM detector: {str(e)}")
            return None
    
    def _train_lstm_detector(self, X_train: np.ndarray, y_train: Optional[pd.Series]) -> None:
        """Train LSTM detector."""
        if self._lstm_detector is None:
            return
        
        try:
            # Reshape data for LSTM (samples, timesteps, features)
            X_train_lstm = X_train.reshape(X_train.shape[0], 1, X_train.shape[1])
            
            # Train autoencoder-style (reconstruction)
            self._lstm_detector.fit(
                X_train_lstm, X_train,
                epochs=50,
                batch_size=32,
                validation_split=0.2,
                verbose=0
            )
            
        except Exception as e:
            logger.warning(f"Failed to train LSTM detector: {str(e)}")
            self._lstm_detector = None
    
    def _predict_lstm_anomalies(self, X: np.ndarray) -> np.ndarray:
        """Predict anomalies using LSTM."""
        if self._lstm_detector is None:
            return np.zeros(X.shape[0])
        
        try:
            X_lstm = X.reshape(X.shape[0], 1, X.shape[1])
            reconstructions = self._lstm_detector.predict(X_lstm, verbose=0)
            
            # Calculate reconstruction error
            mse = np.mean(np.square(X - reconstructions), axis=1)
            
            return mse
            
        except Exception as e:
            logger.warning(f"LSTM prediction failed: {str(e)}")
            return np.zeros(X.shape[0])
    
    def _detect_statistical_anomalies(self, X: pd.DataFrame) -> np.ndarray:
        """Detect anomalies using statistical methods."""
        scores = np.zeros(len(X))
        
        for feature_name in self._feature_names:
            if feature_name not in X.columns or feature_name not in self._statistical_thresholds:
                continue
                
            feature_data = X[feature_name].values
            thresholds = self._statistical_thresholds[feature_name]
            
            # Z-score anomalies. A zero training std means the feature was constant.
            std = thresholds['std']
            if not np.isfinite(std) or std == 0:
                z_anomalies = feature_data != thresholds['mean']
            else:
                z_scores = np.abs((feature_data - thresholds['mean']) / std)
                z_anomalies = z_scores > thresholds['z_threshold']
            
            # IQR anomalies
            iqr_anomalies = (
                (feature_data < thresholds['lower_bound']) |
                (feature_data > thresholds['upper_bound'])
            )
            
            # Combine anomaly indicators
            feature_scores = (z_anomalies.astype(float) + iqr_anomalies.astype(float)) / 2.0
            scores += feature_scores / len(self._feature_names)
        
        return scores
    
    def _remember_score_range(self, detector: str, scores: np.ndarray) -> None:
        """Store the training score range used to scale later requests."""
        values = np.asarray(scores, dtype=float).ravel()
        if values.size == 0 or not np.isfinite(values).any():
            return
        finite = values[np.isfinite(values)]
        self._detector_score_range[detector] = (float(np.min(finite)), float(np.max(finite)))

    def _normalize_scores(self, scores: np.ndarray, detector: str = "") -> np.ndarray:
        """Map detector scores onto [0, 1] using the training range.

        A one-row request has no internal min/max. Returning 0.5 there drops
        the detector score, so a stored training range is used instead.
        """
        scores = np.asarray(scores, dtype=float)
        bounds = self._detector_score_range.get(detector)
        if bounds is not None and bounds[1] > bounds[0]:
            low, high = bounds
            return np.clip((scores - low) / (high - low), 0.0, 1.0)
        span = float(np.nanmax(scores) - np.nanmin(scores)) if scores.size else 0.0
        if not np.isfinite(span) or span <= 0.0:
            return 1.0 / (1.0 + np.exp(-np.clip(scores, -60.0, 60.0)))
        return (scores - np.nanmin(scores)) / span
    
    def _train_anomaly_classifiers(self, X_train: np.ndarray, y_train: pd.Series) -> None:
        """Train classifiers for different anomaly types."""
        # This would require labeled data with anomaly type information
        # For now, implement placeholder
        logger.info("Anomaly type classifiers not implemented yet")
    
    def _classify_anomaly_type(self, features: pd.Series, scaled: np.ndarray) -> List[str]:
        """Classify the type of detected anomaly by rule.

        Utilization is a 0-1 fraction, so near full is near full whatever the
        training data held. Load and traffic have no natural limit: they count
        when above the upper fence of the training distribution.
        """
        above_training = {
            name for name, value in zip(self._feature_names, scaled)
            if name in self._statistical_thresholds
            and value > self._statistical_thresholds[name]['upper_bound']
        }
        detected_types = []
        
        # Check for performance anomalies
        if features.get('cpu_utilization', 0.0) > 0.9 or any(
                name.startswith('cpu_') and name != 'cpu_utilization' for name in above_training):
            detected_types.append(AnomalyType.PERFORMANCE)
        
        # Check for resource anomalies
        if features.get('memory_utilization', 0.0) > 0.95:
            detected_types.append(AnomalyType.RESOURCE)
        
        # Check for network anomalies (the rx/tx ratios only say which way
        # traffic leans)
        if any(name.startswith('network_') and not name.endswith('_ratio')
               for name in above_training):
            detected_types.append(AnomalyType.NETWORK)
        
        return detected_types if detected_types else [AnomalyType.BEHAVIORAL]
    
    def _calculate_severity(self, score: float) -> str:
        """Calculate anomaly severity based on score."""
        if score >= 0.8:
            return "critical"
        elif score >= 0.6:
            return "high"
        elif score >= 0.4:
            return "medium"
        elif score >= 0.2:
            return "low"
        else:
            return "normal"
    
    def save_model(self, filepath: str) -> None:
        """Save the anomaly detection model."""
        from ..models.persistence import dump_typed_model

        model_data = {
            'isolation_forest': self._isolation_forest,
            'lof_detector': self._lof_detector,
            'ocsvm_detector': self._ocsvm_detector,
            'autoencoder': self._autoencoder,
            'scaler': self._scaler,
            'feature_names': self._feature_names,
            'statistical_thresholds': self._statistical_thresholds,
            'detector_score_range': self._detector_score_range,
            'decision_threshold': self._decision_threshold,
            'ensemble_weights': self._ensemble_weights,
            'contamination_rate': self._contamination_rate,
            'metadata': self.metadata.model_dump()
        }
        
        # Save the LSTM sidecar by file name so it still resolves if the
        # model directory is mounted at a different path later.
        if self._lstm_detector:
            from pathlib import Path

            lstm_path = Path(filepath).with_name(Path(filepath).stem + "_lstm.h5")
            self._lstm_detector.save(str(lstm_path))
            model_data['lstm_model_path'] = lstm_path.name
        
        dump_typed_model(filepath, "anomaly_detection", model_data)
        logger.info(f"Model saved to {filepath}")
    
    def load_model(self, filepath: str) -> None:
        """Load the anomaly detection model."""
        from ..models.persistence import load_typed_model

        model_data = load_typed_model(filepath, "anomaly_detection")
        
        self._isolation_forest = model_data['isolation_forest']
        self._lof_detector = model_data['lof_detector']
        self._ocsvm_detector = model_data['ocsvm_detector']
        self._autoencoder = model_data['autoencoder']
        self._scaler = model_data['scaler']
        self._feature_names = model_data['feature_names']
        self._statistical_thresholds = model_data['statistical_thresholds']
        stored_ranges = model_data.get('detector_score_range') or {}
        self._detector_score_range = {
            name: (float(bounds[0]), float(bounds[1]))
            for name, bounds in stored_ranges.items()
        }
        self._ensemble_weights = model_data['ensemble_weights']
        self._decision_threshold = float(model_data.get('decision_threshold', 0.5))
        self._contamination_rate = model_data['contamination_rate']
        
        # Load LSTM model if available. Fall back to the sidecar next to this
        # joblib when the stored path was absolute on another host.
        if 'lstm_model_path' in model_data:
            from pathlib import Path

            stored = Path(str(model_data['lstm_model_path']))
            candidate = stored if stored.is_file() else Path(filepath).parent / stored.name
            try:
                import tensorflow as tf

                self._lstm_detector = tf.keras.models.load_model(str(candidate))
            except Exception as e:
                logger.warning(f"Failed to load LSTM model: {str(e)}")
                self._lstm_detector = None

        self.mark_trained(self._isolation_forest)
        logger.info(f"Model loaded from {filepath}")


class AnomalyDetectionService:
    """Service for real-time anomaly detection and monitoring."""
    
    def __init__(self, settings):
        """Initialize anomaly detection service."""
        self.settings = settings
        self.models: Dict[str, AnomalyDetectionModel] = {}
        self.active_model: Optional[AnomalyDetectionModel] = None
        self._monitoring_task: Optional[asyncio.Task] = None
        self._novacron_client: Optional[NovaCronClient] = None
        
        # Metrics calculator
        self.metrics_calculator = MetricsCalculator()
        
        # Anomaly buffer for trend analysis, and since when it is complete
        self._anomaly_history: List[Dict[str, Any]] = []
        self._max_history_size = 10000
        self._history_since = utc_now()
    
    def _get_novacron_client(self) -> NovaCronClient:
        """Lazy NovaCron API client shared across monitoring cycles."""
        if self._novacron_client is None:
            self._novacron_client = NovaCronClient(self.settings.novacron)
        return self._novacron_client
    
    async def _close_novacron_client(self) -> None:
        if self._novacron_client is not None:
            await self._novacron_client.aclose()
            self._novacron_client = None
    
    async def initialize(self) -> None:
        """Initialize the service and load models."""
        logger.info("Initializing anomaly detection service...")
        
        # Load existing models
        await self._load_models()
        
        # Start monitoring if we have an active model
        if self.active_model:
            await self.start_monitoring()
    
    async def detect_anomalies(self, request: PredictionRequest) -> PredictionResponse:
        """
        Detect anomalies in the provided data.
        
        Args:
            request: Prediction request with system metrics
            
        Returns:
            Anomaly detection response
        """
        if not self.active_model or not self.active_model.is_trained:
            raise ValueError("No active trained model available for detection")
        
        start_time = utc_now()
        
        # Convert features to DataFrame
        features_df = pd.DataFrame([request.features])
        
        # Get detailed anomaly analysis
        anomaly_results = self.active_model.detect_anomaly_type(features_df)[0]
        
        # Prepare response
        response_time = (utc_now() - start_time).total_seconds()
        
        response = PredictionResponse(
            request_id=request.request_id,
            model_id=self.active_model.metadata.model_id,
            prediction=int(len(anomaly_results['anomaly_types']) > 0),
            confidence=anomaly_results['confidence'],
            probabilities={
                'normal': 1.0 - anomaly_results['anomaly_score'],
                'anomaly': anomaly_results['anomaly_score']
            },
            response_time=response_time,
            metadata={
                'anomaly_score': anomaly_results['anomaly_score'],
                'anomaly_types': anomaly_results['anomaly_types'],
                'severity': anomaly_results['severity'],
                'threshold': self.active_model._decision_threshold
            }
        )
        
        # Store anomaly for trend analysis
        if response.prediction == 1:
            self._record_anomaly(request.request_id, request.features, anomaly_results)
            
            # Log high-severity anomalies
            if anomaly_results['severity'] in ['critical', 'high']:
                logger.warning(
                    f"High-severity anomaly detected: {anomaly_results['anomaly_types']} "
                    f"(score: {anomaly_results['anomaly_score']:.3f})"
                )
        
        return response
    
    async def batch_detect(self, data: pd.DataFrame) -> List[Dict[str, Any]]:
        """
        Detect anomalies in batch data.
        
        Args:
            data: DataFrame with multiple samples
            
        Returns:
            List of anomaly detection results
        """
        if not self.active_model or not self.active_model.is_trained:
            raise ValueError("No active trained model available for detection")
        
        # Get detailed anomaly analysis for all samples
        anomaly_results = self.active_model.detect_anomaly_type(data)
        
        # Process results
        results = []
        for i, result in enumerate(anomaly_results):
            result_dict = {
                'sample_index': i,
                'is_anomaly': len(result['anomaly_types']) > 0,
                'anomaly_score': result['anomaly_score'],
                'anomaly_types': result['anomaly_types'],
                'severity': result['severity'],
                'confidence': result['confidence'],
                'timestamp': result['timestamp']
            }
            results.append(result_dict)
            if result_dict['is_anomaly']:
                self._record_anomaly(f"batch_{i}", data.iloc[i].dropna().to_dict(), result)
        
        return results
    
    async def start_monitoring(self) -> None:
        """Start real-time anomaly monitoring."""
        if self._monitoring_task and not self._monitoring_task.done():
            logger.warning("Monitoring task is already running")
            return
        
        logger.info("Starting anomaly monitoring...")
        self._monitoring_task = asyncio.create_task(self._monitoring_loop())
    
    async def stop_monitoring(self) -> None:
        """Stop real-time anomaly monitoring."""
        if self._monitoring_task:
            self._monitoring_task.cancel()
            try:
                await self._monitoring_task
            except asyncio.CancelledError:
                # The monitoring task ending cancelled is the expected outcome;
                # a cancellation of this coroutine itself must propagate.
                current = asyncio.current_task()
                if current is not None and current.cancelling():
                    raise
        await self._close_novacron_client()
        logger.info("Anomaly monitoring stopped")
    
    async def get_anomaly_trends(self, time_window: timedelta = timedelta(hours=24)) -> Dict[str, Any]:
        """
        Get anomaly trends and statistics.
        
        Args:
            time_window: Time window for trend analysis
            
        Returns:
            Anomaly trend statistics
        """
        cutoff_time = utc_now() - time_window
        
        # Filter recent anomalies
        recent_anomalies = [
            anomaly for anomaly in self._anomaly_history
            if datetime.fromisoformat(anomaly['timestamp']) > cutoff_time
        ]
        
        if not recent_anomalies:
            return {
                'total_anomalies': 0,
                'anomaly_rate': 0.0,
                'severity_distribution': {},
                'type_distribution': {},
                'trend': 'stable'
            }
        
        # Calculate statistics
        total_anomalies = len(recent_anomalies)
        
        # Severity distribution
        severity_dist = {}
        for anomaly in recent_anomalies:
            severity = anomaly['severity']
            severity_dist[severity] = severity_dist.get(severity, 0) + 1
        
        # Type distribution
        type_dist = {}
        for anomaly in recent_anomalies:
            for anomaly_type in anomaly['anomaly_types']:
                type_dist[anomaly_type] = type_dist.get(anomaly_type, 0) + 1
        
        # Trend: more detections in the later or the earlier half of the part
        # of the window the history covers (the engine may have started in it).
        if total_anomalies >= 10:
            observed_from = max(cutoff_time, self._history_since)
            midpoint = observed_from + (utc_now() - observed_from) / 2
            later = sum(datetime.fromisoformat(anomaly['timestamp']) > midpoint
                        for anomaly in recent_anomalies)
            earlier = total_anomalies - later
            
            if later > earlier:
                trend = 'increasing'
            elif later < earlier:
                trend = 'decreasing'
            else:
                trend = 'stable'
        else:
            trend = 'insufficient_data'
        
        return {
            'total_anomalies': total_anomalies,
            'anomaly_rate': total_anomalies / time_window.total_seconds() * 3600,  # per hour
            'severity_distribution': severity_dist,
            'type_distribution': type_dist,
            'trend': trend,
            'time_window_hours': time_window.total_seconds() / 3600
        }
    
    async def _monitoring_loop(self) -> None:
        """Main monitoring loop for continuous anomaly detection."""
        while True:
            try:
                # Get current system metrics from NovaCron API
                metrics_data = await self._fetch_current_metrics()
                
                if not metrics_data:
                    await asyncio.sleep(30)  # Wait before retry
                    continue
                
                # Convert to DataFrame for batch processing
                metrics_df = pd.DataFrame(metrics_data)
                
                # Batch detect anomalies
                anomaly_results = await self.batch_detect(metrics_df)
                
                # Process results
                for i, result in enumerate(anomaly_results):
                    if result['is_anomaly']:
                        self._log_anomaly(metrics_data[i], result)
                
                # Wait before next monitoring cycle
                await asyncio.sleep(self.settings.monitoring.health_check_interval)
                
            except asyncio.CancelledError:
                raise
            except Exception as e:
                logger.error(f"Error in monitoring loop: {str(e)}")
                await asyncio.sleep(60)
    
    async def _fetch_current_metrics(self) -> Optional[List[Dict[str, Any]]]:
        """Fetch current metrics from the NovaCron monitoring API.

        Returns host plus per-VM rows with only measured metrics included.
        Returns None on API failure so the monitoring loop backs off.
        """
        client = self._get_novacron_client()
        try:
            host, vms = await asyncio.gather(
                client.get_host_metrics(), client.get_vm_metrics()
            )
        except NovaCronAPIError as exc:
            logger.warning(f"NovaCron metrics fetch failed: {exc}")
            return None
        return fetch_metric_rows(host, vms)
    
    def _record_anomaly(self, request_id: str, features: Dict[str, Any],
                        result: Dict[str, Any]) -> None:
        """Append a detected anomaly to the in-memory history behind
        /api/v1/anomaly/trends (not kept across restarts)."""
        self._anomaly_history.append({
            'request_id': request_id,
            'timestamp': utc_now().isoformat(),
            'anomaly_score': result['anomaly_score'],
            'anomaly_types': result['anomaly_types'],
            'severity': result['severity'],
            'confidence': result['confidence'],
            'features': features
        })
        
        # Maintain buffer size
        if len(self._anomaly_history) > self._max_history_size:
            del self._anomaly_history[:-self._max_history_size]
            self._history_since = datetime.fromisoformat(self._anomaly_history[0]['timestamp'])
    
    def _log_anomaly(self, metrics_data: Dict[str, Any],
                     anomaly_result: Dict[str, Any]) -> None:
        """Log an anomaly found by the monitoring loop (the engine raises no
        alert in NovaCron)."""
        severity = anomaly_result['severity']
        level = logging.CRITICAL if severity in ['critical', 'high'] else logging.WARNING
        logger.log(
            level,
            f"Anomaly detected [{severity}]: "
            f"Types: {anomaly_result['anomaly_types']} "
            f"Score: {anomaly_result['anomaly_score']:.3f} "
            f"Node: {metrics_data.get('node_id', 'unknown')}"
        )
    
    async def _load_models(self) -> None:
        """Load existing models from storage."""
        from ..models.persistence import load_stored_models

        self.models = load_stored_models(
            self.settings.ml.model_storage_path,
            lambda model_id: AnomalyDetectionModel(ModelMetadata(
                model_id=model_id,
                model_type=ModelType.ANOMALY_DETECTION,
                version="1.0.0",
            )),
            "anomaly_detection",
        )
        if self.models and self.active_model is None:
            self.active_model = next(reversed(self.models.values()))
    
    def set_active_model(self, model_id: str) -> None:
        """Set the active model for anomaly detection."""
        if model_id not in self.models:
            raise ValueError(f"Model {model_id} not found")
        
        self.active_model = self.models[model_id]
        logger.info(f"Active anomaly detection model set to {model_id}")
    
    def get_model_performance(self, model_id: str) -> Dict[str, Any]:
        """Get performance metrics for a specific model."""
        if model_id not in self.models:
            raise ValueError(f"Model {model_id} not found")
        
        model = self.models[model_id]
        
        return {
            'model_id': model_id,
            'accuracy': getattr(model.metadata, 'accuracy', None),
            'precision': getattr(model.metadata, 'precision', None),
            'recall': getattr(model.metadata, 'recall', None),
            'f1_score': getattr(model.metadata, 'f1_score', None),
            'training_samples': model.metadata.training_samples,
            'feature_count': model.metadata.feature_count,
            'trained_at': model.metadata.trained_at
        }
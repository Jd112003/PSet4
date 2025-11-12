"""
Modelos de regresión lineal implementados desde cero con NumPy
Incluye: SGD, Ridge, Lasso, Elastic Net con Polynomial Features
"""

import numpy as np
from typing import Optional, Tuple
import warnings
warnings.filterwarnings('ignore')


class PolynomialFeatures:
    """
    Genera características polinomiales
    Implementación simplificada compatible con sklearn
    """
    
    def __init__(self, degree: int = 2, include_bias: bool = False):
        """
        Args:
            degree: grado del polinomio (2 = cuadrático, 3 = cúbico)
            include_bias: si incluir columna de unos
        """
        self.degree = degree
        self.include_bias = include_bias
        self.n_input_features_ = None
        self.n_output_features_ = None
    
    def fit(self, X: np.ndarray):
        """
        Ajusta el transformer (solo guarda dimensiones)
        
        Args:
            X: matriz de características (n_samples, n_features)
        
        Returns:
            self
        """
        self.n_input_features_ = X.shape[1]
        # Calcular número de features de salida
        # Para degree=2: original + cuadrados + productos cruzados
        self.n_output_features_ = self._calculate_output_features()
        return self
    
    def _calculate_output_features(self) -> int:
        """Calcula el número de features de salida"""
        n = self.n_input_features_
        # Para degree=2: n originales + n cuadrados + n*(n-1)/2 productos cruzados
        if self.degree == 2:
            output = n + n + (n * (n - 1)) // 2
        elif self.degree == 3:
            # Simplificado para grado 3
            output = n + n + (n * (n - 1)) // 2 + n
        else:
            output = n
        
        if self.include_bias:
            output += 1
        
        return output
    
    def transform(self, X: np.ndarray) -> np.ndarray:
        """
        Transforma X a características polinomiales
        
        Args:
            X: matriz de características (n_samples, n_features)
        
        Returns:
            matriz transformada
        """
        n_samples, n_features = X.shape
        
        if self.degree == 1:
            features = [X]
        elif self.degree == 2:
            features = [X]  # Originales
            features.append(X ** 2)  # Cuadrados
            
            # Productos cruzados
            for i in range(n_features):
                for j in range(i + 1, n_features):
                    features.append((X[:, i] * X[:, j]).reshape(-1, 1))
        elif self.degree == 3:
            features = [X]
            features.append(X ** 2)
            features.append(X ** 3)
            
            # Productos cruzados
            for i in range(n_features):
                for j in range(i + 1, n_features):
                    features.append((X[:, i] * X[:, j]).reshape(-1, 1))
        else:
            raise ValueError(f"degree {self.degree} no soportado")
        
        X_poly = np.hstack(features)
        
        if self.include_bias:
            X_poly = np.hstack([np.ones((n_samples, 1)), X_poly])
        
        return X_poly
    
    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        """Fit y transform en un solo paso"""
        self.fit(X)
        return self.transform(X)


class StandardScaler:
    """
    Estandarización de características (mean=0, std=1)
    """
    
    def __init__(self):
        self.mean_ = None
        self.std_ = None
    
    def fit(self, X: np.ndarray):
        """
        Calcula media y desviación estándar
        
        Args:
            X: matriz de características
        
        Returns:
            self
        """
        # Asegurar que X es un array de float
        X = np.asarray(X, dtype=np.float64)
        
        self.mean_ = np.mean(X, axis=0)
        self.std_ = np.std(X, axis=0, dtype=np.float64)
        # Evitar división por cero
        self.std_[self.std_ == 0] = 1.0
        return self
    
    def transform(self, X: np.ndarray) -> np.ndarray:
        """
        Estandariza X
        
        Args:
            X: matriz de características
        
        Returns:
            matriz estandarizada
        """
        # Asegurar que X es un array de float
        X = np.asarray(X, dtype=np.float64)
        return (X - self.mean_) / self.std_
    
    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        """Fit y transform en un solo paso"""
        self.fit(X)
        return self.transform(X)


class SGDRegressor:
    """
    Regresión lineal con Gradiente Descendente Estocástico (SGD)
    Minimiza MSE (Mean Squared Error)
    Optimizado con mini-batches para mejor rendimiento
    """
    
    def __init__(self, learning_rate: float = 0.01, max_iter: int = 1000,
                 tol: float = 1e-4, alpha: float = 0.0, random_state: int = 42,
                 batch_size: int = 128):
        """
        Args:
            learning_rate: tasa de aprendizaje (eta)
            max_iter: número máximo de iteraciones (epochs)
            tol: tolerancia para convergencia
            alpha: regularización L2
            random_state: semilla aleatoria
            batch_size: tamaño de mini-batch (128 por defecto)
        """
        self.learning_rate = learning_rate
        self.max_iter = max_iter
        self.tol = tol
        self.alpha = alpha
        self.random_state = random_state
        self.batch_size = batch_size
        self.coef_ = None
        self.intercept_ = None
        self.losses_ = []
    
    def fit(self, X: np.ndarray, y: np.ndarray) -> 'SGDRegressor':
        """
        Entrena el modelo con Mini-Batch SGD (mucho más rápido)
        
        Args:
            X: matriz de características (n_samples, n_features)
            y: vector de targets (n_samples,)
        
        Returns:
            self
        """
        np.random.seed(self.random_state)
        n_samples, n_features = X.shape
        
        # Asegurar que X e y son float64
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        
        # Inicializar pesos
        self.coef_ = np.zeros(n_features, dtype=np.float64)
        self.intercept_ = np.float64(0.0)
        
        # Mini-Batch SGD
        n_batches = int(np.ceil(n_samples / self.batch_size))
        
        for epoch in range(self.max_iter):
            # Shuffle de datos al inicio de cada epoch
            indices = np.random.permutation(n_samples)
            X_shuffled = X[indices]
            y_shuffled = y[indices]
            
            # Iterar sobre mini-batches
            for batch_idx in range(n_batches):
                start_idx = batch_idx * self.batch_size
                end_idx = min(start_idx + self.batch_size, n_samples)
                
                X_batch = X_shuffled[start_idx:end_idx]
                y_batch = y_shuffled[start_idx:end_idx]
                batch_size_actual = end_idx - start_idx
                
                # Predicción
                y_pred = X_batch @ self.coef_ + self.intercept_
                
                # Error
                error = y_pred - y_batch
                
                # Gradientes (promedio sobre el batch)
                grad_w = 2 * (X_batch.T @ error) / batch_size_actual
                grad_b = 2 * np.sum(error) / batch_size_actual
                
                # Regularización L2 si alpha > 0
                if self.alpha > 0:
                    grad_w += 2 * self.alpha * self.coef_
                
                # Actualizar pesos con gradient clipping para evitar explosión
                grad_w = np.clip(grad_w, -1e10, 1e10)
                grad_b = np.clip(grad_b, -1e10, 1e10)
                
                self.coef_ -= self.learning_rate * grad_w
                self.intercept_ -= self.learning_rate * grad_b
                
                # Verificar que no hay NaN o Inf
                if not np.all(np.isfinite(self.coef_)) or not np.isfinite(self.intercept_):
                    # Si hay NaN/Inf, reinicializar y reducir learning rate
                    self.coef_ = np.zeros(n_features, dtype=np.float64)
                    self.intercept_ = np.float64(0.0)
                    self.learning_rate *= 0.1
                    if self.learning_rate < 1e-10:
                        break
            
            # Calcular loss cada 10 epochs (más frecuente para mejor monitoreo)
            if epoch % 10 == 0:
                y_pred = self.predict(X)
                loss = np.mean((y - y_pred) ** 2)
                self.losses_.append(loss)
                
                # Chequear convergencia (cada 2 chequeos)
                if len(self.losses_) > 1:
                    if abs(self.losses_[-1] - self.losses_[-2]) < self.tol:
                        break
        
        return self
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Predice valores
        
        Args:
            X: matriz de características
        
        Returns:
            predicciones
        """
        return X @ self.coef_ + self.intercept_


class Ridge:
    """
    Regresión Ridge (regularización L2)
    Minimiza: MSE + alpha * ||w||^2
    """
    
    def __init__(self, alpha: float = 1.0):
        """
        Args:
            alpha: parámetro de regularización
        """
        self.alpha = alpha
        self.coef_ = None
        self.intercept_ = None
    
    def fit(self, X: np.ndarray, y: np.ndarray) -> 'Ridge':
        """
        Entrena el modelo con solución de forma cerrada
        
        Args:
            X: matriz de características (n_samples, n_features)
            y: vector de targets (n_samples,)
        
        Returns:
            self
        """
        n_samples, n_features = X.shape
        
        # Centrar datos
        X_mean = np.mean(X, axis=0)
        y_mean = np.mean(y)
        
        X_centered = X - X_mean
        y_centered = y - y_mean
        
        # Solución de forma cerrada: w = (X^T X + alpha*I)^-1 X^T y
        A = X_centered.T @ X_centered + self.alpha * np.eye(n_features)
        b = X_centered.T @ y_centered
        
        self.coef_ = np.linalg.solve(A, b)
        self.intercept_ = y_mean - X_mean @ self.coef_
        
        return self
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Predice valores
        
        Args:
            X: matriz de características
        
        Returns:
            predicciones
        """
        return X @ self.coef_ + self.intercept_


class Lasso:
    """
    Regresión Lasso (regularización L1)
    Minimiza: MSE + alpha * ||w||_1
    
    Usa coordinate descent para optimización
    """
    
    def __init__(self, alpha: float = 1.0, max_iter: int = 1000, 
                 tol: float = 1e-4, random_state: int = 42):
        """
        Args:
            alpha: parámetro de regularización
            max_iter: número máximo de iteraciones
            tol: tolerancia para convergencia
            random_state: semilla aleatoria
        """
        self.alpha = alpha
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state
        self.coef_ = None
        self.intercept_ = None
    
    def _soft_threshold(self, x: float, lambda_: float) -> float:
        """
        Operador de soft-thresholding para Lasso
        
        Args:
            x: valor a umbralizar
            lambda_: parámetro de regularización
        
        Returns:
            valor umbralizado
        """
        if x > lambda_:
            return x - lambda_
        elif x < -lambda_:
            return x + lambda_
        else:
            return 0.0
    
    def fit(self, X: np.ndarray, y: np.ndarray) -> 'Lasso':
        """
        Entrena el modelo con coordinate descent
        
        Args:
            X: matriz de características (n_samples, n_features)
            y: vector de targets (n_samples,)
        
        Returns:
            self
        """
        np.random.seed(self.random_state)
        n_samples, n_features = X.shape
        
        # Centrar datos
        X_mean = np.mean(X, axis=0)
        y_mean = np.mean(y)
        
        X_centered = X - X_mean
        y_centered = y - y_mean
        
        # Normalizar X para coordinate descent
        X_norm = np.sqrt(np.sum(X_centered ** 2, axis=0))
        X_norm[X_norm == 0] = 1.0
        X_normalized = X_centered / X_norm
        
        # Inicializar coeficientes
        self.coef_ = np.zeros(n_features)
        
        # Coordinate descent
        for iteration in range(self.max_iter):
            coef_old = self.coef_.copy()
            
            for j in range(n_features):
                # Calcular residuo sin característica j
                residual = y_centered - X_normalized @ self.coef_ + \
                          self.coef_[j] * X_normalized[:, j]
                
                # Correlación
                rho = X_normalized[:, j] @ residual / n_samples
                
                # Actualizar con soft-thresholding
                self.coef_[j] = self._soft_threshold(rho, self.alpha / n_samples)
            
            # Chequear convergencia
            if np.max(np.abs(self.coef_ - coef_old)) < self.tol:
                break
        
        # Desnormalizar coeficientes
        self.coef_ = self.coef_ / X_norm
        self.intercept_ = y_mean - X_mean @ self.coef_
        
        return self
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Predice valores
        
        Args:
            X: matriz de características
        
        Returns:
            predicciones
        """
        return X @ self.coef_ + self.intercept_


class ElasticNet:
    """
    Regresión Elastic Net (regularización L1 + L2)
    Minimiza: MSE + alpha * (l1_ratio * ||w||_1 + (1-l1_ratio)/2 * ||w||^2)
    """
    
    def __init__(self, alpha: float = 1.0, l1_ratio: float = 0.5,
                 max_iter: int = 1000, tol: float = 1e-4, random_state: int = 42):
        """
        Args:
            alpha: parámetro de regularización
            l1_ratio: ratio entre L1 y L2 (0=Ridge, 1=Lasso)
            max_iter: número máximo de iteraciones
            tol: tolerancia para convergencia
            random_state: semilla aleatoria
        """
        self.alpha = alpha
        self.l1_ratio = l1_ratio
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state
        self.coef_ = None
        self.intercept_ = None
    
    def _soft_threshold(self, x: float, lambda_: float) -> float:
        """Operador de soft-thresholding"""
        if x > lambda_:
            return x - lambda_
        elif x < -lambda_:
            return x + lambda_
        else:
            return 0.0
    
    def fit(self, X: np.ndarray, y: np.ndarray) -> 'ElasticNet':
        """
        Entrena el modelo con coordinate descent
        
        Args:
            X: matriz de características (n_samples, n_features)
            y: vector de targets (n_samples,)
        
        Returns:
            self
        """
        np.random.seed(self.random_state)
        n_samples, n_features = X.shape
        
        # Centrar datos
        X_mean = np.mean(X, axis=0)
        y_mean = np.mean(y)
        
        X_centered = X - X_mean
        y_centered = y - y_mean
        
        # Normalizar X
        X_norm = np.sqrt(np.sum(X_centered ** 2, axis=0))
        X_norm[X_norm == 0] = 1.0
        X_normalized = X_centered / X_norm
        
        # Inicializar coeficientes
        self.coef_ = np.zeros(n_features)
        
        # Parámetros de regularización
        lambda_1 = self.alpha * self.l1_ratio
        lambda_2 = self.alpha * (1 - self.l1_ratio)
        
        # Coordinate descent
        for iteration in range(self.max_iter):
            coef_old = self.coef_.copy()
            
            for j in range(n_features):
                # Residuo sin característica j
                residual = y_centered - X_normalized @ self.coef_ + \
                          self.coef_[j] * X_normalized[:, j]
                
                # Correlación
                rho = X_normalized[:, j] @ residual / n_samples
                
                # Actualizar con Elastic Net
                denominator = 1.0 + lambda_2 / n_samples
                self.coef_[j] = self._soft_threshold(rho, lambda_1 / n_samples) / denominator
            
            # Chequear convergencia
            if np.max(np.abs(self.coef_ - coef_old)) < self.tol:
                break
        
        # Desnormalizar coeficientes
        self.coef_ = self.coef_ / X_norm
        self.intercept_ = y_mean - X_mean @ self.coef_
        
        return self
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Predice valores
        
        Args:
            X: matriz de características
        
        Returns:
            predicciones
        """
        return X @ self.coef_ + self.intercept_


# Métricas de evaluación
def mean_squared_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Calcula MSE"""
    return np.mean((y_true - y_pred) ** 2)


def root_mean_squared_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Calcula RMSE"""
    return np.sqrt(mean_squared_error(y_true, y_pred))


def mean_absolute_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Calcula MAE"""
    return np.mean(np.abs(y_true - y_pred))


def r2_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Calcula R²"""
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    return 1 - (ss_res / ss_tot)

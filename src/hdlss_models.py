"""High-Dimensional Low-Sample-Size (HDLSS) Classification Models.

This module provides implementations and scikit-learn wrappers for specialized
classifiers designed to operate in the HDLSS regime (p >> n), specifically tailored
for automated electrophysiological phenotyping pipelines where biophysical features
outnumber isolated cellular recordings.

The classifiers included are:
    1. Geometrical Quadratic Discriminant Analysis (GQDA)
    2. Bias-Corrected Support Vector Machine (BC-SVM)
    3. Distance-Based Discriminant Analysis (DBDA)

Mathematical implementations are structured to process data matrices formatted as
(n_features, n_samples) to respect legacy HDLSS geometric frameworks.
"""

import numpy as np
from collections import Counter
from sklearn.svm import SVC
from sklearn.metrics.pairwise import (
    rbf_kernel, 
    laplacian_kernel, 
    polynomial_kernel, 
    linear_kernel
)
from sklearn.base import BaseEstimator, ClassifierMixin
from scipy.optimize import minimize_scalar


def GQDA(train_X, train_y, test_X, option=False):
    """Geometrical Quadratic Discriminant Analysis (GQDA) for HDLSS data.

    GQDA is a geometry-based discriminant method tailored to high-dimensional data
    regimes where standard covariance matrix estimation becomes singular or
    ill-conditioned.

    Args:
        train_X (np.ndarray): Training data matrix of shape (p, n), where 'p' is 
            the feature dimension and 'n' is the total sample size.
        train_y (np.ndarray): Target label array of shape (n,) corresponding 
            to the columns of train_X.
        test_X (np.ndarray): Testing data matrix of shape (p, N), where 'p' is 
            the feature dimension and 'N' is the test sample size.
        option (bool, default=False): If True, prints comprehensive telemetry
            debugging metrics regarding training/prediction class distributions.

    Returns:
        np.ndarray: Predicted labels array of shape (N,) for the test dataset.

    Raises:
        ValueError: If any independent biological class contains fewer than 
            two training samples, preventing variance estimation.
    """
    data_dim = train_X.shape[0]
    unique_labels = np.unique(train_y)
    class_scores = []
    
    for label in unique_labels:
        data_in_class = train_X[:, train_y == label]
        num_data_in_class = data_in_class.shape[1]
        mean_in_class = np.mean(data_in_class, axis=1).reshape(-1, 1)
    
        if num_data_in_class <= 1:
            raise ValueError("Each class must have more than one training data point.")
    
        # Compute the trace of the class covariance matrix securely
        trace_cov_matrix = np.sum((data_in_class - mean_in_class)**2) / (num_data_in_class - 1)
        
        # Calculate the geometric discriminant score step
        score = (data_dim * np.sum((test_X - mean_in_class)**2, axis=0) / trace_cov_matrix + 
                 data_dim * np.log(trace_cov_matrix) - data_dim / num_data_in_class)
        class_scores.append(score)

    predictions = unique_labels[np.argmin(class_scores, axis=0)]

    if option:
        print("GQDA function called. Set option=False to hide this information.")
        print(f"Training data size: {len(train_y)}")
        print(f"Test data size: {test_X.shape[1]}")
        print(f"Data dimension: {test_X.shape[0]}\n")
        
        train_counts = Counter(train_y)
        predictions_counts = Counter(predictions)
        
        print("--- Training Data Label Counts ---")
        for lbl, count in train_counts.items():
            print(f"Label '{lbl}': {count} data points")
        
        print("\n--- Predicted Test Data Label Counts ---")
        for lbl, count in predictions_counts.items():
            print(f"Label '{lbl}': {count} data points")
        print("")
            
    return predictions


class BiasCorrectedSVM:
    """Bias-Corrected Support Vector Machine (BC-SVM) for high-dimensional setups.

    BC-SVM extends standard SVM architectures by estimating and applying an analytical
    bias correction term, reducing hyperplane orientation shift artifacts that appear 
    spontaneously when feature arrays significantly outscale biological sample size.

    Attributes:
        kernel (str or callable): The structural kernel function ('linear', 'rbf', 
            'laplacian', 'poly').
        C (float): Penalty parameter of the error term.
        gamma (float or str): Kernel coefficient parameter configuration.
        bc_term_ (float): Evaluated analytical bias-correction penalty value.
        unique_labels_ (np.ndarray): Sorted list of unique binary classes found.
    """

    def __init__(
        self,
        kernel='linear',
        C=1e12,
        gamma=1,
        degree=3,
        coef0=0,
        option=False,
        auto_cv=False,
        cv=5,
        n_points=5,
        search_range=None,
        random_state=None,
        cv_params=None,
        **kwargs
    ):
        """Initializes hyperparameter parameters for the BC-SVM classifier pipeline."""
        self.kernel = kernel
        self.C = C
        self.gamma = gamma
        self.degree = degree
        self.coef0 = coef0
        self.option = option
        self.auto_cv = auto_cv
        self.cv = cv
        self.n_points = n_points
        self.search_range = search_range
        self.random_state = random_state
        self.scoring = 'accuracy'
        self.cv_params = cv_params or {}
        self.kwargs = kwargs
        self.model = None
        self.bc_term_ = None
        self.unique_labels_ = None
        self.X1_ = None
        self.X2_ = None
        self.n1_ = None
        self.n2_ = None
        self._gamma_optimized = False

    def _split_by_class(self, X, y):
        """Splits the multi-dimensional feature space arrays by class label columns.

        Args:
            X (np.ndarray): Data matrix of shape (p, n).
            y (np.ndarray): Labels array of shape (n,).

        Raises:
            ValueError: If target matrix contains anything other than exactly two classes.
        """
        labels = np.unique(y)
        if len(labels) != 2:
            raise ValueError("Only binary classification is supported by BC-SVM.")
        self.unique_labels_ = labels
        self.X1_ = X[:, y == labels[0]]
        self.X2_ = X[:, y == labels[1]]
        self.n1_ = self.X1_.shape[1]
        self.n2_ = self.X2_.shape[1]

    def _get_kernel_func(self):
        """Resolves structural target scikit-learn kernel metrics mapping logic.

        Returns:
            callable: Executable matrix kernel function signature mappings.
        """
        if callable(self.kernel):
            return self.kernel
        elif self.kernel == 'linear':
            return linear_kernel
        elif self.kernel == 'rbf':
            return lambda X, Y: rbf_kernel(X, Y, gamma=self._gamma_value)
        elif self.kernel == 'laplacian':
            return lambda X, Y: laplacian_kernel(X, Y, gamma=self._gamma_value)
        elif self.kernel == 'poly':
            return lambda X, Y: polynomial_kernel(X, Y, degree=self.degree, coef0=self.coef0, gamma=self._gamma_value)
        else:
            raise ValueError(f"Unsupported kernel type: '{self.kernel}'")

    def _estimate_gamma0(self, X=None, y=None):
        """Analytically optimizes structural central gamma value coordinates for RBF.

        Args:
            X (np.ndarray, optional): Custom feature matrix matching (p, n).
            y (np.ndarray, optional): Custom true classifications of length n.

        Returns:
            float: Mathematically sound baseline gamma configuration score.
        """
        if self.kernel != 'rbf':
            raise ValueError(f"gamma='gamma_0' is only supported for RBF kernel, got '{self.kernel}'")

        if X is not None and y is not None:
            labels = np.unique(y)
            X1 = X[:, y == labels[0]]
            X2 = X[:, y == labels[1]]
        else:
            X1 = self.X1_
            X2 = self.X2_
            if X1 is None or X2 is None:
                raise RuntimeError("Specify data arrays or execute class separation pipelines first.")

        n1, n2 = X1.shape[1], X2.shape[1]
        x_bar1 = np.mean(X1, axis=1)
        x_bar2 = np.mean(X2, axis=1)
        trace_S1 = np.sum((X1 - x_bar1[:, None]) ** 2 / (n1 - 1)) if n1 > 1 else 0.0
        trace_S2 = np.sum((X2 - x_bar2[:, None]) ** 2 / (n2 - 1)) if n2 > 1 else 0.0
        Delta_star_hat = np.sum((x_bar1 - x_bar2) ** 2)
        Delta_Sigma_hat = np.abs(trace_S1 - trace_S2)

        def F(gamma):
            if gamma <= 0:
                return np.inf
            theta1 = np.exp(-Delta_star_hat / gamma)
            theta2 = np.exp(-Delta_Sigma_hat / gamma)
            numerator = 4 * theta1 * theta2
            denominator = (1 + theta2 ** 2 - 2 * theta1 * theta2)
            if abs(denominator) < 1e-12:
                return np.inf
            return (1 + numerator / denominator) / gamma

        result = minimize_scalar(F, bounds=(1e-6, 1e6), method='bounded')
        if not result.success or result.x <= 0:
            raise RuntimeError("Scipy minimize_scalar failed to converge onto gamma_0 bounds.")
        return 1.0 / result.x

    def cross_validate_gamma(self, X, y, gamma, **cv_args):
        """Performs stratified hyperparameter cross-validation bounds optimization.

        Args:
            X (np.ndarray): Feature space dataset transpositions shape (p, n).
            y (np.ndarray): Targets array vectors profile matching size n.
            gamma (float): Calculated baseline starting point multiplier metric.

        Returns:
            float: Best performance scoring gamma array value selected.
        """
        from sklearn.model_selection import StratifiedKFold
        from sklearn.metrics import accuracy_score

        if self.kernel not in ['rbf', 'laplacian']:
            raise ValueError("Cross-validation optimization sequence requires rbf/laplacian layouts.")

        cv = cv_args.get('cv', self.cv)
        n_points = cv_args.get('n_points', self.n_points)
        search_range = cv_args.get('search_range', self.search_range)
        random_state = cv_args.get('random_state', self.random_state)

        if search_range is None:
            search_range = (gamma / 10, gamma * 10)
        elif isinstance(search_range, (tuple, list)) and len(search_range) == 2:
            search_range = (search_range[0] * gamma, search_range[1] * gamma)
        else:
            raise ValueError("search_range parameters mandate precise tuple layout mappings.")
            
        gammas = np.logspace(np.log10(search_range[0]), np.log10(search_range[1]), n_points)
        best_gamma = None
        best_score = -np.inf

        skf = StratifiedKFold(n_splits=cv, shuffle=True, random_state=random_state)
        for g in gammas:
            scores = []
            for train_idx, test_idx in skf.split(X.T, y):
                train_X, test_X = X[:, train_idx], X[:, test_idx]
                train_y, test_y = y[train_idx], y[test_idx]
                model = BiasCorrectedSVM(
                    kernel=self.kernel, gamma=g, C=self.C, degree=self.degree,
                    coef0=self.coef0, option=False, auto_cv=False, **self.kwargs
                )
                model.fit(train_X, train_y)
                preds = model.predict(test_X)
                scores.append(accuracy_score(test_y, preds))
                
            mean_score = np.mean(scores)
            if mean_score > best_score:
                best_score = mean_score
                best_gamma = g

        if self.option:
            print(f"CV best gamma resolved: {best_gamma:.4g}, mean validation accuracy: {best_score:.4f}")
        self._gamma_optimized = True
        return best_gamma

    def bc_term(self):
        """Calculates structural bias correction parameters leveraging class metrics.

        Returns:
            float: Evaluated structural bias value.
        """
        if self.X1_ is None or self.X2_ is None:
            raise RuntimeError("BC parameters extraction requires model fitting confirmation.")
        kernel_func = self._get_kernel_func()
        gram1 = kernel_func(self.X1_.T, self.X1_.T)
        gram2 = kernel_func(self.X2_.T, self.X2_.T)
        gram12 = kernel_func(self.X1_.T, self.X2_.T)
        
        eta1 = np.sum(np.diag(gram1)) / (self.n1_ - 1) - np.sum(gram1) / (self.n1_ * (self.n1_ - 1))
        eta2 = np.sum(np.diag(gram2)) / (self.n2_ - 1) - np.sum(gram2) / (self.n2_ * (self.n2_ - 1))
        delta = eta1 / self.n1_ - eta2 / self.n2_
        
        capital_delta = (
            np.sum(gram1) / (self.n1_ ** 2) + 
            np.sum(gram2) / (self.n2_ ** 2) - 
            2 * np.sum(gram12) / (self.n1_ * self.n2_)
        )
        return delta / capital_delta if abs(capital_delta) > 1e-10 else 0

    def _resolve_gamma(self, train_X):
        """Maps default initialization presets to operational gamma definitions."""
        if self.kernel == 'linear':
            return 1.0

        n_features = train_X.shape[0]

        if self.gamma == 'gamma_0':
            gamma_central = self._estimate_gamma0()
        elif isinstance(self.gamma, (float, int)):
            gamma_central = float(self.gamma)
        elif self.gamma == 'auto':
            gamma_central = 1.0 / n_features
        elif self.gamma == 'scale':
            gamma_central = 1.0 / (n_features * np.var(train_X, ddof=0))
        else:
            gamma_central = self.gamma

        cv_args = dict(cv=self.cv, n_points=self.n_points, search_range=self.search_range,
                       random_state=self.random_state, scoring=self.scoring)
        cv_args.update(self.cv_params)

        if self.kernel in ['rbf', 'laplacian'] and self.auto_cv and not self._gamma_optimized:
            return self.cross_validate_gamma(train_X, self._last_train_y, gamma=gamma_central, **cv_args)
        return gamma_central

    def fit(self, train_X, train_y):
        """Fits standard hyperplane optimizations using computed bias corrections.

        Args:
            train_X (np.ndarray): Data metrics shape (p, n).
            train_y (np.ndarray): Classification targets index matching shape (n,).
        """
        self._split_by_class(train_X, train_y)
        self._last_train_y = train_y
        self._gamma_value = self._resolve_gamma(train_X)
        kernel_func = self._get_kernel_func()
        
        self.model = SVC(kernel=kernel_func, C=self.C, **self.kwargs)
        self.model.fit(train_X.T, train_y)
        
        assert np.array_equal(self.model.classes_, self.unique_labels_), "Structural SVC tracking error realized."
        self.bc_term_ = self.bc_term()
        
        if self.option:
            print("BC_SVM fit called. Set option=False to hide this information.")
            print(f"Training data size: {len(train_y)}")
            print(f"Data dimension: {train_X.shape[0]}\n")
            train_counts = Counter(train_y)
            print("--- Training Data Label Counts ---")
            for lbl, count in train_counts.items():
                print(f"Label '{lbl}': {count} data points")
            print("")

    def score(self, test_X):
        """Computes continuous mathematical decision boundary distances vectors.

        Args:
            test_X (np.ndarray): Matrix space profile layout matching (p, N).

        Returns:
            np.ndarray: Evaluated decision distances profile shape (N,).
        """
        if self.model is None or self.bc_term_ is None:
            raise RuntimeError("Model optimization profiles require execution before testing scores.")
        return self.model.decision_function(test_X.T) - self.bc_term_

    def predict(self, test_X):
        """Evaluates final classification properties applying bias adjustments.

        Args:
            test_X (np.ndarray): Target verification array metrics shape (p, N).

        Returns:
            np.ndarray: Predicted categorical label indices vector shape (N,).
        """
        if self.unique_labels_ is None:
            raise RuntimeError("Model compilation sequence mandates execution before label mapping calls.")
        score = self.score(test_X)
        label1, label2 = self.unique_labels_
        predictions = np.where(score < 0, label1, label2)
        
        if self.option:
            print(f"Test data size: {test_X.shape[1]}")
            predictions_counts = Counter(predictions)
            print("--- Predicted Test Data Label Counts ---")
            for lbl, count in predictions_counts.items():
                print(f"Label '{lbl}': {count} data points")
            print("")
        return predictions

    @property
    def gamma_value(self):
        """float: Resolves underlying model operational gamma definition metrics."""
        return self._gamma_value

    @property
    def bc_term_value(self):
        """float: Resolves active bias term extraction values after optimization loops."""
        return self.bc_term_

    @property
    def class_labels(self):
        """np.ndarray: Evaluated sequence classifications found inside features mapping arrays."""
        return self.unique_labels_


def DBDA(train_X, train_y, test_X, option=False):
    """Distance-Based Discriminant Analysis (DBDA) classifier for HDLSS setups.

    DBDA maps distance-based vectors profiles between evaluation benchmarks, bypassing
    unstable standard pool matrix calculations entirely within high-dimensional regimes.

    Args:
        train_X (np.ndarray): Training space tracking parameters transpositions (p, n).
        train_y (np.ndarray): Class metrics target configurations matching shape (n,).
        test_X (np.ndarray): Test benchmarks validation arrays transpositions (p, N).
        option (bool, default=False): Activates granular execution telemetry print loops.

    Returns:
        np.ndarray: Decoded category label array projections of shape (N,).
    """
    unique_labels = np.unique(train_y)
    class_scores = []
    
    for label in unique_labels:
        data_in_class = train_X[:, train_y == label]
        num_data_in_class = data_in_class.shape[1]
        mean_in_class = np.mean(data_in_class, axis=1).reshape(-1, 1)
        
        if num_data_in_class <= 1:
            raise ValueError("Each class must have more than one training data point.")
        
        trace_cov_matrix = np.sum((data_in_class - mean_in_class)**2) / (num_data_in_class - 1)
        score = np.sum((test_X - mean_in_class)**2, axis=0) - (trace_cov_matrix / num_data_in_class)
        class_scores.append(score)
    
    predictions = unique_labels[np.argmin(class_scores, axis=0)]
    
    if option:
        print("DBDA function called. Set option=False to hide this information.")
        print(f"Training data size: {len(train_y)}")
        print(f"Test data size: {test_X.shape[1]}")
        print(f"Data dimension: {test_X.shape[0]}\n")
        
        train_counts = Counter(train_y)
        predictions_counts = Counter(predictions)
        
        print("--- Training Data Label Counts ---")
        for lbl, count in train_counts.items():
            print(f"Label '{lbl}': {count} data points")
        
        print("\n--- Predicted Test Data Label Counts ---")
        for lbl, count in predictions_counts.items():
            print(f"Label '{lbl}': {count} data points")
        print("")
        
    return predictions


class SklearnBCSVM(BaseEstimator, ClassifierMixin):
    """Scikit-learn compatible wrapper adapter for BiasCorrectedSVM.

    Transforms standard scikit-learn pipeline formats (n_samples, n_features) 
    to inner geometric transpositions (n_features, n_samples) implicitly.
    """

    def __init__(self, kernel='rbf', C=1e12, gamma='scale'):
        """Initializes tracking states matching scikit-learn standard grid definitions."""
        self.kernel = kernel
        self.C = C
        self.gamma = gamma
        self.model_ = None

    def fit(self, X, y):
        """Fits underlying BC-SVM using row-wise sample dimension formats.

        Args:
            X (array-like): Input vectors shape (n_samples, n_features).
            y (array-like): Binary classification targets profile shape (n_samples,).
        """
        self.classes_ = np.unique(y)
        self.model_ = BiasCorrectedSVM(kernel=self.kernel, C=self.C, gamma=self.gamma)
        self.model_.fit(X.T, y)
        return self

    def predict(self, X):
        """Evaluates label assignments for verification arrays.

        Args:
            X (array-like): Test set tracking parameters matching shape (n_samples, n_features).
        """
        return self.model_.predict(X.T)


class SklearnDBDA(BaseEstimator, ClassifierMixin):
    """Scikit-learn wrapper adapter pipeline structure for DBDA classifiers."""

    def fit(self, X, y):
        """Caches training arrays matrices applying implicit axis transpositions."""
        self.classes_ = np.unique(y)
        self.X_train_ = X.T  # Store transpositions as (features, samples)
        self.y_train_ = y
        return self

    def predict(self, X):
        """Executes analytical distance classifications mappings across test batches."""
        return DBDA(self.X_train_, self.y_train_, X.T, option=False)


class SklearnGQDA(BaseEstimator, ClassifierMixin):
    """Scikit-learn wrapper adapter pipeline structure for GQDA classifiers."""

    def fit(self, X, y):
        """Caches training arrays matrices applying implicit axis transpositions."""
        self.classes_ = np.unique(y)
        self.X_train_ = X.T  # Store transpositions as (features, samples)
        self.y_train_ = y
        return self

    def predict(self, X):
        """Executes analytical geometric classification mapping runs over test data arrays."""
        return GQDA(self.X_train_, self.y_train_, X.T, option=False)
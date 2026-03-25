import numpy as np

class MyIsolationTree:
    def __init__(self, height_limit, random_state=None):
        self.height_limit = float(height_limit)
        if isinstance(random_state, np.random.RandomState):
            self.random_state = random_state
        else:
            self.random_state = np.random.RandomState(random_state)
        self.left = None
        self.right = None
        self.split_feature = None
        self.split_value = None
        self.size = 0
    
    def fit(self, X, current_height=0):
        self.size = X.shape[0]
        if current_height >= self.height_limit or self.size <= 1:
            return self
        n_features = X.shape[1]
        self.split_feature = self.random_state.choice(n_features)
        min_val = np.min(X[:, self.split_feature])
        max_val = np.max(X[:, self.split_feature])
        if min_val == max_val:
            return self
        self.split_value = self.random_state.uniform(min_val, max_val)
        left_indices = X[:, self.split_feature] < self.split_value
        right_indices = ~left_indices
        self.left = MyIsolationTree(self.height_limit, self.random_state)
        self.left.fit(X[left_indices], current_height + 1)
        self.right = MyIsolationTree(self.height_limit, self.random_state)
        self.right.fit(X[right_indices], current_height + 1)
        return self
    
    def path_length(self, x, current_height=0):
        if self.left is None or self.right is None:
            if self.size <= 1:
                return current_height
            else:
                return current_height + self._c(self.size)
        
        if x[self.split_feature] < self.split_value:
            return self.left.path_length(x, current_height + 1)
        else:
            return self.right.path_length(x, current_height + 1)
    
    @staticmethod
    def _c(n):
        if n <= 1:
            return 0
        return int(2 * (np.log(n - 1) + 0.5772156649) - 2 * (n - 1) / n)

class MyIsolationForest: 
    def __init__(self, n_estimators=100, max_samples='auto', contamination=0.05, random_state=None): 
        self.n_estimators = n_estimators 
        self.max_samples = max_samples
        self.contamination = contamination
        if isinstance(random_state, np.random.RandomState):
            self.random_state = random_state
        else:
            self.random_state = np.random.RandomState(random_state)
        self.estimators = []
        self.max_depth = None
        self._max_samples = None
        
        if random_state is not None:
            np.random.seed(random_state)
    
    def _get_max_samples(self, n_samples):
        if self.max_samples == 'auto':
            return min(256, n_samples)
        elif isinstance(self.max_samples, (int, float)):
            return min(int(self.max_samples), n_samples)
        else:
            raise ValueError("max_samples should be 'auto' or an integer")
    
    def _get_max_depth(self, n_samples):
        return int(np.ceil(np.log2(max(1, n_samples))))
    
    def fit(self, X):
        X = np.asarray(X)
        n_samples, n_features = X.shape
        self._max_samples = self._get_max_samples(n_samples)
        self.max_depth = self._get_max_depth(self._max_samples)
        
        self.estimators = []
        for _ in range(self.n_estimators):
            subsample_idx = np.random.choice(n_samples, self._max_samples, replace=False)
            X_subsample = X[subsample_idx, :]
            tree = MyIsolationTree(height_limit=self.max_depth)
            tree.fit(X_subsample, current_height=0)
            self.estimators.append(tree)
        
        return self
    
    def path_length(self, X):
        X = np.asarray(X)
        n_samples = X.shape[0]
        depths = np.zeros(n_samples)
    
        for i in range(n_samples):
            depths[i] = np.mean([tree.path_length(X[i, :]) for tree in self.estimators])
    
        return depths
    
    def decision_function(self, X):
        path_lengths = self.path_length(X)
        avg_path_length = self._average_path_length(self._max_samples)
        scores = 2 ** (-path_lengths / avg_path_length)
        return scores
    
    def predict(self, X):
        scores = self.decision_function(X)
        threshold = np.percentile(scores, 100 * (1 - self.contamination))
        return np.where(scores >= threshold, -1, 1)
    
    def _average_path_length(self, n_samples):
        n_samples = int(n_samples)
        if n_samples <= 1:
            return 0
        elif n_samples == 2:
            return 1
        else: 
            return 2 * (np.log(n_samples - 1) + 0.5772156649) - 2 * (n_samples - 1) / n_samples 
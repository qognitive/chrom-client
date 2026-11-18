import numpy as np
from sklearn.model_selection import GroupKFold
from sklearn.utils import check_random_state


class RepeatedGroupKFold:
    """Repeated GroupKFold cross-validator for scikit-learn."""

    def __init__(self, n_splits=5, n_repeats=10, random_state=None):
        self.n_splits = n_splits
        self.n_repeats = n_repeats
        self.random_state = random_state

    def split(self, X, y=None, groups=None):
        if groups is None:
            raise ValueError("The 'groups' parameter must be provided.")

        rng = check_random_state(self.random_state)
        # Generate a distinct seed for each repeat
        seeds = rng.randint(0, np.iinfo(np.int32).max, size=self.n_repeats)

        for seed in seeds:
            gkf = GroupKFold(
                n_splits=self.n_splits,
                shuffle=True,
                random_state=seed
            )
            yield from gkf.split(X, y, groups=groups)

    def get_n_splits(self, X=None, y=None, groups=None):
        return self.n_splits * self.n_repeats
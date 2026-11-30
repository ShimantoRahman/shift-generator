# shift-generator

Dataset shift generator using Gaussian copulas, as used in *What Dataset Shift Costs: Separating Market Change from
Avoidable Loss in Cost-Sensitive Classification*.

The generator is fitted on a real binary classification dataset. Each class is modelled by a Gaussian copula (or a
mixture of Gaussian copulas), which keeps the marginal distribution of each feature separate from the dependence
between features. This makes it possible to change one aspect of the data at a time:

| Shift | Method | What changes |
|---|---|---|
| Label | `label_shift(odds_ratio=o)` or `label_shift(prevalence=p)` | the class prevalence; the features within each class stay the same |
| Marginal | `marginal_shift(columns, s)` | the quantile function of each feature in `columns` is multiplied by `s` |
| Covariance | `covariance_shift(columns, s)` | the Fisher z-transform of each correlation within `columns` is multiplied by `s` |

Marginal and covariance shifts apply to both classes by default; `classes=(1,)` restricts them to the positive class.
Each shift returns a new generator, so shifts can be chained.

## Usage

All code is in [`shift_generator.py`](shift_generator.py). Copy it into your project and install the dependencies:

```
pip install numpy pandas scipy scikit-learn
```

```python
from shift_generator import ShiftGenerator

generator = ShiftGenerator.fit(X, y)  # numeric features without missing values, labels 0/1
X_train, y_train = generator.sample(10_000, random_state=0)

# twice the odds of the positive class, and income and spending 10% lower
shifted = generator.label_shift(odds_ratio=2).marginal_shift(['income', 'spending'], 0.9)
X_test, y_test = shifted.sample(10_000, random_state=1)
```

For data with distinct groups of behaviour within a class, `ShiftGenerator.fit(X, y, n_components=k)` fits a mixture
of `k` copulas per class.

[`example.ipynb`](example.ipynb) walks through a full example on the Default of Credit Card Clients data: fitting,
checking the synthetic data against the real data, generating each kind of shift and measuring its effect on a model.
To run it, `pip install -r requirements.txt`.

## License

MIT

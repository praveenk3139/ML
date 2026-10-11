import numpy as np
import matplotlib.pyplot as plt
from statsmodels.nonparametric.smoothers_lowess import lowess

x = np.linspace(0, 2 * np.pi, 100)
y = np.sin(x) + 0.3 * np.random.randn(100)

yest = lowess(y, x, frac=0.25, it=3)

plt.plot(x, y, 'r.')
plt.plot(yest[:, 0], yest[:, 1], 'b-')
plt.show()

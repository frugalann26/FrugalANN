#!/usr/bin/env python3
# Distance-estimation accuracy, the initial interval failures and the fixed-depth comparison from the FP64 diagnostic.
from common import diagnostic, plot, unstage

diagnostic()
unstage()
plot('accuracy_model')
plot('text_numbers')

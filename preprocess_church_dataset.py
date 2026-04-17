import numpy as np
import torch
from torch.utils.data import Dataset

l_memmap = np.memmap('dataset/church_outdoor_train_l.dat', dtype='float32', mode='r', shape=(126227, 64, 64, 1))
ab_memmap = np.memmap('dataset/church_outdoor_train_ab.dat', dtype='float32', mode='r', shape=(126227, 64, 64, 2))
N = 126227   # number of samples
train_ratio = 0.8
N_train = int(N * train_ratio)
l_train = l_memmap[:N_train]
ab_train = ab_memmap[:N_train]
l_test = l_memmap[N_train:]
ab_test = ab_memmap[N_train:]

# Save training data
l_train.tofile('dataset/church_outdoor_train_l.dat')
ab_train.tofile('dataset/church_outdoor_train_ab.dat')

# Save testing data
l_test.tofile('dataset/church_outdoor_test_l.dat')
ab_test.tofile('dataset/church_outdoor_test_ab.dat')
# file to determine Behavioural distance between two expressions
# ================================
# Karin Yu, 2026
# Note: can be done locally
# depends on batch size

import numpy as np
import h5py
import os
import pickle
import time

# parameters to define
BATCH_SIZE = 128
BOOL_POSTPROCESS = False # not necessary in newer ones
# benchmark B1, turn off order
#data_file = '../data/data_nlode_b1_11k_vf_train.h5'
#dump_data_file = '../data/data_nlode_b1_11k_vf_behavioural_corr_batch'+str(BATCH_SIZE)+'_train.pkl'
# benchmark B2
#data_file = '../data/data_nlode_b2_datagen_51k_vf_train.h5'
#dump_data_file = '../data/data_nlode_b2_datagen_51k_vf_behavioural_batch'+str(BATCH_SIZE)+'_train.pkl'
data_file = '../data/data_b2_2k_vf_train.h5'
dump_data_file = '../data/data_b2_2k_vf_behavioural_batch'+str(BATCH_SIZE)+'_train.pkl'
# benchmark B3
#data_file = '../data/data_nlode_b3_datagen_41k_vf_train.h5'
#data_file_post = '../data/data_b3_simple_21k_vf_train_clipped.h5'
#dump_data_file = '../data/data_nlode_b3_datagen_41k_vf_behavioural_batch'+str(BATCH_SIZE)+'_train.pkl'

def getBehaviouralDistance(mean1, std1, mean2, std2):
    W2 = (mean1-mean2)**2+(std1-std2)**2
    W2 = np.nan_to_num(W2, nan=1e-10)
    W2 = np.clip(W2, 1e-10, 1e10)
    return np.log(np.mean(W2))

def getBehaviouralDistance_matrix(mean, std):
    n = mean.shape[0]
    M = np.zeros((n, n))
    for i in range(n):
        for j in range(i, n):  # only upper triangle
            # for B1
            #d = getBehaviouralDistance(mean[i, :, :], std[i, :, :], mean[j, :, :], std[j, :, :])
            # for B2 and B3
            d = getBehaviouralDistance(mean[i,:,:,:], std[i,:,:,:], mean[j,:,:,:], std[j,:,:,:])
            if d < 0: # as logarithm becomes negative
                M[i, j] = 0
                M[j, i] = 0
            else:
                M[i, j] = d
                M[j, i] = d  # symmetrical matrix

    return M

# Load dataset
if os.path.isfile(data_file):
    print(f"File {data_file} exists.")
h5f = h5py.File(data_file, 'r')
mean = h5f['mean'][:]
std = h5f['std'][:]
idxes = h5f['idx'][:]
all_order = h5f['order'][:] # B1 turn off, B2 and B3 turn on
all_onehot = h5f['onehot'][:]
print('Data size:', mean.shape)
h5f.close()

# Divide dataset into batches
expr_dataset_dict = {}
for i in range(0, mean.shape[0], BATCH_SIZE):
    batch_mean = mean[i:i+BATCH_SIZE,:,:]#,:]
    batch_std = std[i:i+BATCH_SIZE,:,:]#,:]
    batch_idxes = idxes[i:i+BATCH_SIZE]
    expr_dataset_dict[str(i//BATCH_SIZE)] = {'mean': batch_mean, 'std': batch_std,'idx': batch_idxes}

# Calculate behavioural Distance for BatchSize + IDX
start_time = time.time()
for batch in expr_dataset_dict.keys():
    batch_mean = expr_dataset_dict[batch]['mean']
    batch_std = expr_dataset_dict[batch]['std']
    batch_idxes = expr_dataset_dict[batch]['idx']
    W_matrix = getBehaviouralDistance_matrix(expr_dataset_dict[batch]['mean'],
                                             expr_dataset_dict[batch]['std'])
    expr_dataset_dict[batch]['W_matrix'] = W_matrix
    # save memory
    expr_dataset_dict[batch].pop('mean', None)
    expr_dataset_dict[batch].pop('std', None)
    print('Current time:', time.time() - start_time, 's for batch', batch)
end_time = time.time()
print('Total time taken: {:.3f} s'.format(end_time - start_time))

with open(dump_data_file, "wb") as f:
    pickle.dump(expr_dataset_dict, f)

if BOOL_POSTPROCESS:
    # postprocess data
    mean = np.clip(mean, -1e10, 1e10)
    std = np.clip(std, 0, 1e10)
    mean = np.nan_to_num(mean, nan=0.0, posinf=1e10, neginf=-1e10)
    std = np.nan_to_num(std, nan=1e10, posinf=1e10, neginf=1e10)

    h5fd = h5py.File(data_file_post, 'w')
    h5fd.create_dataset('onehot', data=all_onehot)
    #h5fd.create_dataset('order', data=all_order) # B1 turn off
    h5fd.create_dataset('mean', data=mean)
    h5fd.create_dataset('std', data=std)
    h5fd.create_dataset('idx', data=idxes)
    h5fd.close()
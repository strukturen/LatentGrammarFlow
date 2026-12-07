# Trains model
# ========================
# Karin Yu, 2026

# trains FSQ-VAE Model with behavioural loss

__author__ = 'Karin Yu'

import h5py
import random
from parser.cfg_parser import *
from src.model_vae_vf_b2 import *
import torch
import os
from tqdm import tqdm
import matplotlib.pyplot as plt
import sys
import pickle

# file to train model
if len(sys.argv) > 1:
    LATENT = int(str(sys.argv[1])) # defined in command line (e.g. python3 SolutionSolver.py 3) for case = '3'
    FSQ_LEVELS = int(sys.argv[2]) # FSQ_LEVELS
    BETA_W = int(sys.argv[3])
else:
    LATENT = 18
    FSQ_LEVELS = 8
    BETA_W = 4

# modifiable parameters
BATCH = 128
if BETA_W == 0: BETA = 0.1
elif BETA_W == 1: BETA = 0.01
elif BETA_W == 2: BETA = 0.001
elif BETA_W == 3: BETA = 0.0001
elif BETA_W == 4: BETA = 0.00001
elif BETA_W == 5: BETA = 0.000001
Encoder_type = 'conv'
rnn_type = 'bigru'
num_hidden = 2
HIDDEN = 80
MODE = 'cpu' #cuda or cpu
CONV1 = 7
decoder_activation = 'ELU'
# B1, turn order stuff off and n_du, use model_vae_vf_b1
# RES_HIDDEN = 60
# num_data = '_11k'
# data_onehot_file = 'data/data_nlode_b1'+num_data+'_vf_train.h5'
# data_behavioural_file = 'data/data_nlode_b1'+num_data+'_vf_behavioural_corr_batch'+str(BATCH)+'_train.pkl'
# testdata_file = 'data/data_nlode_b1'+num_data+'_test.txt'
# data_test_onehot_file = 'data/data_nlode_b1'+num_data+'_vf_test.h5'
# grammar_file = 'grammar/nlode_b1.grammar'
# MAX_LEN = 40
# name_tag = 'fsqae_vf_b1_'
# B2, use model_vae_vf_b2.py
RES_HIDDEN = 60
num_data = '_51k'
data_onehot_file = 'data/data_nlode_b2_datagen'+num_data+'_vf_train.h5'
data_behavioural_file = 'data/data_nlode_b2_datagen'+num_data+'_vf_behavioural_batch'+str(BATCH)+'_train.pkl'
testdata_file = 'data/data_nlode_b2_datagen'+num_data+'_test.txt'
data_test_onehot_file = 'data/data_nlode_b2_datagen'+num_data+'_vf_test.h5'
grammar_file = 'grammar/nlode_b2_gvae.grammar'
name_tag = 'fsqae_vf_b2_'
MAX_LEN = 70
# B3, use model_vae_vf_b3
# RES_HIDDEN = 60
# num_data = '_41k'
# data_onehot_file = 'data/data_nlode_b3_datagen'+num_data+'_vf_train.h5'
# data_behavioural_file = 'data/data_nlode_b3_datagen'+num_data+'_vf_behavioural_batch'+str(BATCH)+'_train.pkl'
# testdata_file = 'data/data_nlode_b3_datagen'+num_data+'_test.txt'
# data_test_onehot_file = 'data/data_nlode_b3_datagen'+num_data+'_vf_test.h5'
# grammar_file = 'grammar/nlode_b3_gvae.grammar'
# name_tag = 'fsqae_vf_b3_'
# MAX_LEN = 65
#
W_scale = 1
if W_scale == -1: WSCALE = 1
elif W_scale == 0: WSCALE = 0.1
elif W_scale == 1: WSCALE = 0.01
elif W_scale == 2: WSCALE = 0.001
elif W_scale == 3: WSCALE = 0.0001
GradientClip = 0
EARLYSTOPPING = 2000
###-----------------###

# load common arguments
num_coeff_samples = 25
u_low, u_high, n_u = 0, 100, 16
du_low, du_high, n_du = 0, 500, 16
t_low, t_high, n_t = 0, 10, 8

# random seed
seed = 11

random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
torch.cuda.manual_seed_all(seed)

### 1. load dataset
if os.path.isfile(data_onehot_file):
    print(f"File {data_onehot_file} exists.")
h5f = h5py.File(data_onehot_file, 'r')
#print(h5f.keys())
onehot_data = h5f['onehot'][:]
mean_data = h5f['mean'][:]
std_data = h5f['std'][:]
onehot_data = torch.from_numpy(onehot_data).float()
order_label = h5f['order'][:] # B1 turn off
order_label = torch.from_numpy(order_label)
mean_data = torch.from_numpy(mean_data).float()
#mean_data = torch.sign(mean_data)*torch.log(torch.abs(mean_data)+1e-10)
std_data = torch.from_numpy(std_data).float()
#std_data = torch.log(std_data).float()
input_data = torch.hstack((mean_data, std_data)).view(onehot_data.shape[0], 2*n_t,n_u, n_du)# B1: no , n_du)
input_data = torch.nan_to_num(input_data, nan=0.0)
input_data = torch.clamp(input_data, -1e10, 1e10)
print('One hot encoded data:', onehot_data.shape)
h5f.close()

# Behavioural distances in pickle
if os.path.isfile(data_behavioural_file):
    print(f"File {data_behavioural_file} exists.")
with open(data_behavioural_file, 'rb') as f:
    behavioural_dict = pickle.load(f)
print('Loaded behavioural distances for batch size ', BATCH)
for k in behavioural_dict.keys():
    behavioural_dict[k]['W_matrix'] = torch.from_numpy(behavioural_dict[k]['W_matrix']).float()


class Model_Dataset(torch.utils.data.Dataset):
    def __init__(self, one_hot_encoding, order_data = None, input_data = None):
        self.one_hot_encoding_outputs = torch.tensor(np.array(one_hot_encoding))
        if order_data is not None:
            self.order_data = torch.tensor(np.array(order_data))
        if input_data is not None:
            self.input = input_data
        if MODE != 'cpu':
            self.one_hot_encoding_outputs = self.one_hot_encoding_outputs.to(MODE)
            if hasattr(self, 'order_data'):
                self.order_data = self.order_data.to(MODE)
            if hasattr(self, 'input'):
                self.input = self.input.to(MODE)

    def __len__(self):
        return self.one_hot_encoding_outputs.shape[0]

    def __getitem__(self, idx):
        """
        Args:
            idx (int): The index of the sample to fetch.
        Returns:
            tuple: (data, target) pair for the given index.
        """
        sample_one_hot_encoding_output = self.one_hot_encoding_outputs[idx]
        sample_dict = {'x': sample_one_hot_encoding_output}
        if hasattr(self, 'order_data'):
            sample_dict['order'] = self.order_data[idx]
        if hasattr(self, 'input'):
            sample_dict['input'] = self.input[idx]

        return sample_dict

# 2. load grammar file
grammar = Grammar(grammar_file)
dimensions = len(grammar.productions)
# attributes come into effect after decoding during sampling - here we don't sample yet

# 3. define model architecture and model_save file
params = {'hidden': HIDDEN, 'conv1': CONV1, 'conv2': CONV1+1, 'conv3': CONV1+2, 'rnn': rnn_type, 'num_hidden': num_hidden, 'encoder_type': Encoder_type, 'decoder_act': decoder_activation, 'mode': MODE, 'levels':FSQ_LEVELS, 'res_hidden': RES_HIDDEN,'W_scale': WSCALE, 'n_t': n_t, 'n_u': n_u, 'n_du': n_du, 'beta': BETA}
if Encoder_type == 'conv':
    model_save = name_tag+params['rnn']+'_'+str(params['num_hidden'])+'h' + str(params['hidden']) + '_c'+str(params['conv1'])+str(params['conv2'])+str(params['conv3'])+'_rh'+str(RES_HIDDEN)+'_L' + str(LATENT) + '_FSQ4L'+str(FSQ_LEVELS)+'_B'+str(BETA_W)+'_W'+str(W_scale)+'_'+decoder_activation+'_GC'+str(GradientClip)+'_bs' + str(BATCH) + '_ES' + str(EARLYSTOPPING)+num_data

model = FSQVAE_Model(MODE, grammar)
print('Model name:', model_save)
print('Max. length:', MAX_LEN)


# 4. if this results file exists already load it
if os.path.isfile(model_save+'.model'):
    model.load(grammar.productions, model_save+'.model', latent_dim = LATENT, hypers = params, max_length=MAX_LEN)
else:
    model.create(grammar.productions, max_length=MAX_LEN, latent_dim = LATENT, hypers = params)

# set to training
model.encoder.train()
model.decoder.train()

num_trainable_params_enc = sum(p.numel() for p in model.encoder.parameters() if p.requires_grad)
num_trainable_params_dec = sum(p.numel() for p in model.decoder.parameters() if p.requires_grad)
num_trainable_params_quant = sum(p.numel() for p in model.autoencoder.quantization.parameters() if p.requires_grad)
print(f'Number of trainable parameters: {num_trainable_params_enc}, {num_trainable_params_dec}')
print(f'Number of trainable parameters in quantization: {num_trainable_params_quant}')

# assign the dataset
Dataset = Model_Dataset(onehot_data, input_data)
validation_split = 0.1
dataset_size = len(Dataset)

class BatchSampler(torch.utils.data.Sampler):
    """Iterate over a precomputed list of batches (list of lists of indices)."""
    def __init__(self, batch_indices):
        self.batch_indices = batch_indices

    def __iter__(self):
        for batch in self.batch_indices:
            yield batch

    def __len__(self):
        return len(self.batch_indices)

# round to number of batch sizes
valid_nr_batches = max(round((dataset_size * validation_split) / BATCH),1)
valid_size = int(valid_nr_batches * BATCH)
train_size = int(dataset_size - valid_size)
print('train', train_size, 'valid', valid_size)
valid_batch_indices =[list(range(i,i+BATCH)) for i in range(0, valid_size, BATCH)]
train_batch_indices = [list(range(i,min(i+BATCH, dataset_size))) for i in range(valid_size, dataset_size, BATCH)]
#valid_batch_sampler = torch.utils.data.BatchSampler(torch.utils.data.SequentialSampler(valid_batch_indices), batch_size=BATCH, drop_last=False)
#train_batch_sampler = torch.utils.data.BatchSampler(torch.utils.data.SequentialSampler(train_batch_indices), batch_size=BATCH, drop_last=False) #torch.utils.data.SequentialSampler
valid_dataset = torch.utils.data.Subset(Dataset, range(0, valid_size))
train_dataset = torch.utils.data.Subset(Dataset, range(valid_size, dataset_size))
valid_loader = torch.utils.data.DataLoader(valid_dataset,  batch_sampler = BatchSampler(valid_batch_indices))#valid_batch_sampler)
train_loader = torch.utils.data.DataLoader(Dataset, batch_sampler = BatchSampler(train_batch_indices))#train_batch_sampler)

def loop_dataset(phase, ae, data_size, data_loader, optimizer=None):
    total_loss = []
    #pbar = tqdm(range(0, (data_size+ (BATCH - 1) * (optimizer is None)) //BATCH), unit='batch', miniters=5000, mininterval=5)

    if phase == 'train' and optimizer is not None:  # training
        ae.train()
        batch_init = valid_nr_batches
    else:  # validation
        ae.eval()
        batch_init = 0

    n_samples = 0
    for batch_idx, batch in enumerate(data_loader):
        # input shape: BATCH x INPUT_DIM
        # One-hot encoding shape: BATCH x MAX_LEN x DIMENSIONS
        batch_size = batch['x'].size(0)

        loss_list = ae.forward(batch['x'].permute(1, 0, 2).float().permute(1, 2, 0), behavioural_dict[str(int(batch_idx + batch_init))]['W_matrix'])

        loss = loss_list[0]+loss_list[1] # total loss
        recon_loss = loss_list[0].data.cpu().numpy()
        behavioural_loss = loss_list[1].data.cpu().numpy()
        minibatch_loss = loss.data.cpu().numpy()
        #pbar.set_description(' %s LOSS: %0.5f RECON: %0.5f WS: %0.5f' % (phase, minibatch_loss, recon_loss, behavioural_loss))

        if optimizer is not None:
            optimizer.zero_grad()
            loss.backward()
            if GradientClip > 0:
                torch.nn.utils.clip_grad_norm_(ae.parameters(), GradientClip)
            optimizer.step()
        total_loss.append(np.array([minibatch_loss, recon_loss, behavioural_loss]) * batch_size)

        n_samples += batch_size
    total_loss = np.array(total_loss)
    avg_loss = np.sum(total_loss, 0) / n_samples

    return avg_loss

# 5. train model
optimizer = torch.optim.Adam(model.autoencoder.parameters(), lr=0.001)
lr_scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', factor=0.9, patience=500, min_lr=0.0001)

best_valid_loss = None
best_valid_loss_idx = 0
history = []
epoch = 0

while epoch < EARLYSTOPPING or (epoch - best_valid_loss_idx) < EARLYSTOPPING:

    avg_loss = loop_dataset('train', model.autoencoder, train_size, train_loader, optimizer)
    print('>> average \033[92mtraining\033[0m of epoch %d: loss %.5f ' % (epoch, avg_loss[0])) #perp %.5f kl %.5f, avg_loss[1], avg_loss[2]

    if epoch % 1 == 0:
        valid_loss = loop_dataset('valid', model.autoencoder, valid_size, valid_loader)
        print('\033[>> average valid of epoch %d: loss %.5f recon %.5f beh %.5f\033[0m' % (
        epoch, valid_loss[0], valid_loss[1], valid_loss[2]))#, perp %.5f kl %.5f
        valid_loss = valid_loss[0]
        lr_scheduler.step(valid_loss)
        history.append([epoch, avg_loss[0], valid_loss])
        if best_valid_loss is None or valid_loss < best_valid_loss:
            best_valid_loss_idx = epoch
            best_valid_loss = valid_loss
            print('----saving to best model since this is the best valid loss so far.----')
            model.save(model_save + '.model')
    epoch += 1
history = np.array(history)
plt.figure()
plt.plot(history[:, 0], history[:, 1], label='training loss')
plt.plot(history[:, 0], history[:, 2], label='validation loss')
plt.legend()
plt.yscale('log')
plt.savefig( model_save+'.png', dpi = 300)
plt.show()

grammar.add_disallowed({})
grammar_model = GrammarModel(grammar, model_save+'.model', latent_dim=LATENT, modeltype = 'FSQVAE', hypers = params, mode = MODE, max_length = MAX_LEN)
grammar_model.vae.encoder.eval()
grammar_model.vae.decoder.eval()

# check and encode
with open(testdata_file, 'r') as f:
    equations = f.readlines()
print('### Reconstruction of test equations:')
# load test data
# One-hot-encoded vectors in h5py
if os.path.isfile(data_test_onehot_file):
    print(f"File {data_test_onehot_file} exists.")
h5f = h5py.File(data_test_onehot_file, 'r')
mean_data_test = h5f['mean'][:]
std_data_test = h5f['std'][:]
mean_data_test = torch.from_numpy(mean_data_test).float()
std_data_test = torch.from_numpy(std_data_test).float()
input_data_test = torch.hstack((mean_data_test, std_data_test)).view(mean_data_test.shape[0], 2*n_t,n_u, n_du)# B1: no , n_du)
input_data_test = torch.nan_to_num(input_data_test, nan=0.0)
input_data_test = torch.clamp(input_data_test, -1e10, 1e10)
h5f.close()

recon_loss_avg, acc_avg = 0, 0
cnt = 0
corr = 0
for i in range(len(equations)):
    z = grammar_model.encode([equations[i][:-1]])#, input_data_test[i,:,:,:].unsqueeze(0))
    z = torch.flatten(z).unsqueeze(0)
    decoded, recon_loss, acc = grammar_model.decode(z, with_attr=False)
    recon_loss_avg = (cnt * recon_loss_avg + recon_loss) / (cnt + 1)
    acc_avg = (cnt * acc_avg + acc) / (cnt + 1)
    cnt += 1
    if decoded[0] == equations[i][:-1]:
        corr += 1
print('Number of correct equations: ', corr)
print('Average reconstruction loss: {:.5f}'.format(recon_loss_avg))
print('Average accuracy: {:.5f}'.format(acc_avg))
# Trains model
# ========================
# Karin Yu, 2025

# Trains Predictor guidance and diffusion model after FSQ-VAE has been trained

# according to Nisonoff et al. 2025 paper

__author__ = 'Karin Yu'

import h5py
import random
from parser.cfg_parser import *
import torch
import os
import copy
from pathlib import Path
import matplotlib.pyplot as plt
from src import logging
from src import model_training
from src import models
from src import config_handling
from src import factory
from src import utils
from src import managers
from src import model_vae_vf_b2 as model_vae

# Configuration
BATCH = 512
# B3
# fsqae_modelname = 'fsqae_vf_b3_bigru_2h80_c789_rh60_L17_FSQ4L9_B3_W1_ELU_GC0_bs512_ES2000_41k.model'
# num_data = '_41k'
# data_file = 'data/data_nlode_b3_datagen'+num_data+'_vf_train.h5'
# testdata_file = 'data/data_nlode_b3_datagen'+num_data+'_test.txt'
# grammar_file = 'grammar/nlode_b3_gvae.grammar'
# yaml_file_name = 'training_cfg_b3_diffusion.yaml'
# MAX_LEN = 65
# LATENT = 17
# FSQ_LEVELS = 9
# B2
fsqae_modelname = 'fsqae_vf_b2_bigru_2h80_c789_rh60_L24_FSQ4L9_B3_W1_ELU_GC0_bs512_ES2000_51k.model'
num_data = '_51k'
MAX_LEN = 70
data_file = 'data/data_nlode_b2_datagen'+num_data+'_vf_train.h5'
testdata_file = 'data/data_nlode_b2_datagen'+num_data+'_test.txt'
grammar_file = 'grammar/nlode_b2_gvae.grammar'
yaml_file_name = 'training_cfg_b2_diffusion.yaml'
LATENT = 24
FSQ_LEVELS = 9


MODE = 'cpu'
Encoder_type = 'conv'
RES_HIDDEN = 60
CONV1 = 7

rnn_type = 'bigru'
decoder_activation = 'ELU'
HIDDEN = 80
num_hidden = 2
WSCALE = 0.01
#FSQ-VAE model data
params = {'hidden': HIDDEN, 'conv1': CONV1, 'conv2': CONV1+1, 'conv3': CONV1+2, 'rnn': rnn_type, 'num_hidden': num_hidden, 'encoder_type': Encoder_type, 'decoder_act': decoder_activation, 'mode': MODE, 'levels':FSQ_LEVELS, 'res_hidden': RES_HIDDEN, 'W_scale': WSCALE, 'beta': 1e-3}

FSQ_scale_factor = int(FSQ_LEVELS/2)
print('FSQ scale factor:', FSQ_scale_factor)

# load common arguments
#exec(open('../grammar/common_args.py').read())
#exec(open('../grammar/data_args_vf.py').read())

# 2. load grammar file
grammar = Grammar(grammar_file)
dimensions = len(grammar.productions)

# random seed
seed = 19260817

random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
torch.cuda.manual_seed_all(seed)

# create configuration file
cfg = config_handling.load_cfg_from_yaml_file(yaml_file_name)

# Deepcopy the original cfg
original_cfg = copy.deepcopy(cfg)

### 1. load dataset
if os.path.isfile(data_file):
    print(f"File {data_file} exists.")
h5f = h5py.File(data_file, 'r')
#print(h5f.keys())
data = h5f['onehot'][:] # sometimes also named 'data'
data = torch.from_numpy(data).float()
order_label = h5f['order'][:]
order_label = torch.from_numpy(order_label)
print('One hot encoded data:', data.shape)
h5f.close()

class Model_Dataset(torch.utils.data.Dataset):
    def __init__(self, one_hot_encoding, quantized_data, order_data = None):
        self.one_hot_encoding_outputs = one_hot_encoding
        if order_data is not None:
            self.order_data = order_data
        self.quantized_latent_data = quantized_data
        if MODE != 'cpu':
            self.one_hot_encoding_outputs = self.one_hot_encoding_outputs.to(MODE)
            if hasattr(self, 'order_data'):
                self.order_data = self.order_data.to(MODE)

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
        sample_quantized = self.quantized_latent_data[idx]
        sample_dict = {'one_hot': sample_one_hot_encoding_output, 'x': sample_quantized}
        if hasattr(self, 'order_data'):
            sample_dict['order'] = self.order_data[idx]

        return sample_dict

# 2. create grammar model,
grammar_model = model_vae.GrammarModel(grammar, fsqae_modelname, latent_dim=LATENT, modeltype = 'FSQVAE', hypers = params, mode = MODE, max_length = MAX_LEN)

# preprocess data
grammar_model.vae.encoder.eval()
# data shape, dataset_size x MAX_LEN x DIM (= num. rules)
z_data = grammar_model.vae.encoder(np.transpose(data, [0, 2, 1]))#data.permute(1, 0, 2).float().permute(1, 2, 0))
# z_data shape, dataset_size x LATENT x NUM LEVELS
z_data = grammar_model.vae.autoencoder.quantization(z_data)
z_data = torch.flatten(z_data, start_dim = 1).detach()*FSQ_scale_factor # turn into dataset_size x LATENT*NUM LEVELS
print('Data shape after quantization and encoding:', z_data.shape)

# Data = Sequences of rules, z_data, order label
# Predictor is trained with pairs of z_data (after quantization) and order label
Dataset = Model_Dataset(data, z_data, order_data = order_label)
validation_split = 0.1
dataset_size = len(Dataset)
train_size = int((1-validation_split)*dataset_size)
valid_size = int(dataset_size-train_size)
train_dataset, val_dataset = torch.utils.data.random_split(Dataset, [train_size, valid_size])
print('train', train_size, 'valid', valid_size)

train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=BATCH, shuffle=True)
valid_loader = torch.utils.data.DataLoader(val_dataset, batch_size=BATCH, shuffle=False)

# Define a logger
log_file_path = str(Path(cfg.outputs_dir, 'log.txt'))
logger = logging.define_logger(log_file_path, file_logging_level='INFO', stream_logging_level='DEBUG')

# Set the logging level of matplotlib to 'info' (to avoid a plethora of irrelevant matplotlib DEBUG logs)
plt.set_loglevel('info')

# Generate orchestrator from cfg
# Remark: This will update cfg
#orchestrator = factory.Orchestrator(cfg, logger=logger)

# assemble denoising model
utils.set_random_seed(cfg.denoising_model.init_seed)
time_encoder = factory.DummyTimeEncoder()
denoising_model = models.DenoisingModel(cfg, time_encoder=time_encoder, logger=logger)
optimizer_handle = getattr(torch.optim, cfg.training.denoising_model.optimizer)
denoising_optimizer = optimizer_handle(denoising_model.parameters(), lr=cfg.training.denoising_model.lr)
print('Loaded denoising model')

# assemble predictor model
utils.set_random_seed(cfg.order_predictor_model.init_seed)
if cfg.order_predictor_model.type == 'categorical':
    if logger is None:
        logger.info("Using a categorical predictor-guide model for "+cfg.order_predictor_model.y_guide_name+".")
    else:
        print("Using a categorical predictor-guide model for "+cfg.order_predictor_model.y_guide_name+".")
    order_predictor_model = models.CategoricalPredictorGuideModel(num_categories=3,
                                              model_cfg=cfg.order_predictor_model,
                                              general_cfg=cfg,
                                              time_encoder=time_encoder,
                                              logger=logger)
# Define the optimizer
optimizer_handle = getattr(torch.optim, cfg.training.order_predictor_model.optimizer)
order_predictor_optimizer = optimizer_handle(order_predictor_model.parameters(),
                                                     lr=cfg.training.order_predictor_model.lr)
print('Loaded predictor model')

predictor_models_dict = {'order_predictor_model': {
        'model': order_predictor_model,
        'optimizer': order_predictor_optimizer}}

manager = managers.DFMManager(cfg, denoising_model=denoising_model, denoising_optimizer=denoising_optimizer, predictor_models_dict=predictor_models_dict, logger=logger)

train_models = ['denoising_model', 'order_predictor_model']

for model_name in train_models:
    if model_name == 'denoising_model':
        train_dataloader = train_loader
    else:
        y_guide_name = cfg.order_predictor_model.y_guide_name
        property_set_name = f"train_{y_guide_name}"
        train_dataloader = train_loader

    model_training.train_model(manager, train_dataloader, which_model = model_name, num_epochs = cfg.training[model_name].num_epochs,
                               validation_dataloader = valid_loader, random_seed = cfg.training[model_name].seed,
                               logger = logger)

    manager.save_model(model_name, overwrite = True)





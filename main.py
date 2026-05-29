import torch, pickle, os
import pandas as pd
from src.Experiment import Experiment
import gc
import argparse

torch.manual_seed(99)
gc.collect()
torch.cuda.empty_cache()
torch.cuda.ipc_collect()

if __name__ == "__main__":
    #Parsing arguments
    parser = argparse.ArgumentParser(description='ParametricModel')

    #Training Params
    parser.add_argument('--load_epoch',             type = int, default = 0 ,        help = "loads model at a particular epoch for training")
    parser.add_argument('--pred_horizon',           type = int, default = 30,        help = "Number of steps to predict over while calculating loss")

    #Models
    parser.add_argument('--seq_model',  type = str, default = "TransformerModel",  help = "Sequence model to be used for the training")
    parser.add_argument('--AE_Model',   type = str, default = "Autoencoder", help = "Autoencoder model to be used for the training")

    #training Params ARGS
    parser.add_argument('--lr',      type = float, default=5e-5)
    parser.add_argument('--nepochs', type = int,   default=2000, help = "Number of epochs for training")
    parser.add_argument('--lambda_stateloss', type = float, default = 1.0, help = "Direct supervision weight")

    #AUTOENCODER Params ARGS
    parser.add_argument('--num_obs',            type = int,   default=4,   help = "Latent Size of the Autoencoder")

    #Transfo Params ARGS
    parser.add_argument('--seq_len',          type = int,   default=20,     help = "length of the sequence for memory term")
    parser.add_argument('--nattblocks',       type = int,   default=2,     help = "Number of attention blocks in the transformer")
    parser.add_argument('--nheads',       type = int,   default=8,     help = "Number of attention heads")
    parser.add_argument('--hidden_dim',       type = int,   default=64,     help = "Number of attention heads")

    #Data Params ARGS
    parser.add_argument('--ntransients', type = int,   default = 0, help = "number of trainsients to discard in the intial part of the dataset")
    parser.add_argument('--nenddata',    type = int,   default = None,  help = "if we want to skip last parts of the dataset")
    parser.add_argument('--bs',          type = int,   default = 64 ,   help = "BatchSize")
    parser.add_argument('--train_size',  type = float, default = 0.8,   help = "Train Data Proportion")

    #Directory Params ARGS
    parser.add_argument('--exp_dir',         type = str, default = "pre_trained_model/",   help = "Directory for the Experiment")
    parser.add_argument('--load_exp_name',   type = str, default = "",   help = "Name of the experiment to be loaded")
    parser.add_argument('--data_path',        type = str, default = "Data/vawt_dataset_uvw_param_force.npz", help = "Directory for the Data")
    parser.add_argument('--nsave',           type = int,   default = 100, help = "save every nsave number of epochs")
    parser.add_argument('--info',            type = str, default = "_",  help = "extra infomration to be added to the experiment name")

    args = parser.parse_args()
    #############################################################################
    
    ##Running from scratch  
    if args.load_epoch == 0:
        ROM = Experiment(args)
        ROM.main_train(load_model = False)
    if args.load_epoch != 0:
        ROM = Experiment(args)
        ROM.main_train(load_model = True)

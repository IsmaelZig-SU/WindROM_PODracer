import numpy as np
import csv, h5py, json, pickle
import torch
from torch.utils.data import DataLoader
from src.PreProc_Data.DataProc import ParametricDataset


class DynSystem_Data:

    def load_and_preproc_data(self):
        '''
        loads and preprocesses data
        Requires
        --------
        data_dir, norm_input
        Generates
        ---------
        lp_data (numpy tensor): [num_traj, timesteps, statedim] Loaded Data
        data_args (dict)      :  Attributes of the loaded data
        '''
        
        raw_dict = dict(np.load(self.data_path, allow_pickle=True))
      
        traj_to_keep = [0, 2, 3]

        print(raw_dict['params'])
        
        fields = torch.tensor(raw_dict['fields'], dtype=torch.float32)[traj_to_keep] # [N, T, statedim...]
        force = torch.tensor(raw_dict['forces'], dtype=torch.float32)[traj_to_keep] # [N, T, 4]
        self.params = torch.tensor(raw_dict['params'], dtype=torch.float32)[traj_to_keep] # [N, param_dim] or [N]
       
        if len(self.params.shape) > 1 : 
            self.param_dim = self.params.shape[-1]
        else : 
            self.param_dim = 1

        self.lp_data = fields[:, self.ntransients:self.nenddata, ...]
        self.lp_force = force[:, self.ntransients:self.nenddata, :]

        self.N, self.T, self.F, self.nx, self.ny = self.lp_data.shape
        self.force_dim = self.lp_force.shape[-1]

        self.statedim = self.lp_data.shape[2:]

        print("State Dims: ", self.statedim)
        print("Force Dim : ", self.force_dim)
        print("Params : ", self.params)
    
    def create_dataset(self, mode = "Both"):

        '''
        Creates non sequence dataset for state variables and divides into test, train and val dataset
        Requires
        --------
        lp_data: [num_traj, timesteps, statedim] state variables
        mode   : "Train" for only train dataset, "Test" for only test dataset, "Both" for both datset

        Returns
        -------
        Dataset : [num_traj, timesteps, statedim] Input , Output (both test and train)
        Dataloader: [num_traj*timesteps, statedim] 
        '''

        if mode == "Both" or mode == "Train":

            print('Total trajectories :', self.N)
            print('Total snapshots :', self.T)
            print('-------- Total samples :', self.T * self.N)

            train_size = int(self.train_size*self.T)

            self.train_data = self.lp_data[:,:train_size, ...]
            self.train_force = self.lp_force[:,:train_size, :]
            print("Train_Shape: ", self.train_data.shape)

            self.train_dataset    = ParametricDataset(self.train_data, self.train_force, self.params, self.seq_len, self.pred_horizon)
            self.train_dataloader = DataLoader(self.train_dataset, batch_size=self.batch_size, shuffle = True, num_workers = 0)
        
        # print("out of train")
        if mode == "Both" or mode == "Test":
            
            self.test_data = self.lp_data[:,train_size:, ...]
            self.test_force = self.lp_force[:,train_size:, :]
            
            print("Test_Shape: " , self.test_data.shape)
            self.test_dataset     = ParametricDataset(self.test_data, self.test_force, self.params, self.seq_len, self.pred_horizon)
            self.test_dataloader  = DataLoader(self.test_dataset, batch_size=self.batch_size, shuffle = False, num_workers = 0)


import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from time import time
import math
import numpy as np 

class Train_Methodology():

    def time_evolution(self, initial_x_n, initial_x_seq, initial_Phi_n, ph_size, param_seq):

        """
        Calculates multistep prediction from koopman and seqmodel while training
        Inputs
        ------
        initial_x_n (torch tensor): [bs obsdim + forcedim]
        initial_x_seq (torch tensor): [bs seq_len obsdim + forcedim]
        initial_Phi_n (torch tensor): [bs statedim]
        ph_size (int) : variable pred_horizon acccording to future data available
        param_seq (torch tensor) : [bs seq_len paramdim]

        Returns
        -------
        x_nn_hat_ph (torch_tensor): [bs pred_horizon obsdim + forcedim]
        Phi_nn_hat (torch_tensor): [bs pred_horizon statedim]
        """

        x_n   = initial_x_n 
        x_seq = initial_x_seq

        Phi_nn_hat_ph = initial_Phi_n.clone()[:,None,...] #[bs 1 statedim]
        x_nn_hat_ph = x_n.clone()[:,None,...]

        for t in range(ph_size):
            
            x_nn_hat = self.model.transformer(x_seq, param_seq) #[bs, num_obs + force_dim]
            Phi_nn_hat = self.model.autoencoder.recover(x_nn_hat[:, :self.num_obs], param_seq[:, -1])

            x_nn_hat_ph   = torch.cat((x_nn_hat_ph, x_nn_hat[:,None,...]), 1)
            Phi_nn_hat_ph = torch.cat((Phi_nn_hat_ph,Phi_nn_hat[:,None,...]), 1)

            x_seq = torch.cat((x_seq[:,1:,...],x_nn_hat[:,None,...]), 1)

        return x_nn_hat_ph[:,1:,:self.num_obs], x_nn_hat_ph[:,1:,self.num_obs:], Phi_nn_hat_ph[:,1:,...]

################################################################################################################################################

        
    def train_test_loss(self, mode = "Train", dataloader = None, epoch = 0):
        '''
        One Step Prediction method
        Requires: dataloader, model, optimizer
        '''
        # self.args = args

        if mode == "Train":
            dataloader = self.train_dataloader 
            self.model.train() 
        elif mode == "Test":
            dataloader = self.test_dataloader if dataloader != None else dataloader
            self.model.eval()
        else:
            print("mode can be Train or Test")
            return None

        num_batches = len(dataloader)
        total_loss, total_Autoencoder_Loss, total_TransEvo_Loss, total_StateEvo_Loss = 0,0,0,0

        for Phi_seq, Phi_nn_ph, force_seq, force_nn_ph, parameter in dataloader:

            Phi_seq = Phi_seq.to(self.device)          #[bs, seq_len, **statedim]
            Phi_nn_ph = Phi_nn_ph.to(self.device)      #[bs, pred_horizon, **statedim]
            force_seq = force_seq.to(self.device)      #[bs, seq_len, force_dim]
            force_nn_ph = force_nn_ph.to(self.device)  #[bs, pred_horizon, force_dim]

            if len(parameter.shape) > 1 : 
                parameter = parameter.to(self.device)  #[bs, param_dim]

            else : 
                parameter = parameter.to(self.device).unsqueeze(1)  #[bs, 1]

            ph_size = self.pred_horizon

            parameter = parameter.unsqueeze(1) #[bs, 1, param_dim]
            parameter_seq = parameter.repeat_interleave(self.seq_len, dim=1) #[bs, seq_len, param_dim]
            parameter_nn = parameter.repeat_interleave(ph_size, dim=1) #[bs, pred_horizon, param_dim]
            
            ####### flattening batchsize seqlen / batchsize pred_horizon ######
            Phi_seq   = torch.flatten(Phi_seq, start_dim = 0, end_dim = 1) #[bs*seqlen, statedim]
            Phi_nn_ph = torch.flatten(Phi_nn_ph, start_dim = 0, end_dim = 1) #[bs*ph_size, statedim]
            parameter_seq_flatten   = torch.flatten(parameter_seq, start_dim = 0, end_dim = 1) #[bs*seqlen, param_dim]
            parameter_nn_flatten   = torch.flatten(parameter_nn, start_dim = 0, end_dim = 1) #[bs*pred_horizon, param_dim]
            ###### obtain observables ######

            x_seq, Phi_seq_hat = self.model.autoencoder(Phi_seq, parameter_seq_flatten)
            x_nn_ph , Phi_nn_hat_ph_nolatentevol = self.model.autoencoder(Phi_nn_ph, parameter_nn_flatten)

            ###### reshaping tensors in desired form ######
            sd = self.statedim

            Phi_n_hat_ph = torch.cat((Phi_seq_hat, Phi_nn_hat_ph_nolatentevol), dim = 0)  #obtaining decoded state tensor
            Phi_n_ph = torch.cat((Phi_seq, Phi_nn_ph), dim = 0)
             
            x_nn_ph  = x_nn_ph.reshape(-1, ph_size, self.num_obs) #[bs ph_size obsdim]
            x_seq = x_seq.reshape(-1, self.seq_len, self.num_obs) #[bs seqlen obsdim]

            x_seq_force = torch.cat([x_seq, force_seq], dim = -1)  #[bs seqlen obsdim + forcedim]
            x_n   = torch.squeeze(x_seq_force[:,-1,:])

            Phi_seq = Phi_seq.reshape(-1, self.seq_len, *sd) #[bs seq_len statedim]
            Phi_nn_ph = Phi_nn_ph.reshape(-1, ph_size, *sd) #[bs pred_horizon statedim]
            Phi_n   = torch.squeeze(Phi_seq[:,-1,...]) 
            
            x_nn_hat_ph, force_nn_hat_ph, Phi_nn_hat_ph = self.time_evolution(x_n, x_seq_force, Phi_n, ph_size, parameter_seq)

            U_nn_hat = Phi_nn_hat_ph[:, :, 0, :, :]
            V_nn_hat = Phi_nn_hat_ph[:, :, 1, :, :]
            vort_nn_hat = Phi_nn_hat_ph[:, :, 2, :, :]
            U_nn = Phi_nn_ph[:, :, 0, :, :]
            V_nn = Phi_nn_ph[:, :, 1, :, :]
            vort_nn = Phi_nn_ph[:, :, 2, :, :]
            
            mseLoss = nn.MSELoss()

            U_loss =  mseLoss(U_nn_hat, U_nn)
            V_loss =  mseLoss(V_nn_hat, V_nn)
            vort_loss =  mseLoss(vort_nn_hat, vort_nn)

            energy = 0.5*(U_nn**2+V_nn**2)
            energy_hat = 0.5*(U_nn_hat**2+V_nn_hat**2)
            energy_t = torch.mean(energy, dim = (-2,-1))
            energy_t_hat = torch.mean(energy_hat, dim = (-2,-1))
            energy_loss = mseLoss(energy_t, energy_t_hat)

            Autoencoder_Loss = mseLoss(Phi_n_hat_ph, Phi_n_ph)
            StateEvo_Loss  = U_loss + V_loss + vort_loss + energy_loss
            latent_loss = mseLoss(x_nn_ph, x_nn_hat_ph) + mseLoss(force_nn_ph, force_nn_hat_ph)

            loss = latent_loss + Autoencoder_Loss + self.lambda_stateloss*StateEvo_Loss

            if mode == "Train":
                # self.optimizer.zero_grad()
                for p in self.model.parameters():

                    p.grad = None

                loss.backward()
                self.optimizer.step()


            total_loss += loss.item()
            total_TransEvo_Loss +=  latent_loss.item()
            total_Autoencoder_Loss += Autoencoder_Loss.item()
            total_StateEvo_Loss    += StateEvo_Loss.item()

        if mode == "Train" : 
            self.scheduler.step()

        avg_loss             = total_loss / num_batches
        avg_TransEvo_Loss     = total_TransEvo_Loss / num_batches
        avg_Autoencoder_Loss = total_Autoencoder_Loss / num_batches
        avg_StateEvo_Loss    = total_StateEvo_Loss / num_batches

        current_lr = self.optimizer.param_groups[0]['lr']

        Ldict = {'avg_loss': avg_loss, 'avg_TransEvo_Loss': avg_TransEvo_Loss,'avg_Autoencoder_Loss': avg_Autoencoder_Loss, 'avg_StateEvo_Loss': avg_StateEvo_Loss,  'learning_rate' : current_lr} 

        return Ldict
    
################################################################################################################################################
    
    def training_loop(self):
        '''
        Requires:
        model, optimizer, train_dataloader, val_dataloader, device
        '''
        print("Device: ", self.device)
        print("Untrained Test\n--------")

        test_Ldict = self.train_test_loss(mode = "Test", dataloader = self.test_dataloader)

        print(f"Test Loss: {test_Ldict['avg_loss']:<{6}}, Transfo Loss : {test_Ldict['avg_TransEvo_Loss']:<{6}}, Auto : {test_Ldict['avg_Autoencoder_Loss']:<{6}}, StateEvo : {test_Ldict['avg_StateEvo_Loss']:<{6}}")

        # min train loss
        self.min_train_loss = 1000 
        self.min_test_loss  = 1000
        
        print(f"################## Starting Training ###############")
         
        for ix_epoch in range(self.load_epoch, self.load_epoch + self.nepochs):

            #start time
            start_time = time()
            
            #CALCULATING LOSS
            
            train_Ldict = self.train_test_loss(mode = "Train", dataloader = None, epoch = ix_epoch)
            test_Ldict  = self.train_test_loss(mode = "Test", dataloader = self.test_dataloader, epoch = ix_epoch)
            
            #PRINTING AND SAVING DATA
            print(f"Epoch {ix_epoch} ")
            print(f"Train Loss: {train_Ldict['avg_loss']:<{6}}, Latent loss : {train_Ldict['avg_TransEvo_Loss']:<{6}}, Compression loss : {train_Ldict['avg_Autoencoder_Loss']:<{6}}, Determinsitic loss : {train_Ldict['avg_StateEvo_Loss']:<{6}},  Learning rate: {train_Ldict['learning_rate']}")
            print(f"Test Loss: {test_Ldict['avg_loss']:<{6}}, Latent loss : {test_Ldict['avg_TransEvo_Loss']:<{6}}, Compression loss : {test_Ldict['avg_Autoencoder_Loss']:<{6}}, Determinsitic loss : {test_Ldict['avg_StateEvo_Loss']:<{6}}")

            indentation = 0
            writeable_loss = {"epoch":str(ix_epoch).rjust(indentation),"Train_Loss":str(train_Ldict['avg_loss']).rjust(indentation), "Train_TransEvo_Loss":str(train_Ldict['avg_TransEvo_Loss']).rjust(indentation),\
                              "Train_Autoencoder_Loss":str(train_Ldict["avg_Autoencoder_Loss"]).rjust(indentation),\
                              "Train_StateEvo_Loss":str(train_Ldict["avg_StateEvo_Loss"]).rjust(indentation),\
                              "Test_Loss":str(test_Ldict['avg_loss']).rjust(indentation), "Test_TransEvo_Loss":str(test_Ldict['avg_TransEvo_Loss']).rjust(indentation),\
                              "Test_Autoencoder_Loss":str(test_Ldict["avg_Autoencoder_Loss"]).rjust(indentation), "Test_StateEvo_Loss":str(test_Ldict["avg_StateEvo_Loss"]).rjust(indentation)}
            
            self.log.writerow(writeable_loss)
            self.logf.flush()
            
            #saving Min Loss weights and optimizer state
            if self.min_test_loss > test_Ldict["avg_loss"]:
                self.min_test_loss = test_Ldict["avg_loss"]
                torch.save({
                    'epoch':ix_epoch,
                    'model_state_dict': self.model.state_dict(),
                    'optimizer_state_dict':self.optimizer.state_dict()
                    }, self.exp_dir+'/'+ self.exp_name+"/model_weights/min_test_loss")
            
            if self.min_train_loss > train_Ldict["avg_loss"]:
                self.min_train_loss = train_Ldict["avg_loss"]
                torch.save({
                    'epoch':ix_epoch,
                    'model_state_dict': self.model.state_dict(),
                    'optimizer_state_dict':self.optimizer.state_dict()
                    }, self.exp_dir+'/'+ self.exp_name+"/model_weights/min_train_loss")

            if (ix_epoch%self.nsave == 0):
                #saving weights and plotting loss

                try:
                    self.plot_learning_curves()
                except Exception as e:
                    print(f"An unexpected error occurred: {e}")

                torch.save({
                    'epoch':ix_epoch,
                    'model_state_dict': self.model.state_dict(),
                    }, self.exp_dir+'/'+ self.exp_name+"/model_weights/at_epoch{epoch}".format(epoch=ix_epoch))
                

            #ending time
            end_time = time()
            print("Epoch Time Taken: ", end_time - start_time)
        

        #saving final weights
        torch.save({
                    'epoch':ix_epoch,
                    'model_state_dict': self.model.state_dict(),
                    'optimizer_state_dict':self.optimizer.state_dict()
                    }, self.exp_dir+'/'+ self.exp_name+"/model_weights/at_epoch{epoch}".format(epoch=ix_epoch))
        
        self.logf.close()
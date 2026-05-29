import torch
import torch.nn as nn
import torch.nn.functional as F


class AddCoordinates(nn.Module):
    """
    Appends normalized X and Y coordinate channels to the input tensor.
    This gives the CNN absolute spatial awareness (CoordConv).
    """
    def forward(self, x):
        batch_size, _, h, w = x.size()
        
        # Create coordinate grids ranging from -1 to 1
        x_coords = torch.linspace(-1, 1, w, device=x.device).view(1, 1, 1, w).expand(batch_size, 1, h, w)
        y_coords = torch.linspace(-1, 1, h, device=x.device).view(1, 1, h, 1).expand(batch_size, 1, h, w)
        
        # Concatenate original channels with X and Y channels
        return torch.cat([x, x_coords, y_coords], dim=1)


class Autoencoder(nn.Module):

    def __init__(self, args, model_eval = False):
        super(Autoencoder, self).__init__()
        
        self.args = args
        print(f"AE_Model: CNN network, {self.args['num_obs']} observables")
    
        if not model_eval:
            self.input_size  = self.args["statedim"]
            self.latent_dim = self.args["num_obs"]
            self.param_dim = self.args['param_dim']

        # Helper layer to inject coordinates
        self.coord_adder = AddCoordinates()

        # --- Conv Encoder ---
        self.encoder = nn.Sequential(
            # input_size[0] + 2 channels to fit the appended X and Y coordinate layers
            nn.Conv2d(self.input_size[0] + 2, 8, 3, stride=2, padding=1),   # 64 x 64 -> 32 x 32
            nn.SiLU(),          

            nn.Conv2d(8, 16, 3, stride=2, padding=1),   # 32 x 32 -> 16 x 16
            nn.SiLU(),

            nn.Conv2d(16, 32, 3, stride=2, padding=1), # 16 x 16 -> 8 x 8      
            nn.SiLU(),

            nn.Conv2d(32, 64, 3, stride=2, padding=1), # 8 x 8 -> 4 x 4
            nn.SiLU(),

            nn.Conv2d(64, 64, 3, stride=2, padding=1), # 4 x 4 -> 2 x 2
        )
    
        self.flatten_dim = 64 * 2 * 2

        self.fc_enc = nn.Sequential(
            nn.Linear(self.flatten_dim + self.param_dim, 64),
            nn.SiLU(),
            nn.Linear(64, 16),
            nn.SiLU(),
            nn.Linear(16, self.latent_dim)
        )

        self.fc_dec = nn.Sequential(
            nn.Linear(self.latent_dim + self.param_dim, 16),
            nn.SiLU(),
            nn.Linear(16, 64),
            nn.SiLU(),
            nn.Linear(64, self.flatten_dim),
            nn.SiLU()
        )

        # --- Conv Decoder ---
        self.decoder = nn.Sequential(

            # Block 1: 64 -> 64, 2x2 -> 4x4
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
            nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1),
            nn.SiLU(),

            # Block 2: 64 -> 32, 4x4 -> 8x8
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
            nn.Conv2d(64, 32, kernel_size=3, stride=1, padding=1),
            nn.SiLU(),

            # Block 3: 32 -> 16, 8x8 -> 16x16
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
            nn.Conv2d(32, 16, kernel_size=3, stride=1, padding=1),
            nn.SiLU(),

            # Block 4: 16 -> 8, 16x16 -> 32x32
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
            nn.Conv2d(16, 8, kernel_size=3, stride=1, padding=1),
            nn.SiLU(),

            # Block 5: 8 -> 3, 32x32 -> 64x64
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
            nn.Conv2d(8, self.input_size[0], kernel_size=3, stride=1, padding=1)
        )

    def encode(self, x, param):
        """
        param [bs, param_dim]
        """
        # Inject coordinates right before feeding the tensor into the encoder
        x_coord = self.coord_adder(x)
        h = self.encoder(x_coord)
        
        h = h.view(-1, self.flatten_dim) #[bs, 1024]
        h_param = torch.cat([h, param], dim = -1)
        z = self.fc_enc(h_param)
        return z

    def recover(self, z, param):
        """
        param [bs, param_dim]
        z [bs, latent_dim]
        """
        h_param = torch.cat([z, param], dim = -1)
        h = self.fc_dec(h_param)
        h = h.view(-1, 64, 2, 2)
        return self.decoder(h)

    def forward(self, x, param):
        z = self.encode(x, param)
        x_recon = self.recover(z, param)
        return z, x_recon

        # import torch
# import torch.nn as nn
# import torch.nn.functional as F


# class Autoencoder(nn.Module):

#     def __init__(self, args, model_eval = False):
#         super(Autoencoder, self).__init__()
        
#         self.args = args
#         print(f"AE_Model: CNN network, {self.args['num_obs']} observables")
    
 
#         if not model_eval:

#             self.input_size  = self.args["statedim"]
#             self.latent_dim = self.args["num_obs"]
#             self.param_dim = self.args['param_dim']


#         # --- Conv Encoder ---
#         self.encoder = nn.Sequential(

#             nn.Conv2d(self.input_size[0], 8, 3, stride=2, padding=1),   # 64 x 64 -> 32 x 32
#             nn.ReLU(),          

#             nn.Conv2d(8, 16, 3, stride=2, padding=1),   # 32 x 32 -> 16 x 16
#             nn.ReLU(),

#             nn.Conv2d(16, 32, 3, stride=2, padding=1), # 16 x 16 -> 8 x 8      
#             nn.ReLU(),

#             nn.Conv2d(32, 64, 3, stride=2, padding=1), # 8 x 8 -> 4 x 4

#         )
    
#         self.flatten_dim = 64 * 4 * 4

#         self.fc_enc = nn.Sequential(
#             nn.Linear(self.flatten_dim + self.param_dim, 256),
#             nn.ReLU(),
#             nn.Linear(256, 64),
#             nn.ReLU(),
#             nn.Linear(64, self.latent_dim)
#         )

#         self.fc_dec = nn.Sequential(
#             nn.Linear(self.latent_dim + self.param_dim, 64),
#             nn.ReLU(),
#             nn.Linear(64, 256),
#             nn.ReLU(),
#             nn.Linear(256, self.flatten_dim),
#         )

#         # --- Conv Decoder ---
#         self.decoder = nn.Sequential(

#             # Block 1: 64 -> 32, 4x4 -> 8x8
#             nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
#             nn.Conv2d(64, 32, kernel_size=3, stride=1, padding=1),
#             nn.ReLU(),

#             # Block 2: 32 -> 16, 8x8 -> 16x16
#             nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
#             nn.Conv2d(32, 16, kernel_size=3, stride=1, padding=1),
#             nn.ReLU(),

#             # Block 3: 16 -> 8, 16x16 -> 32x32
#             nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
#             nn.Conv2d(16, 8, kernel_size=3, stride=1, padding=1),
#             nn.ReLU(),

#             # Block 4: 8 -> 3, 32x32 -> 64x64
#             nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
#             nn.Conv2d(8, self.input_size[0], kernel_size=3, stride=1, padding=1)

#         )

#     def encode(self, x, param):
#         """
#         param [bs, param_dim]
#         """
#         h = self.encoder(x)
#         h = h.view(-1, self.flatten_dim) #[bs, 1024]
#         h_param = torch.cat([h, param], dim = -1)
#         z = self.fc_enc(h_param)
#         return z

#     def recover(self, z, param):
#         """
#         param [bs, param_dim]
#         z [bs, latent_dim]
#         """
#         h_param = torch.cat([z, param], dim = -1)
#         h = self.fc_dec(h_param)
#         h = h.view(-1, 64, 4, 4)
#         return self.decoder(h)

#     def forward(self, x, param):
#         z = self.encode(x, param)
#         x_recon = self.recover(z, param)
#         return z, x_recon


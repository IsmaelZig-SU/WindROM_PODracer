import os
import glob
import re
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd


#run first : scp -r zigisma@dardel.pdc.kth.se:/cfs/klemming/projects/supr/kthmech/ycl/share_VAWT/parametric_uRANS "ROOT_FOLDER\"

SOURCE_DIR = "ROOT_FOLDER/parametric_uRANS/"
DEST_DIR = "Data"
os.makedirs(DEST_DIR, exist_ok=True)

def collect_data(num_files=100, folder_name=''):

    path = os.path.join(SOURCE_DIR, folder_name)
    files = sorted(glob.glob(os.path.join(path, "*.npz")))[:num_files]

    file_pattern = os.path.join(path, "*.dat")
    force_file = sorted(glob.glob(file_pattern))[0]
    print(force_file, path)

    columns_to_keep = ["Ctot", "Cl", "Cd", "Cm"]

    df = pd.read_csv(force_file, sep=r"\s+")
    print(df.keys())
    df_processed = df.iloc[::10][columns_to_keep]
    force_array = df_processed.to_numpy() #[2000, force_dim]

    mean_force = np.mean(force_array, axis = 0, keepdims = True)
    std_force = np.std(force_array, axis = 0, keepdims = True)

    force_array = (force_array - mean_force) / (std_force + 1e-7)
    force_data = force_array[np.newaxis, :, :] #[1, T, force_dim]
    
    if not files:
        print(f"No files found in {path}")
        return None, None, None
        
    print(f"Found {len(files)} files. Starting collection...")
    
    # Extract parameter from folder name
    pattern = r"ld(\d+)"
    match = re.search(pattern, folder_name)
    if match:
        params = float(match.group(1))
    else:
        params = 0.0

    # Open first file to get dimensions using np.load
    with np.load(files[0]) as f:
        print("Keys available in the file:", list(f.keys()))
        nx, ny = f['u'].shape[0], f['u'].shape[1]
    
    # Final Shape: [Batch=1, Time=num_files, Fields=3, Nx=nx, Ny=ny]
    big_data = np.zeros((1, len(files), 3, nx, ny), dtype=np.float32)

    for i, file_path in enumerate(files):
        if i % 10 == 0: 
            print(f"Loading {i}/{len(files)}...")
        
        with np.load(file_path) as f:
            # Removed the 3D slicing [:,:,:] assuming data is natively 2D
            big_data[0, i, 0, :, :] = f['u'].astype(np.float32)
            big_data[0, i, 1, :, :] = f['v'].astype(np.float32)
            big_data[0, i, 2, :, :] = f['vort'].astype(np.float32)

    # # Rotate spatial axes (Nx and Ny are axes 3 and 4)
    # big_data = np.rot90(big_data, k=2, axes=(3, 4))

    # Z-score normalization along batch, time, and spatial dimensions
    mean = np.mean(big_data, axis=(0, 1, 3, 4), keepdims=True)
    std = np.std(big_data, axis=(0, 1, 3, 4), keepdims=True)
    big_data = (big_data - mean) / std 
    
    # Save scaling parameters as a structured array or dictionary
    scaling_parameters = np.array([{'mean': mean, 'std': std, 'mean force' : mean_force, 'std force' : std_force}])

    print(f"Data shape: {big_data.shape}, Param value: {params}")

    # Plotting
    w_max = np.max(big_data[:, :, 2])
    index = min(20, big_data.shape[1] - 1) # Guard against low file counts
    plot_extent = [-1, 2, -1, 1]
    fig, axes = plt.subplots(3, 1, figsize=(8, 8))

    im0 = axes[0].imshow(big_data[0, index, 0, ...], cmap='seismic', interpolation='bilinear', extent=plot_extent, origin='lower')
    fig.colorbar(im0, ax=axes[0])
    axes[0].set_title("U-velocity")

    im1 = axes[1].imshow(big_data[0, index, 1, ...], cmap='seismic', interpolation='bilinear', extent=plot_extent, origin='lower')
    fig.colorbar(im1, ax=axes[1])
    axes[1].set_title("V-velocity")

    im2 = axes[2].imshow(big_data[0, index, 2, ...], cmap='seismic', interpolation='bilinear', extent=plot_extent, origin='lower', vmin=-0.05*w_max, vmax=0.05*w_max)
    fig.colorbar(im2, ax=axes[2])
    axes[2].set_title("Vorticity")

    plt.tight_layout()
    # Fixed the missing 'p' variable bug by removing it or replacing it
    plt.savefig(f"data_viz_ld{params}.png", dpi=300, bbox_inches='tight')
    plt.close()

    return big_data, force_data, scaling_parameters[np.newaxis, :], params


folders = ['ld12', 'ld15', 'ld30', 'ld45', 'ld60']

if __name__ == "__main__":

    folder_path = 'D:/VAWT'
    all_fields = []
    all_forces = []
    all_params = []
    all_scales = []

    for folder in folders: 
        f_data, f_force, f_scales, f_params = collect_data(2000, folder_name=folder)
        
        if f_data is not None:
            all_fields.append(f_data)
            all_forces.append(f_force)    
            all_params.append(f_params) 
            all_scales.append(f_scales)

    # Combine data from all folders along the Batch dimension (axis=0)
    final_fields = np.concatenate(all_fields, axis=0)
    final_forces = np.concatenate(all_forces, axis=0)
    final_scales = np.concatenate(all_scales, axis=0)
    final_params = all_params/ np.max(all_params)
    
    print("Final Dataset Matrices Shapes:")
    print("Fields:", final_fields.shape)
    print("Forces:", final_forces.shape)
    print("Params:", final_params.shape)
    print("Scales:", final_scales.shape)
    
    # Save as a comprehensive .npz file (cleaner than np.save with a dict)
    np.savez(os.path.join(DEST_DIR, "vawt_dataset_uvw_param_force.npz"), 
             fields=final_fields, 
             forces = final_forces,
             params=final_params, 
             scales=final_scales)

    print(final_params)
    print("Dataset saved successfully!")
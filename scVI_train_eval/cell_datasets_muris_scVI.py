import numpy as np
from torch.utils.data import DataLoader, Dataset
import scvi

import scanpy as sc
import torch
import sys
from sklearn.preprocessing import LabelEncoder

def stabilize(expression_matrix):
    ''' Use Anscombes approximation to variance stabilize Negative Binomial data
    See https://f1000research.com/posters/4-1041 for motivation.
    Assumes columns are samples, and rows are genes
    '''
    from scipy import optimize
    phi_hat, _ = optimize.curve_fit(lambda mu, phi: mu + phi * mu ** 2, expression_matrix.mean(1), expression_matrix.var(1))

    return np.log(expression_matrix + 1. / (2 * phi_hat[0]))

def load_data(
    *,
    scvi_model_dir,
    batch_size,
    deterministic=False,
    hidden_dim=128,
    device=0,
):
    """
    Load a trained scVI model and create an infinite
    generator over (cells, kwargs) pars

    :param scvi_model_dir: saved scVI model and AnnData directory.
    :param batch_size: the batch size of each returned pair.
    :param deterministic: if True, yield results in a deterministic order.
    :param hidden_dim: the dimensions of latent space. If use pretrained weight, set 128
    :param device: CUDA device used to encode cells
    """
    if not scvi_model_dir:
        raise ValueError("unspecified scVI model directory")
    
    use_gpu = torch.cuda.is_available()
    scvi_model = scvi.model.SCVI.load(scvi_model_dir, accelerator="gpu" if use_gpu else "cpu", device= device if use_gpu else "auto")

    adata = scvi_model.adata

    # if generate ood data, left this as the ood data
    # selected_cells = (adata.obs['organ'] != 'mammary') | (adata.obs['celltype'] != 'B cell')  
    # adata = adata[selected_cells, :]  

    labels = adata.obs["celltype"].values
    label_encoder = LabelEncoder()
    label_encoder.fit(labels)
    classes = label_encoder.transform(labels)

    cell_data = scvi_model.get_latent_representation(batch_size=batch_size)
    cell_data = np.asarray(cell_data, dtype=np.float32)

    del scvi_model
    del adata
    if use_gpu:
        torch.cuda.empty_cache()
    
    dataset = CellDataset(
        cell_data,
        classes
    )
    if deterministic:
        loader = DataLoader(
            dataset, batch_size=batch_size, shuffle=False, num_workers=1, drop_last=True
        )
    else:
        loader = DataLoader(
            dataset, batch_size=batch_size, shuffle=True, num_workers=1, drop_last=True
        )
    while True:
        yield from loader


class CellDataset(Dataset):
    def __init__(
        self,
        cell_data,
        class_name
    ):
        super().__init__()
        self.data = cell_data
        self.class_name = class_name

    def __len__(self):
        return self.data.shape[0]

    def __getitem__(self, idx):
        arr = self.data[idx]
        out_dict = {}
        if self.class_name is not None:
            out_dict["y"] = np.array(self.class_name[idx], dtype=np.int64)
        return arr, out_dict

import torch
import torch.nn as nn
import torch.nn.functional as F
from BACPI.code.utils import *
import os
from BACPI.code.data_prepare import *
from BACPI.code.data_process import *
import argparse
import pickle
import numpy as np
import pandas as pd

args = argparse.ArgumentParser(description='Argparse for compound-protein interactions prediction')
args.add_argument('-task', type=str, default='interaction', help='affinity/interaction')
args.add_argument('-dataset', type=str, default='human', help='choose a dataset')
args.add_argument('-mode', type=str, default='gpu', help='gpu/cpu')
args.add_argument('-cuda', type=str, default='0', help='visible cuda devices')
args.add_argument('-verbose', type=int, default=1, help='0: do not output log in stdout, 1: output log')

# Hyper-parameter
args.add_argument('-lr', type=float, default=0.0005, help='init learning rate')
args.add_argument('-step_size', type=int, default=10, help='step size of lr_scheduler')
args.add_argument('-gamma', type=float, default=0.5, help='lr weight decay rate')
args.add_argument('-batch_size', type=int, default=16, help='batch size')
args.add_argument('-num_epochs', type=int, default=20, help='number of epochs')

# graph attention layer
args.add_argument('-gat_dim', type=int, default=50, help='dimension of node feature in graph attention layer')
args.add_argument('-num_head', type=int, default=3, help='number of graph attention layer head')
args.add_argument('-dropout', type=float, default=0.1)
args.add_argument('-alpha', type=float, default=0.1, help='LeakyReLU alpha')

args.add_argument('-comp_dim', type=int, default=80, help='dimension of compound atoms feature')
args.add_argument('-prot_dim', type=int, default=80, help='dimension of protein amino feature')
args.add_argument('-latent_dim', type=int, default=80, help='dimension of compound and protein feature')

args.add_argument('-window', type=int, default=5, help='window size of cnn model')
args.add_argument('-layer_cnn', type=int, default=3, help='number of layer in cnn model')
args.add_argument('-layer_out', type=int, default=3, help='number of output layer in prediction model')

params, _ = args.parse_known_args()

radius = 2
ngram = 3
input_path = './input/ncaa_smiles_cleaned'
output_path = './output/'


def extract_input_data(input_path, output_path, radius, ngram):
    """Extract and process molecular data from CSV"""
    data = pd.read_csv(input_path + '.csv', header=None)
    compounds, adjacencies, fps = [], [], []
    
    print(f"Processing {len(data)} molecules...")
    
    for index in range(len(data)):
        # FIX: Get the first column value (SMILES string) instead of entire row
        smiles = data.iloc[index, 0]  # Get value from column 0
        
        # Skip if SMILES is NaN or empty
        if pd.isna(smiles) or smiles == '':
            print(f"Warning: Skipping empty SMILES at index {index}")
            continue
        
        try:
            mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
            
            if mol is None:
                print(f"Warning: Invalid SMILES at index {index}: {smiles}")
                continue
            
            atoms = create_atoms(mol)
            i_jbond_dict = create_ijbonddict(mol)

            # Call atom_features WITHOUT the dump_dictionary call inside
            compounds.append(atom_features(atoms, i_jbond_dict, radius))
            adjacencies.append(create_adjacency(mol))
            fps.append(get_fingerprints(mol))
            
        except Exception as e:
            print(f"Error processing molecule at index {index}: {e}")
            continue
    
    print(f"Successfully processed {len(compounds)} molecules")
    
    # Save processed data as object arrays (molecules have different sizes)
    os.makedirs(output_path, exist_ok=True)
    np.save(os.path.join(output_path, 'compounds'), np.array(compounds, dtype=object))
    np.save(os.path.join(output_path, 'adjacencies'), np.array(adjacencies, dtype=object))
    np.save(os.path.join(output_path, 'fingerprint'), np.array(fps, dtype=object))
    
    print(f"Saved data to {output_path}")


class GATLayer(nn.Module):

    def __init__(self, in_features, out_features, dropout=0.5, alpha=0.2, concat=True):
        super(GATLayer, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.dropout = dropout
        self.alpha = alpha
        self.concat = concat

        self.W = nn.Parameter(torch.empty(size=(in_features, out_features)))
        nn.init.xavier_uniform_(self.W.data, gain=1.414)
        self.a = nn.Parameter(torch.empty(size=(2 * out_features, 1)))
        nn.init.xavier_uniform_(self.a.data, gain=1.414)

    def forward(self, h, adj):
        Wh = torch.matmul(h, self.W)
        a_input = self._prepare_attentional_mechanism_input(Wh)
        e = F.leaky_relu(torch.matmul(a_input, self.a).squeeze(3), self.alpha)

        zero_vec = -9e15 * torch.ones_like(e)
        attention = torch.where(adj > 0, e, zero_vec)
        attention = F.softmax(attention, dim=2)
        h_prime = torch.bmm(attention, Wh)

        return F.elu(h_prime) if self.concat else h_prime

    def _prepare_attentional_mechanism_input(self, Wh):
        b = Wh.size()[0]
        N = Wh.size()[1]

        Wh_repeated_in_chunks = Wh.repeat_interleave(N, dim=1)
        Wh_repeated_alternating = Wh.repeat_interleave(N, dim=0).view(b, N*N, self.out_features)
        all_combinations_matrix = torch.cat([Wh_repeated_in_chunks, Wh_repeated_alternating], dim=2)

        # FIX: Changed 'N8' to 'N' (typo in original)
        return all_combinations_matrix.view(b, N, N, 2 * self.out_features)


class SimpleAttentionPooling(nn.Module):
    """Simple attention pooling for molecules"""
    def __init__(self, atom_dim):
        super(SimpleAttentionPooling, self).__init__()
        self.attention = nn.Linear(atom_dim, 1)
    
    def forward(self, atoms_vector, atoms_mask):
        attention_scores = self.attention(atoms_vector).squeeze(-1)
        attention_scores = attention_scores.masked_fill(atoms_mask == 0, -1e9)
        attention_weights = F.softmax(attention_scores, dim=1)
        molecule_vector = torch.sum(atoms_vector * attention_weights.unsqueeze(-1), dim=1)
        return molecule_vector, attention_weights


class MoleculeEmbeddingWithAttention(nn.Module):
    """
    Complete model that generates molecule embeddings using attention pooling
    """
    def __init__(self, atom_dim, pooling_type='simple', **kwargs):
        super(MoleculeEmbeddingWithAttention, self).__init__()

        comp_dim, prot_dim, gat_dim, num_head, dropout, alpha = \
            params.comp_dim, params.prot_dim, params.gat_dim, params.num_head, \
            params.dropout, params.alpha
        
        latent_dim = params.latent_dim

        self.dropout = dropout
        self.alpha = alpha
        
        # Process data and create atom_dict
        print("Extracting input data...")
        extract_input_data(input_path, output_path, radius=radius, ngram=ngram)
        
        # Save atom_dict after processing (it's populated during extract_input_data)
        print("Saving atom_dict...")
        dump_dictionary(fingerprint_dict, './atom_dict')  # This is actually fingerprint_dict
        
        # Load atom_dict
        print("Loading atom_dict...")
        atom_dict_loaded = pickle.load(open('./atom_dict', 'rb'))
        n_atom = len(atom_dict_loaded)
        print(f"Loaded atom_dict with {n_atom} unique atom types")
        
        # Initialize embedding layer
        self.embedding_layer_atom = nn.Embedding(n_atom + 1, comp_dim)
        
        # GAT layers
        self.gat_layers = [GATLayer(comp_dim, gat_dim, dropout=dropout, alpha=alpha, concat=True) 
                          for _ in range(num_head)]
        for i, layer in enumerate(self.gat_layers):
            self.add_module('gat_layer_{}'.format(i), layer)
        
        self.gat_out = GATLayer(gat_dim * num_head, comp_dim, dropout=dropout, alpha=alpha, concat=False)
        self.W_comp = nn.Linear(comp_dim, latent_dim)
        
        # Pooling layer
        if pooling_type == 'simple':
            self.pooling = SimpleAttentionPooling(latent_dim)  # Use latent_dim after W_comp
        else:
            raise ValueError(f"Unknown pooling type: {pooling_type}")

    def comp_gat(self, atoms, atoms_mask, adj):
        """GAT forward pass"""
        atoms_vector = self.embedding_layer_atom(atoms)
        atoms_multi_head = torch.cat([gat(atoms_vector, adj) for gat in self.gat_layers], dim=2)
        atoms_vector = F.elu(self.gat_out(atoms_multi_head, adj))
        atoms_vector = F.leaky_relu(self.W_comp(atoms_vector), self.alpha)
        return atoms_vector
        
    def forward(self, atoms, atoms_mask, adjacency, fps=None):
        """
        Forward pass
        
        Args:
            atoms: (batch, N_atoms) - atom type indices
            atoms_mask: (batch, N_atoms) - mask
            adjacency: (batch, N_atoms, N_atoms) - adjacency matrix
            fps: (batch, fp_dim) - optional molecular fingerprints
        
        Returns:
            molecule_embedding: (batch, latent_dim)
            attention_weights: (batch, N_atoms)
        """
        # Get atom-level embeddings from GAT
        atoms_vector = self.comp_gat(atoms, atoms_mask, adjacency)
        
        # Pool with attention
        molecule_embedding, attention_weights = self.pooling(atoms_vector, atoms_mask)
        
        return molecule_embedding, attention_weights
    
    def combine_with_fourier(self, molecule_embedding, fourier_features):
        """
        Combine molecule embedding with Fourier-transformed protein features
        
        Args:
            molecule_embedding: (batch, latent_dim)
            fourier_features: (batch, fourier_dim)
        
        Returns:
            combined_features: (batch, latent_dim + fourier_dim)
        """
        return torch.cat([molecule_embedding, fourier_features], dim=1)


if __name__ == '__main__':
    
    print(params)
    task = params.task
    dataset = params.dataset

    if params.mode == 'gpu':
        os.environ["CUDA_VISIBLE_DEVICES"] = params.cuda
        if torch.cuda.is_available():
            device = torch.device('cuda')
        else:
            print("cuda is not available!!!")
            device = torch.device('cpu')
    else:
        device = torch.device('cpu')
    print('The code run on the', device)
    
    # Create model
    print("\nInitializing model...")
    model = MoleculeEmbeddingWithAttention(
        atom_dim=params.latent_dim,  # Use latent_dim as output dimension
        pooling_type='simple'
    )
    model.to(device)
    
    print("\nModel initialized successfully!")
    print(f"Model has {sum(p.numel() for p in model.parameters())} parameters")
    
    # Example usage with dummy data (replace with your actual data loading)
    print("\nTo use the model:")
    print("1. Load your processed data (compounds, adjacencies, etc.)")
    print("2. Create batches using batch2tensor()")
    print("3. Get molecule embeddings: molecule_emb, attn_weights = model(atoms, atoms_mask, adjacency)")
    print("4. Combine with Fourier features: combined = model.combine_with_fourier(molecule_emb, fourier_features)")
    print("5. Feed to PLS-DA for classification")

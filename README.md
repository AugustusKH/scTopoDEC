# scTopoDEC 

**Topological deep embedded clustering for single-cell RNA-seq data by persistent homology.**

## Background

Clustering remains a challenging task in scRNA-seq analysis despite the development of numerous computational methods. Here, we introduce **scTopoDEC (single-cell topological deep embedded clustering)**, a deep learning-based clustering method that incorporates **persistent homology** to improve clustering performance by preserving topological information in single-cell data. 

<p align="center">
  <img src="figures/scTopoDEC_architecture.png" width="600" title="Analysis Workflow">
</p>

Persistent homology is a computational method for analysing the topological structure of point-cloud data by identifying topological features that persist across multiple spatial scales. This makes it particularly useful for detecting meaningful topological structures in noisy biological data. scTopoDEC incorporates persistent homology into the clustering process to capture topological features of the data and thereby improve clustering performance.

## Installation

scTopoDEC can be installed directly from GitHub along with its required dependencies using the following commands:

```bash
pip install git+https://github.com/AugustusKH/scTopoDEC.git
pip install gudhi pot eagerpy scikit-misc igraph leidenalg scib
```

## Quick start

scTopoDEC provides two execution options: a command-line interface (CLI) and a Jupyter Notebook. The model requires an `.h5ad` file as input. As scTopoDEC is specifically designed for cell clustering, it processes the input `.h5ad` file, performs clustering, and writes the predicted cluster labels back to the same adata object as the output.

Because the underlying architecture uses a Zero-Inflated Negative Binomial (ZINB) loss, scTopoDEC requires raw, uncorrected integer count matrices. Users should ensure that the raw count matrix is stored in `adata.X`, `adata.raw.X`, or `adata.layers['counts']`. 

scTopoDEC includes built-in batch covariate adjustment via the `batch_key` parameter. When a batch key is provided, the model utilises a conditional autoencoder architecture to account for technical variation internally. Although scTopoDEC is relatively robust to batch effects, we do not recommend applying the model to datasets with severe batch effects. 

scTopoDEC uses the GUDHI package to compute the topological loss. The model does not require a GPU and can therefore be run on a standard CPU.

### Command line

We run the command line for scTopoDEC as follows:

```bash
scTopoDEC input_file.h5ad \
  --n_clusters 0 \
  --loss_weights "(1.0, 10.0, 0.1, 1.0)" \
  --output output_file.h5ad
```
In the CLI, the model can saves the predicted cluster labels and results to a separate output file via `--output` function, leaving original input files completely unmodified.

If the exact number of clusters is unknown, set `--n_clusters` to 0. The model will then automatically estimate the optimal number of clusters via a single Leiden run. For highly complex datasets, users are encouraged to manually tune the `--resolution` parameter or explicitly define `--n_clusters` based on prior biological knowledge. The remaining parameters can be configured manually as described below; however, we recommend using the default settings.

| Parameter | Type | Default | Description |
|---|---|---|---|
| `--hidden_size` | `str` | `"(256, 32, 256)"` | Network architecture as a tuple string |
| `--loss_weights` | `str` | `"(1.0, 10.0, 0.1, 1.0)"` | Loss weights `(ZINB, Cluster, SoftK, Topo)` as a tuple string |
| `--n_clusters` | `int` | `0` | Number of clusters, if set to 0, will automatically determine optimal number of clusters |
| `--n_top_genes` | `int` | `2000` | Number of highly variable genes used in model training |
| `--batch_key` | `str` | `None` | `adata.obs` key for batch labels |
| `--noise_sd` | `float` | `0.4` | Standard deviation of Gaussian noise added to input |
| `--hidden_dropout` | `float` | `0.05` | Dropout rate applied to hidden layers (0.0 to 1.0) |
| `--pretrain_epochs` | `int` | `800` | Autoencoder pre-training epochs |
| `--epochs` | `int` | `500` | Max training epochs |
| `--pretrain_lr` | `float` | `1e-3` | Pre-training learning rate |
| `--lr` | `float` | `1e-4` | Learning rate |
| `--update_interval` | `int` | `5` | Epochs between target distribution updates |
| `--tol` | `float` | `1e-3` | Convergence threshold |
| `--maximum_edge_length` | `float` | `1.0` | Filtration cutoff when running persistent homology |
| `--topo_size` | `int` | `256` | Number of cells sampled for topological loss calculation |
| `--order` | `float` | `1.0` | Wasserstein exponent q for diagram distance |
| `--k` | `int` | `100` | Nearest neighbors for graph construction |

### Jupyter notebook

For the Jupyter Notebook interface, import the scTopoDEC package before running the analysis, as shown below:

```python
import scTopoDEC as stc
```

After that, we can run the model based on `adata` files as follows:

```python
stc.scTopoDEC(adata, n_clusters=0, loss_weights=(1.0, 10.0, 0.1, 1.0))
```

After the model has finished running, the scTopoDEC-derived cluster labels are stored in the same `adata` object. The clustering results can be accessed via `adata.obs['stc_cluster']`, while the latent representations learned by the model are available in `adata.obsm['X_stc']`.

We can manually set the parameters similar to the command line running as below:

| Parameter | Type | Default | Description |
|---|---|---|---|
| `hidden_size` | `tuple` or `list` | `(256, 32, 256)` | Network architecture as a tuple string |
| `loss_weights` | `tuple` or `list` | `(1.0, 10.0, 0.1, 1.0)` | Loss weights `(ZINB, Cluster, SoftK, Topo)` as a tuple string |
| `n_clusters` | `int` or `str` | `0` | Number of clusters, if set to 0, will automatically determine optimal number of clusters |
| `n_top_genes` | `int` | `2000` | Number of highly variable genes used in model training |
| `batch_key` | `str` | `None` | `adata.obs` key for batch labels |
| `noise_sd` | `float` | `0.4` | Standard deviation of Gaussian noise added to input |
| `hidden_dropout` | `float` | `0.05` | Dropout rate applied to hidden layers (0.0 to 1.0) |
| `pretrain_epochs` | `int` | `800` | Autoencoder pretraining epochs |
| `epochs` | `int` | `500` | Max training epochs |
| `pretrain_lr` | `float` | `1e-3` | Pretraining learning rate |
| `lr` | `float` | `1e-4` | Learning rate |
| `update_interval` | `int` | `5` | Epochs between target distribution updates |
| `tol` | `float` | `1e-3` | Convergence threshold |
| `maximum_edge_length` | `float` | `1.0` | Filtration cutoff when running persistent homology |
| `topo_size` | `int` | `256` | Number of cells sampled for topological loss calculation |
| `order` | `float` | `1.0` | Wasserstein exponent q for diagram distance |
| `k` | `int` | `100` | Nearest neighbors for graph construction |
| `verbose` | `bool` | `False` | Outputs detailed training progress and model summaries |

## Running scTopoDEC on large datasets

To handle large datasets, generally those containing more than 10,000 cells, scTopoDEC transfers the weights learned during denoising pre-training to a subsampled set of cells for clustering optimisation and topological training. The resulting trained model is then used to predict cluster assignments for the remaining cells.

To run scTopoDEC on large datasets, import the large-scale model module as shown below:

```python
from scTopoDEC.api_utils import run_scTopoDEC_large_data
```

Next, we will run the model on the large dataset. Before that, we will define standard parameters for scTopoDEC running as the dictionary data structure below:

```python
stc_settings = {'n_clusters': 0, 'loss_weights': (1.0, 10.0, 0.1, 1.0)}
```

The model can run as follows:

```python
large_adata, _ = run_scTopoDEC_large_data(large_adata, sampling_cells=2000, **stc_settings)
```

We can set the number of sampling cells from the option `sampling_cells`. We also can perform resampling by changing the number of sampling without denoising again as the model just save the pre-trained weights. We can run just only for the clustering and topological training as:

```python
large_adata, _ = run_scTopoDEC_large_data(large_adata, sampling_cells=5000, 
                                          initial_pretrain_weights='global_pretrain_weights.weights.h5', 
                                          **stc_settings)
```

For the number of subsampled cells, we recommend sampling at least 10–20% of the total number of cells. Datasets larger than `sampling_threshold` (default 10,000 cells) are automatically subsampled to `sampling_cells` for the clustering and topological stages; smaller datasets are used in full, and `sampling_cells` has no effect. Because we recommend subsampling 10–20% of cells, raise `sampling_cells` above its 2,000 default for datasets beyond roughly 20,000 cells. All sampling parameters are listed below:

| Parameter | Type | Default | Description |
|---|---|---|---|
| `sampling_threshold` | `int` | `10000` | Sampling is done based on this threshold |
| `sampling_cells` | `int` | `2000` | Number of cells to subsample for clustering and topological training |
| `initial_pretrain_weights` | `str` or `None` | `None` | Path to pre-trained weights |
| `leiden_subsampling` | `bool` | `False` | Performs stratified subsampling using Leiden clusters to ensure diverse cell representation |
| `leiden_resolution` | `float` | `0.5` | Resolution parameter for the Leiden-based stratified subsampling |

import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn import metrics
from sklearn.metrics import silhouette_samples
import scib


def cluster_acc(y_true, y_pred):
    """
    Calculate clustering accuracy using the Hungarian algorithm for 
    optimal label matching. 
    # Arguments
        y: true labels, numpy.array with shape `(n_samples,)`
        y_pred: predicted labels, numpy.array with shape `(n_samples,)`
    # Return
        accuracy, in [0,1]
    """

    y_true = y_true.astype(np.int64)
    y_pred = y_pred.astype(np.int64)
    assert y_pred.size == y_true.size
    
    # We use (w.max() - w) because the algorithm finds the minimum cost,
    # and we want to find the maximum agreement.
    D = max(y_pred.max(), y_true.max()) + 1
    w = np.zeros((D, D), dtype=np.int64)
    
    # Build the confusion matrix
    for i in range(y_pred.size):
        w[y_pred[i], y_true[i]] += 1
        
    row_ind, col_ind = linear_sum_assignment(w.max() - w)
    
    return sum([w[i, j] for i, j in zip(row_ind, col_ind)]) * 1.0 / y_pred.size


def model_eval(adata, model_clusters, ground_truth):
    """
    Calculate clustering performane of models. 

    # Arguments
    adata : class:`anndata.AnnData`
        A single-cell object.
    model_clusters : `str`
        A key in `adata.obs` containing cluster labels predicted from models.
    ground_truth : `str`
        A key in `adata.obs` containing known cell-type or cluster labels.

    # Return
        clustering accuracy, AMI, ARI, NMI
    """
    y_pred = adata.obs[model_clusters].values
    y_true = adata.obs[ground_truth].values
    acc = np.round(cluster_acc(y_true, y_pred), 5)
    ami = np.round(metrics.adjusted_mutual_info_score(y_true, y_pred), 5)
    ari = np.round(metrics.adjusted_rand_score(y_true, y_pred), 5)
    nmi = np.round(metrics.normalized_mutual_info_score(y_true, y_pred), 5)
    #print(f"Clustering performance: ACC={acc}, AMI={ami}, ARI={ari}, NMI={nmi}")
    
    return acc, ami, ari, nmi 


def batch_eval(adata, batch_key, embed, label_key=None):
    """
    Calculate batch-mixing performance of an embedding using `scib.metrics`.

    Parameters
    ----------
    adata : anndata.AnnData
        Single-cell AnnData object.
    batch_key : str
        Key in `adata.obs` containing experimental batch or donor labels.
    embed : str
        Key in `adata.obsm` containing the low-dimensional latent embedding.
    label_key : str or None, default=None
        Key in `adata.obs` containing known biological cell-type labels for
        cell-type-stratified ASW_batch. If None, unstratified ASW_batch is computed.

    Returns
    -------
    tuple of float
        (ASW_batch, iLISI_norm), both scaled to [0, 1].
    """
    if batch_key not in adata.obs.columns:
        raise KeyError(f"'{batch_key}' not found in adata.obs. Available columns: {list(adata.obs.columns)}")
    if embed not in adata.obsm:
        raise KeyError(f"'{embed}' not found in adata.obsm. Available embeddings: {list(adata.obsm.keys())}")

    # Ensure batch_key is categorical as expected by scib 1.1.7
    if adata.obs[batch_key].dtype.name != "category":
        adata.obs[batch_key] = adata.obs[batch_key].astype("category")

    # 1. Batch Average Silhouette Width (ASW_batch)
    if label_key is not None:
        if label_key not in adata.obs.columns:
            raise KeyError(f"'{label_key}' not found in adata.obs. Available columns: {list(adata.obs.columns)}")
        if adata.obs[label_key].dtype.name != "category":
            adata.obs[label_key] = adata.obs[label_key].astype("category")
        asw_batch = float(
            scib.metrics.silhouette_batch(
                adata,
                batch_key=batch_key,
                label_key=label_key,
                embed=embed,
            )
        )
    else:
        X = np.asarray(adata.obsm[embed], dtype=np.float64)
        batches = np.asarray(adata.obs[batch_key].values).astype(str)
        sil = silhouette_samples(X, batches, metric="euclidean")
        asw_batch = float(np.mean(1.0 - np.abs(sil)))

    # 2. Normalised integration LISI (iLISI_norm) — note trailing underscore in `type_`
    ilisi_norm = float(
        scib.metrics.ilisi_graph(
            adata,
            batch_key=batch_key,
            type_="embed",
            use_rep=embed,
            scale=True,
        )
    )

    return np.round(asw_batch, 5), np.round(ilisi_norm, 5)
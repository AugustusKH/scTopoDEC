import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from .Metrics import acc, ari, nmi


class NBLoss(nn.Module):
    def __init__(self):
        super(NBLoss, self).__init__()

    def forward(self, x, mean, disp):
        eps = 1e-10
        x_safe = torch.clamp(x, min=0.0)
        t1 = (
            torch.lgamma(disp + eps)
            + torch.lgamma(x_safe + 1.0)
            - torch.lgamma(x_safe + disp + eps)
        )
        t2 = (disp + x_safe) * torch.log(1.0 + (mean / (disp + eps))) + (
            x_safe * (torch.log(disp + eps) - torch.log(mean + eps))
        )
        return t1 + t2


class DeepScena(nn.Module):
    def __init__(
        self,
        AE,
        MNet,
        data_loader,
        dataset_size,
        batch_size=200,
        pretraining_epoch=0,
        MaxIter1=50,
        MaxIter2=20,
        num_cluster=9,
        m=1.5,
        T1=2,
        T2=1,
        latent_size=10,
        zeta=0.8,
        gamma=0.2,
        dataset_name="zeisel",
        a=0.1,
    ):
        super(DeepScena, self).__init__()
        self.AE = AE
        self.MNet = MNet
        self.u_mean = torch.zeros([num_cluster, latent_size])
        self.batch_size = batch_size
        self.pretraining_epoch = pretraining_epoch
        self.MaxIter1 = MaxIter1
        self.MaxIter2 = MaxIter2
        self.num_cluster = num_cluster
        self.data_loader = data_loader
        self.dataset_size = dataset_size
        self.m = m
        self.T1 = T1
        self.T2 = T2
        self.latent_size = latent_size
        self.dataset_name = dataset_name
        self.zeta = zeta
        self.gamma = gamma
        self.a = a
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.nb_loss_fn = NBLoss().to(self.device)

    def _compute_fuzzy_membership(self, u):
        """Compute numerically stable Fuzzy C-Means soft assignments P (N x K)."""
        eps = 1e-8
        # Squared Euclidean distances between each cell u_i and centroid mu_j
        dist_sq = torch.sum((u.unsqueeze(1) - self.u_mean.unsqueeze(0)) ** 2, dim=2)
        inv_dist = torch.pow(dist_sq + eps, -1.0 / (self.m - 1.0))
        p = inv_dist / torch.clamp(torch.sum(inv_dist, dim=1, keepdim=True), min=eps)
        return p

    def Kmeans_model_evaluation(self):
        self.AE.eval()
        latent_list = []
        target_list = []

        with torch.no_grad():
            for x, target, _ in self.data_loader:
                x = x.to(self.device)
                _mean, _disp, u, _y = self.AE(x)
                latent_list.append(u.cpu().numpy())
                target_list.append(target.numpy())

        datas = np.vstack(latent_list)
        label_true = np.concatenate(target_list)

        kmeans = KMeans(n_clusters=self.num_cluster, random_state=0, n_init="auto").fit(datas)
        label_pred = kmeans.labels_
        print("ARI", ari(label_true, label_pred))

    def pretrain(self):
        self.AE.train()
        self.AE.to(self.device)
        for param in self.AE.parameters():
            param.requires_grad = True
        optimizer = optim.Adam(self.AE.parameters())

        for T in range(0, self.pretraining_epoch):
            print("Pretraining Iteration: ", T + 1)
            for x, _target, _index in self.data_loader:
                optimizer.zero_grad()
                x = x.to(self.device)
                _mean, _disp, _u, y = self.AE(x)
                loss = nn.MSELoss()(x, y)
                loss.backward()
                optimizer.step()

        torch.save(self.AE, f"AE_{self.dataset_name}_pretrain.pth")
        self.AE = torch.load(
            f"AE_{self.dataset_name}_pretrain.pth",
            map_location=self.device,
            weights_only=False,
        )
        return self.AE

    def initialization(self):
        print("-----Start clustering--------")
        self.AE.to(self.device)
        self.AE.eval()
        latent_list = []

        with torch.no_grad():
            for x, _target, _index in self.data_loader:
                x = x.to(self.device)
                _mean, _disp, u, _y = self.AE(x)
                latent_list.append(u.cpu().numpy())

        datas = np.vstack(latent_list)
        kmeans = KMeans(n_clusters=self.num_cluster, random_state=0, n_init="auto").fit(datas)
        self.u_mean = torch.from_numpy(kmeans.cluster_centers_).float().to(self.device)
        self.AE.train()
        return self.AE, self.u_mean

    def clustering_cost(self, x, y, u, p, u_means):
        return torch.matmul(p, torch.sum(torch.pow(x - y, 2), dim=1)) + self.a * torch.matmul(
            p, torch.sum(torch.pow(u - u_means, 2), dim=1)
        )

    def nb_loss(self, x, mean, disp):
        return self.nb_loss_fn(x, mean, disp)

    def update_cluster_centers(self):
        self.AE.eval()
        eps = 1e-8
        den = torch.zeros([self.num_cluster], device=self.device)
        num = torch.zeros([self.num_cluster, self.latent_size], device=self.device)

        with torch.no_grad():
            for x, _target, _index in self.data_loader:
                x = x.to(self.device)
                _mean, _disp, u, _y = self.AE(x)
                p = self._compute_fuzzy_membership(u)
                p_m = torch.pow(p, self.m)

                den += torch.sum(p_m, dim=0)
                num += torch.matmul(p_m.t(), u)

            for kk in range(0, self.num_cluster):
                if den[kk] > eps:
                    self.u_mean[kk, :] = num[kk, :] / den[kk]

        self.AE.train()
        return self.u_mean

    def model_evaluation(self, first_module):
        self.AE.eval()
        self.MNet.eval()
        pred_list = []
        true_list = []

        with torch.no_grad():
            for x, target, _index in self.data_loader:
                x = x.to(self.device)
                _mean, _disp, u, _y = self.AE(x)

                if first_module:
                    p = self._compute_fuzzy_membership(u)
                    pred_y = torch.argmax(p, dim=1)
                else:
                    q = self.MNet(u)
                    pred_y = torch.argmax(q, dim=1)

                pred_list.append(pred_y.cpu().numpy())
                true_list.append(target.numpy())

        pred_labels = np.concatenate(pred_list)
        true_labels = np.concatenate(true_list)

        NMI = nmi(true_labels, pred_labels)
        ARI = ari(true_labels, pred_labels)
        print("NMI", NMI)
        print("ARI", ARI)

        self.AE.train()
        self.MNet.train()
        return NMI, ARI

    def first_module(self):
        self.AE, self.u_mean = self.initialization()
        self.AE.to(self.device)
        self.AE.train()

        optimizer = optim.SGD(self.AE.parameters(), lr=0.000001, momentum=0.9)

        ARIlist, NMIlist = [], []
        for T in range(0, self.MaxIter1):
            print("First Module Iteration: ", T + 1)
            if T % self.T1 == 1:
                self.u_mean = self.update_cluster_centers()

            for x, _target, _index in self.data_loader:
                current_batch_size = x.shape[0]
                x = x.to(self.device)

                with torch.no_grad():
                    _mean, _disp, u_det, _y = self.AE(x)
                    p = self._compute_fuzzy_membership(u_det)
                    p_m_T = torch.pow(p.T, self.m)

                x_flat = x.reshape(current_batch_size, 784)
                x1_flat = torch.clamp(torch.round(x_flat), min=0.0)

                for i in range(0, self.num_cluster):
                    _mean, _disp, u1, y = self.AE(x)
                    u_mean_i = self.u_mean[i, :].unsqueeze(0).expand(current_batch_size, -1)
                    loss1 = self.clustering_cost(
                        x_flat,
                        y.reshape(current_batch_size, 784),
                        u1,
                        p_m_T[i, :].unsqueeze(0),
                        u_mean_i,
                    )
                    loss2 = torch.matmul(
                        p_m_T[i, :].unsqueeze(0),
                        torch.sum(self.nb_loss(x1_flat, _mean, _disp), dim=1),
                    )

                    beta = 0.1
                    loss = loss1 + beta * loss2

                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()

            NMI, ARI = self.model_evaluation(first_module=True)
            ARIlist.append(ARI)
            NMIlist.append(NMI)

        torch.save(self.AE, f"AE_First_module_{self.dataset_name}.pth")
        torch.save(self.u_mean, f"Centers_{self.dataset_name}.pth")
        pd.DataFrame(ARIlist).to_csv("ARI1.csv")
        pd.DataFrame(NMIlist).to_csv("NMI1.csv")

    def second_module(self):
        self.AE = torch.load(
            f"AE_First_module_{self.dataset_name}.pth",
            map_location=self.device,
            weights_only=False,
        )
        self.u_mean = torch.load(
            f"Centers_{self.dataset_name}.pth",
            map_location=self.device,
            weights_only=False,
        )

        AE_optimizer = optim.Adam(self.AE.parameters(), lr=0.000001)
        MNet_optimizer = optim.Adam(self.MNet.parameters())

        self.MNet.to(self.device)
        self.MNet.train()
        self.AE.to(self.device)
        self.AE.train()

        ARIlist2, NMIlist2 = [], []
        best_loss = float("inf")
        saved_checkpoint = False

        for T in range(0, self.MaxIter2):
            print("Second Module Iteration: ", T + 1)
            epoch_loss = 0.0
            num_batches = 0

            for x, _target, _index in self.data_loader:
                x = x.to(self.device)

                with torch.no_grad():
                    _mean, _disp, u_det, _y = self.AE(x)
                    p = self._compute_fuzzy_membership(u_det)

                _mean, _disp, u, _y = self.AE(x)
                q = self.MNet(u)

                if T <= self.T2:
                    multiply = torch.mm(p, p.T)
                else:
                    multiply = torch.mm(q, q.T)

                q_clamped = torch.clamp(q, min=0.01, max=0.99)
                qq_T = torch.mm(q_clamped, q_clamped.T)

                new_p1 = torch.where(
                    multiply > self.zeta, 1.0 - qq_T, torch.zeros_like(multiply)
                )
                new_p2 = torch.where(
                    multiply < self.gamma, qq_T, torch.zeros_like(multiply)
                )

                loss1 = 0.0001 * torch.sum(new_p1 + new_p2)

                MNet_optimizer.zero_grad()
                AE_optimizer.zero_grad()
                loss1.backward()
                MNet_optimizer.step()
                AE_optimizer.step()

                epoch_loss += float(loss1.item())
                num_batches += 1

            if T <= self.T2:
                self.u_mean = self.update_cluster_centers()

            NMI, ARI = self.model_evaluation(first_module=False)
            NMIlist2.append(NMI)
            ARIlist2.append(ARI)

            # Unsupervised checkpointing by lowest training loss (no label leakage,
            # and guaranteed to save checkpoints even when label_col=None)
            mean_epoch_loss = epoch_loss / max(num_batches, 1)
            if mean_epoch_loss < best_loss:
                best_loss = mean_epoch_loss
                torch.save(self.AE, f"AE_Second_module_{self.dataset_name}.pth")
                torch.save(self.MNet, f"MNet_Second_module_{self.dataset_name}.pth")
                saved_checkpoint = True

        # Fallback save in case MaxIter2 == 0 or loss was non-finite
        if not saved_checkpoint:
            torch.save(self.AE, f"AE_Second_module_{self.dataset_name}.pth")
            torch.save(self.MNet, f"MNet_Second_module_{self.dataset_name}.pth")

        pd.DataFrame(ARIlist2).to_csv("ARI2.csv")
        pd.DataFrame(NMIlist2).to_csv("NMI2.csv")
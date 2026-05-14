from faiss import Kmeans
import torch
class KMeansSampler:
    def __init__(self, num_samples, num_iters):
        self.num_samples = num_samples
        self.num_iters = num_iters

    def sample(self, x):
        if isinstance(self.num_samples, int):
            num_samples = self.num_samples
        else:
            num_samples = int(self.num_samples * x.shape[0])

        kmeans = Kmeans(x.shape[-1], num_samples, niter=self.num_iters, verbose=False)
        print("Sampling...")
        kmeans.train(x)
        centroids = kmeans.centroids
        return torch.Tensor(centroids)
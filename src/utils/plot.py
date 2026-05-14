import matplotlib.pyplot as plt

def plot_anomaly_map(img, anomaly_map, vmin=None, vmax=None):
    fig, ax = plt.subplots(1, 2, figsize=(12, 6))
    
    ax[0].imshow(img)
    ax[1].imshow(img)

    if vmin is None:
        vmin = anomaly_map.min()
    if vmax is None:
        vmax = anomaly_map.max()
    
    im = ax[1].imshow(anomaly_map, cmap='jet', alpha=0.5, vmin=vmin, vmax=vmax)
    # fig.colorbar(im, ax=ax[1])
    fig.tight_layout()
    return fig
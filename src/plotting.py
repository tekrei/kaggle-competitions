import matplotlib.pylab as plt
from seaborn import heatmap


def plot_heatmap(corr):
    heatmap(corr, xticklabels=corr.columns.values,
            yticklabels=corr.columns.values)


def plot_corr(corr, size=10):
    fig, ax = plt.subplots(figsize=(size, size))
    ax = fig.add_subplot(111)
    cax = ax.matshow(corr, vmin=-1, vmax=1, cmap="bwr")
    fig.colorbar(cax)
    plt.xticks(range(len(corr.columns)), corr.columns)
    plt.yticks(range(len(corr.columns)), corr.columns)

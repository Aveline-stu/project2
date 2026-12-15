"""Complete the four original visualization tasks. Keep plotting separate from fitting."""

import numpy as np
# Task #1, slides 43–46 — 2D decision regions
def plot_regions(ax, xx, yy, region, X, y):
    # TODO A: contourf for predicted labels, scatter for measured labels, axis units.
    #raise NotImplementedError("TODO A: 2D decision regions")
    # 绘制决策区域底色
    ax.contourf(xx, yy, region, alpha=0.4, cmap="RdYlBu")
    # 绘制原始样本散点
    ax.scatter(X[:, 0], X[:, 1], c=y, s=40, edgecolor="k", cmap="RdYlBu")
    # 坐标轴标签（你后面可以按需改成对应特征名字）
    ax.set_xlabel("Feature 0")
    ax.set_ylabel("Feature 1")


# Task #1, slides 47–49 — probability maps for each classifier
def plot_probabilities(axes, xx, yy, probabilities, class_names):
    # TODO B: one panel per class, same 0..1 levels and meaningful colorbars.
    #raise NotImplementedError("TODO B: class probability maps")
    # 遍历每一类，在对应子图画概率热力图
    for i, ax in enumerate(axes):
        # 直接取第i类，不用reshape
        prob = probabilities[..., i]
        im = ax.contourf(xx, yy, prob, vmin=0, vmax=1, cmap="Blues")
        ax.set_title(class_names[i])
        ax.set_xlabel("Feature 0")
        ax.set_ylabel("Feature 1")
    axes[0].figure.colorbar(im, ax=axes, shrink=0.6)

# Task #2, slides 50–52 — binary decision plane
def plot_boundary_3d(ax, model, X, y):
    # TODO C: observed points + linear binary 0.5 boundary plane.
    # The supplied binary model is fitted in raw feature units.
    # 绘制样本点
    ax.scatter(X[:, 0], X[:, 1], X[:, 2], c=y, s=40, edgecolor="k", cmap="RdYlBu")

    # 构造网格
    x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
    y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1
    xx, yy = np.meshgrid(np.linspace(x_min, x_max, 30),
                         np.linspace(y_min, y_max, 30))

    # 逻辑回归是线性平面：w0*x + w1*y + w2*z + b = 0
    w = model.coef_[0]
    b = model.intercept_[0]
    # 解方程 w0*x + w1*y + w2*z + b = 0.5 → z = (-w0*x -w1*y -b +0.5)/w2
    z_grid = (-w[0] * xx - w[1] * yy - b + 0.5) / w[2]

    ax.plot_surface(xx, yy, z_grid, alpha=0.4, cmap="coolwarm")
    ax.set_xlabel("Feature 0")
    ax.set_ylabel("Feature 1")
    ax.set_zlabel("Feature 2")


# Task #3, slide 53 — probabilities in 3D
def plot_probability_3d(ax, model, X, y):
    # TODO D: sample a 3D grid and show a class probability with a fixed scale.
    # Supplement the volume with slices if helpful. Label all three features.
    # 绘制原始观测样本
    ax.scatter(X[:, 0], X[:, 1], X[:, 2], c=y, s=40, edgecolor="k", cmap="RdYlBu")

    # 构建11 ×15 ×11 的三维探测网格 probes
    x0_min, x0_max = X[:, 0].min() - 1, X[:, 0].max() + 1
    x1_min, x1_max = X[:, 1].min() - 1, X[:, 1].max() + 1
    x2_min, x2_max = X[:, 2].min() - 1, X[:, 2].max() + 1

    g0 = np.linspace(x0_min, x0_max, 11)
    g1 = np.linspace(x1_min, x1_max, 15)
    g2 = np.linspace(x2_min, x2_max, 11)

    xx, yy, zz = np.meshgrid(g0, g1, g2)
    # 展平为 (1815,3) 的虚拟探测点
    probes = np.c_[xx.ravel(), yy.ravel(), zz.ravel()]

    # 预测每个probe点的概率
    p = model.predict_proba(probes)
    # 自动找到virginica(类别2)的索引，不要硬编码下标
    virginica_idx = np.where(model.classes_ == 2)[0][0]
    p_virginica = p[:, virginica_idx]

    # 绘制全部探测点，点颜色代表P(virginica)
    im = ax.scatter(probes[:, 0], probes[:, 1], probes[:, 2],
                    c=p_virginica, s=7, alpha=0.25, cmap="viridis", vmin=0, vmax=1)

    ax.set_xlabel("Feature 0")
    ax.set_ylabel("Feature 1")
    ax.set_zlabel("Feature 2")
    # 添加概率颜色标尺
    ax.figure.colorbar(im, ax=ax, shrink=0.65, label="P(virginica) at probe")


# Task #4, slides 54–57 — optional hook for a saved-state extension
def draw_frame(ax, state, grid, shape, X, y):
    # Optional Task 4 extension: use a saved (W,b) pair, without retraining.
    raise NotImplementedError("Optional TODO: learning animation")

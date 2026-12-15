import time
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from functions import rastrigin
from optimizer import optimize, optimize_ga, optimize_nm


# Настройки эксперимента
BOUNDS = [(-5.12, 5.12), (-5.12, 5.12)]
MAX_NFE = 10000
RUNS = 30
F_STAR = 0.0
EPS = 1e-4

IMG_DIR = Path(__file__).parent / "img"
IMG_DIR.mkdir(exist_ok=True)



def create_grid():
    x = np.linspace(*BOUNDS[0], 300)
    y = np.linspace(*BOUNDS[1], 300)

    X, Y = np.meshgrid(x, y)

    Z = 20 + X ** 2 + Y ** 2 \
        - 10 * np.cos(2 * np.pi * X) \
        - 10 * np.cos(2 * np.pi * Y)

    return X, Y, Z


def save_plot(fig, filename):
    fig.tight_layout()
    fig.savefig(IMG_DIR / filename, dpi=200)
    plt.close(fig)

    print(f"График сохранён: img/{filename}")



def plot_contour(result):
    X, Y, Z = create_grid()

    fig, ax = plt.subplots(figsize=(8, 7))

    contour = ax.contourf(
        X, Y, Z,
        levels=40,
        cmap="viridis"
    )

    fig.colorbar(contour, ax=ax, label="f(x)")

    trajectory = np.array(result["trajectory"])

    ax.plot(
        trajectory[:, 0],
        trajectory[:, 1],
        color="white",
        marker="o",
        markersize=3,
        linewidth=1,
        label="Траектория лучших решений"
    )

    ax.scatter(
        trajectory[0, 0],
        trajectory[0, 1],
        color="orange",
        s=100,
        label="Начало поиска"
    )

    ax.scatter(
        result["x"][0],
        result["x"][1],
        color="red",
        marker="*",
        s=200,
        label="Найденный минимум"
    )

    ax.set_xlabel("x1")
    ax.set_ylabel("x2")
    ax.set_title("Поиск минимума функции Растригина")
    ax.legend()

    save_plot(fig, "contour.png")


def plot_population(result):
    X, Y, Z = create_grid()

    snapshots = result["snapshots"]

    fig, axes = plt.subplots(
        2, 2,
        figsize=(12, 10)
    )

    titles = [
        "Начальная популяция",
        "Перед первым запуском NM",
        "После первого запуска NM",
        "Конечная популяция"
    ]

    for ax, snapshot, title in zip(
        axes.flat, snapshots, titles
    ):
        nfe, population = snapshot

        ax.contour(
            X, Y, Z,
            levels=25,
            cmap="viridis",
            alpha=0.6
        )

        ax.scatter(
            population[:, 0],
            population[:, 1],
            color="royalblue",
            s=30,
            label="Особи популяции"
        )

        ax.set_title(f"{title}\nNFE = {nfe}")
        ax.set_xlabel("x1")
        ax.set_ylabel("x2")
        ax.set_xlim(BOUNDS[0])
        ax.set_ylim(BOUNDS[1])
        ax.legend()

    save_plot(fig, "population.png")



def plot_convergence(result):

    history = np.array(result["history"])


    errors = np.maximum(
        history - F_STAR,
        1e-15
    )

    nfe = np.arange(1, len(errors) + 1)

    fig, ax = plt.subplots(figsize=(12, 6))

    ax.semilogy(
        nfe,
        errors,
        color="royalblue",
        linewidth=2,
        label="ГА + NM"
    )

    for i, switch in enumerate(
        result["switches"][::2]
    ):
        ax.axvline(
            switch,
            color="gray",
            linestyle="--",
            alpha=0.4,
            label="Запуск NM" if i == 0 else None
        )

    ax.axhline(
        EPS,
        color="red",
        linestyle=":",
        linewidth=2,
        label="Порог успеха"
    )

    ax.set_xlabel("Количество вычислений NFE")
    ax.set_ylabel("Ошибка f(x) - f*")
    ax.set_title("Сходимость гибридного алгоритма")
    ax.grid(True, alpha=0.3)
    ax.legend()

    save_plot(fig, "convergence.png")

def compare_methods():

    methods = {
        "ГА": optimize_ga,
        "NM с перезапусками": optimize_nm,
        "ГА + NM": optimize
    }

    all_errors = {}

    print("\nСравнение методов")

    for name, method in methods.items():

        values = []
        errors = []
        times = []
        evaluations = []
        successes = []

        method(
            rastrigin,
            BOUNDS,
            max_nfe=MAX_NFE,
            seed=0
        )

        for seed in range(1, RUNS + 1):

            nfe = 0

            def counted_f(x):
                nonlocal nfe
                nfe += 1
                return rastrigin(x)

            start = time.perf_counter()
            result = method(counted_f, BOUNDS,max_nfe=MAX_NFE,seed=seed)
            elapsed = time.perf_counter() - start


            if nfe != MAX_NFE or nfe != result["nfe"]:
                raise RuntimeError("Ошибка учёта вычислений")


            value = float(rastrigin(result["x"]))

            error = max(value - F_STAR, 0.0)

            values.append(value)
            errors.append(error)
            times.append(elapsed)
            evaluations.append(nfe)
            successes.append(error <= EPS)

        all_errors[name] = errors

        success_rate = np.mean(successes) * 100

        print(f"\nМетод: {name}")
        print(f"Количество запусков: {RUNS}")
        print(f"Лучшее f: {np.min(values):.10e}")
        print(f"Медиана f: {np.median(values):.10e}")
        print(f"Худшее f: {np.max(values):.10e}")
        print(f"Доля успехов: {success_rate:.2f}%")
        print(f"Среднее время: {np.mean(times):.4f} с")
        print(f"Среднее NFE: {np.mean(evaluations):.2f}")

        print("Строка для README.md:")

        print(
            f"| {name} | {RUNS} | "
            f"{np.min(values):.10e} | "
            f"{np.median(values):.10e} | "
            f"{np.max(values):.10e} | "
            f"{success_rate:.2f}% | "
            f"{np.mean(times):.4f} | "
            f"{np.mean(evaluations):.2f} |"
        )

    return all_errors


def plot_comparison(all_errors):

    names = list(all_errors.keys())

    data = [
        np.maximum(all_errors[name], 1e-15)
        for name in names
    ]

    fig, ax = plt.subplots(figsize=(9, 6))

    boxes = ax.boxplot(
        data,
        patch_artist=True
    )

    colors = [
        "lightblue",
        "lightsalmon",
        "lightgreen"
    ]

    for box, color in zip(boxes["boxes"], colors):
        box.set_facecolor(color)

    ax.set_xticks(
        range(1, len(names) + 1)
    )
    ax.set_xticklabels(names)

    ax.set_yscale("log")

    ax.axhline(
        EPS,
        color="red",
        linestyle="--",
        label="Порог успеха"
    )

    ax.set_ylabel("Ошибка")
    ax.set_title("Сравнение методов по 30 запускам")
    ax.grid(True, alpha=0.3)
    ax.legend()

    save_plot(fig, "comparison.png")

def main():

    print("Построение графиков...")

    result = optimize(
        rastrigin,
        BOUNDS,
        max_nfe=MAX_NFE,
        seed=1
    )

        X, Y, Z = create_grid()
    fig = plt.figure(figsize=(9, 7))
    ax = fig.add_subplot(projection="3d")
    surface = ax.plot_surface(X, Y, Z, cmap="viridis", rcount=150, ccount=150)
    ax.set(
        xlabel="x₁",
        ylabel="x₂",
        zlabel="f(x)",
        title="Поверхность функции Растригина",
    )
    fig.colorbar(surface, ax=ax, shrink=0.65, label="f(x)")
    save_plot(fig, "surface.png")

    plot_contour(result)
    plot_population(result)
    plot_convergence(result)

    all_errors = compare_methods()

    plot_comparison(all_errors)

    print("\nВсе эксперименты завершены.")
    print("Графики сохранены в папке img.")


if __name__ == "__main__":
    main()

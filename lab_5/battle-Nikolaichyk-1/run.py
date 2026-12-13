import argparse
import time
import json
import numpy as np

from functions import rastrigin
from optimizer import optimize


def run_once(seed, max_nfe):

    bounds = [(-5.12, 5.12), (-5.12, 5.12)]
    nfe = 0

    # Независимый счётчик вычислений
    def counted_f(x):
        nonlocal nfe
        nfe += 1
        return rastrigin(x)

    # Начало измерения времени
    start = time.perf_counter()

    result = optimize(
        counted_f,
        bounds,
        max_nfe=max_nfe,
        seed=seed
    )

    elapsed = time.perf_counter() - start

    # Проверка бюджета
    if nfe > max_nfe or nfe != result["nfe"]:
        raise RuntimeError("Ошибка учёта вычислений")

    x = result["x"]

    # Независимая проверка найденного результата
    value = float(rastrigin(x))

    # Проверка точности
    error = abs(value)
    success = error <= 1e-4

    status = "успех" if success else "неудача"

    print(
        f"seed={seed}  "
        f"x* = ({x[0]:.10f}, {x[1]:.10f})  "
        f"f(x*) = {value:.10e}  "
        f"NFE = {nfe}  "
        f"время = {elapsed:.4f} с  "
        f"{status}"
    )

    return {
        "func": "rastrigin",
        "seed": seed,
        "x1": float(x[0]),
        "x2": float(x[1]),
        "f": value,
        "nfe": nfe,
        "time_s": elapsed,
        "success": success
    }


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--func",
        choices=["rastrigin"],
        default="rastrigin"
    )

    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--max-nfe", type=int, default=10000)

    args = parser.parse_args()

    if args.runs < 1:
        parser.error("Количество запусков должно быть положительным")

    results = []

    for i in range(args.runs):

        result = run_once(
            seed=args.seed + i,
            max_nfe=args.max_nfe
        )

        results.append(result)

        print("JSON:", json.dumps(result, ensure_ascii=False))

    if args.runs > 1:

        values = [r["f"] for r in results]
        times = [r["time_s"] for r in results]
        evaluations = [r["nfe"] for r in results]

        success_rate = np.mean(
            [r["success"] for r in results]
        ) * 100

        print("\nРезультаты")
        print(f"Количество запусков: {args.runs}")
        print(f"Лучшее f: {np.min(values):.10e}")
        print(f"Медиана f: {np.median(values):.10e}")
        print(f"Худшее f: {np.max(values):.10e}")
        print(f"Доля успехов: {success_rate:.2f}%")
        print(f"Среднее время: {np.mean(times):.4f} с")
        print(f"Среднее NFE: {np.mean(evaluations):.2f}")

        print("\nСтрока таблицы для README.md:")

        print(
            f"| ГА + NM | {args.runs} | "
            f"{np.min(values):.10e} | "
            f"{np.median(values):.10e} | "
            f"{np.max(values):.10e} | "
            f"{success_rate:.2f}% | "
            f"{np.mean(times):.4f} | "
            f"{np.mean(evaluations):.2f} |"
        )


if __name__ == "__main__":
    main()

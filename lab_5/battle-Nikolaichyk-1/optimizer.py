import numpy as np

class Budget:
    def __init__(self, f, max_nfe):
        self.f = f
        self.max_nfe = max_nfe
        self.nfe = 0

        self.best_x = None
        self.best_f = float("inf")

        self.history = []
        self.trajectory = []
        self.switches = []
        self.snapshots = []

    def eval(self, x):
        if self.nfe >= self.max_nfe:
            raise RuntimeError("Бюджет исчерпан")

        value = float(self.f(x))
        self.nfe += 1

        if value < self.best_f:
            self.best_f = value
            self.best_x = x.copy()
            self.trajectory.append(x.copy())

        self.history.append(self.best_f)

        return value

def create_population(rng, lower, upper, pop_size):
    return rng.uniform(
        lower,
        upper,
        size=(pop_size, len(lower))
    )

def tournament(population, values, rng, size=3):
    indices = rng.choice(
        len(population),
        size=size,
        replace=False
    )

    best = indices[np.argmin(values[indices])]

    return population[best].copy()


def sbx(parent1, parent2, rng, eta=15, pc=0.9):
    if rng.random() >= pc:
        return parent1.copy()

    u = rng.random(len(parent1))

    beta = np.where(
        u <= 0.5,
        (2 * u) ** (1 / (eta + 1)),
        (1 / (2 * (1 - u))) ** (1 / (eta + 1))
    )

    child = 0.5 * (
        (1 + beta) * parent1 +
        (1 - beta) * parent2
    )

    return child


def mutation(child, rng, lower, upper,
             pm=0.1, sigma=0.1):

    child = child.copy()

    for i in range(len(child)):
        if rng.random() < pm:
            child[i] += rng.normal(
                0,
                sigma * (upper[i] - lower[i])
            )

    return np.clip(child, lower, upper)

def nelder_mead(budget, start, start_value,
                lower, upper, max_calls=50):

    end = min(budget.nfe + max_calls, budget.max_nfe)

    best_x = start.copy()
    best_f = start_value

    def evaluate(x):
        nonlocal best_x, best_f

        if budget.nfe >= end:
            raise StopIteration

        x = np.clip(x, lower, upper)
        value = budget.eval(x)

        if value < best_f:
            best_x = x.copy()
            best_f = value

        return x, value


    simplex = [start.copy()]
    values = [start_value]

    try:
        for i in range(len(start)):
            point = start.copy()
            step = 0.05 * (upper[i] - lower[i])

            if point[i] + step > upper[i]:
                step = -step

            point[i] += step
            point, value = evaluate(point)

            simplex.append(point)
            values.append(value)

        simplex = np.array(simplex)
        values = np.array(values)

        while budget.nfe < end:
            order = np.argsort(values)
            simplex = simplex[order]
            values = values[order]

            center = np.mean(simplex[:-1], axis=0)
            worst = simplex[-1]

            reflected, fr = evaluate(
                center + (center - worst)
            )

            if fr < values[0]:

                expanded, fe = evaluate(
                    center + 2 * (reflected - center)
                )

                if fe < fr:
                    simplex[-1] = expanded
                    values[-1] = fe
                else:
                    simplex[-1] = reflected
                    values[-1] = fr

            elif fr < values[-2]:
                simplex[-1] = reflected
                values[-1] = fr

            else:

                if fr < values[-1]:
                    contracted, fc = evaluate(
                        center + 0.5 * (reflected - center)
                    )
                    accepted = fc <= fr
                else:
                    contracted, fc = evaluate(
                        center + 0.5 * (worst - center)
                    )
                    accepted = fc < values[-1]

                if accepted:
                    simplex[-1] = contracted
                    values[-1] = fc

                else:
                    for i in range(1, len(simplex)):
                        simplex[i], values[i] = evaluate(
                            simplex[0] +
                            0.5 * (simplex[i] - simplex[0])
                        )

    except StopIteration:
        pass

    return best_x, best_f


def optimize(f, bounds, max_nfe=10000,
             seed=None, constraints=None, **params):

    if max_nfe < 1:
        raise ValueError("Бюджет должен быть положительным")

    rng = np.random.default_rng(seed)

    lower, upper = np.asarray(bounds, dtype=float).T

    budget = Budget(f, max_nfe)

    # Распределение бюджета
    ga_limit = max(1, int(0.8 * max_nfe))
    nm_limit = max_nfe - ga_limit

    ga_used = 0
    nm_used = 0

    pop_size = min(40, ga_limit)
    generation = 0

    # Начальная популяция
    population = create_population(
        rng, lower, upper, pop_size
    )

    values = np.array([budget.eval(x) for x in population])

    ga_used = pop_size

    budget.snapshots.append((budget.nfe, population.copy()))


    def refine():
        nonlocal nm_used

        budget.switches.append(budget.nfe)

        best_indices = np.argsort(values)[:2]

        for i in best_indices:

            calls = min(50, nm_limit - nm_used)

            if calls <= 0:
                break

            before = budget.nfe

            population[i], values[i] = nelder_mead(
                budget,
                population[i],
                values[i],
                lower,
                upper,
                calls
            )

            nm_used += budget.nfe - before

        budget.switches.append(budget.nfe)

    while ga_used < ga_limit:

        order = np.argsort(values)
        elite = min(2, pop_size - 1)

        new_pop = [
            population[i].copy()
            for i in order[:elite]
        ]

        new_values = [values[i] for i in order[:elite]]

        while len(new_pop) < pop_size and ga_used < ga_limit:

            parent1 = tournament(
                population, values, rng,
                size=min(3, pop_size)
            )

            parent2 = tournament( population, values, rng,size=min(3, pop_size))

            child = sbx(parent1, parent2, rng)

            child = mutation(child, rng, lower, upper)

            value = budget.eval(child)

            new_pop.append(child)
            new_values.append(value)

            ga_used += 1

        population = np.array(new_pop)
        values = np.array(new_values)

        generation += 1

        if generation % 10 == 0 and nm_used < nm_limit:

            if len(budget.snapshots) == 1:
                budget.snapshots.append(
                    (budget.nfe, population.copy())
                )

            refine()

            if len(budget.snapshots) == 2:
                budget.snapshots.append(
                    (budget.nfe, population.copy())
                )

    while nm_used < nm_limit:
        refine()

    budget.snapshots.append(
        (budget.nfe, population.copy())
    )

    return {
        "x": budget.best_x,
        "f": budget.best_f,
        "nfe": budget.nfe,
        "history": budget.history,
        "trajectory": budget.trajectory,
        "switches": budget.switches,
        "snapshots": budget.snapshots
    }

def optimize_nm(f, bounds, max_nfe=10000, seed=None):
    if max_nfe < 1:
        raise ValueError("Бюджет должен быть положительным")

    rng = np.random.default_rng(seed)
    lower, upper = np.asarray(bounds, dtype=float).T
    budget = Budget(f, max_nfe)

    # На каждый старт отводим до 100 вычислений, включая начальную точку.
    while budget.nfe < max_nfe:
        start = rng.uniform(lower, upper)
        start_value = budget.eval(start)
        nelder_mead(budget, start, start_value, lower, upper, max_calls=99)

    return {
        "x": budget.best_x,
        "f": budget.best_f,
        "nfe": budget.nfe,
        "history": budget.history,
    }


def optimize_ga(f, bounds, max_nfe=10000, seed=None):

    rng = np.random.default_rng(seed)
    lower, upper = np.asarray(bounds, dtype=float).T

    budget = Budget(f, max_nfe)

    pop_size = min(40, max_nfe)

    population = create_population(
        rng, lower, upper, pop_size
    )

    values = np.array([
        budget.eval(x) for x in population
    ])

    while budget.nfe < max_nfe:

        order = np.argsort(values)
        elite = min(2, pop_size - 1)

        new_pop = [
            population[i].copy()
            for i in order[:elite]
        ]

        new_values = [
            values[i] for i in order[:elite]
        ]

        while (
            len(new_pop) < pop_size
            and budget.nfe < max_nfe
        ):

            parent1 = tournament(
                population, values, rng,
                size=min(3, len(population))
            )

            parent2 = tournament(
                population, values, rng,
                size=min(3, len(population))
            )

            child = sbx(parent1, parent2, rng)

            child = mutation(
                child, rng, lower, upper
            )

            value = budget.eval(child)

            new_pop.append(child)
            new_values.append(value)

        population = np.array(new_pop)
        values = np.array(new_values)

    return {
        "x": budget.best_x,
        "f": budget.best_f,
        "nfe": budget.nfe,
        "history": budget.history
    }

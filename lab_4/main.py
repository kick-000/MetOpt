from functools import lru_cache
from itertools import product
from math import floor, ceil
from time import perf_counter
import csv
import tracemalloc

ASSET_NAMES = ("ЦБ1", "ЦБ2", "Депозит")
INITIAL_ASSETS = (100.0, 800.0, 400.0)
INITIAL_CASH = 600.0

PACKAGE = (25.0, 200.0, 100.0)
FEE = (1.0, 14.0, 5.0)
MINIMUM = (30.0, 150.0, 100.0)

SCENARIO_NAMES = ("Благоприятная", "Нейтральная", "Негативная")

PROB = (
    (0.60, 0.30, 0.10),
    (0.30, 0.20, 0.50),
    (0.40, 0.40, 0.20),
)

STAGE = (
    (
        (1.20, 1.10, 1.07),
        (1.05, 1.02, 1.03),
        (0.80, 0.95, 1.00),
    ),
    (
        (1.40, 1.15, 1.01),
        (1.05, 1.00, 1.00),
        (0.60, 0.90, 1.00),
    ),
    (
        (1.15, 1.12, 1.05),
        (1.05, 1.01, 1.01),
        (0.70, 0.94, 1.00),
    ),
)

N_STAGES = 3
N_SCENARIOS = 3
EPS = 1e-9
ROUND_DIGITS = 10


def normalize_state(assets, cash):
    return ( tuple(round(float(x), ROUND_DIGITS) for x in assets),round(float(cash), ROUND_DIGITS),)



def apply_action(assets, cash, action):

    new_assets = tuple(
        assets[i] + PACKAGE[i] * action[i]
        for i in range(3)
    )

    new_cash = float(cash)
    for i, count in enumerate(action):
        if count > 0:
            new_cash -= count * (PACKAGE[i] + FEE[i])
        elif count < 0:
            new_cash += (-count) * (PACKAGE[i] - FEE[i])

    return new_assets, new_cash


def apply_market(assets, scenario, stage):
    return tuple(
        assets[i] * STAGE[stage][scenario][i]
        for i in range(3)
    )


def check_state(assets, cash):
    return (
        all(assets[i] >= MINIMUM[i] - 1e-7 for i in range(3))
        and cash >= -1e-7
    )


def generate_actions(assets, cash):

    sell_limits = []
    for i in range(3):
        available = assets[i] - MINIMUM[i]
        max_sell = max( 0, floor((available + EPS) / PACKAGE[i]))
        sell_limits.append(max_sell)

    for sells in product(
        *(range(limit + 1) for limit in sell_limits)
    ):
        assets_after_sales = tuple(
            assets[i] - sells[i] * PACKAGE[i]
            for i in range(3)
        )
        cash_after_sales = cash + sum(
            sells[i] * (PACKAGE[i] - FEE[i])
            for i in range(3)
        )

        buys = [0, 0, 0]

        def generate_buys(i, remaining_cash):
            if i == 3:
                action = tuple(buys[j] - sells[j] for j in range(3))
                final_assets = tuple(
                    assets_after_sales[j] + buys[j] * PACKAGE[j]
                    for j in range(3)
                )
                yield action, final_assets, remaining_cash
                return

            if sells[i] > 0:
                yield from generate_buys(i + 1, remaining_cash)
                return

            deficit = MINIMUM[i] - assets_after_sales[i]
            min_buy = max( 0,ceil((deficit - EPS) / PACKAGE[i]))
            unit_cost = PACKAGE[i] + FEE[i]
            max_buy = floor((remaining_cash + EPS) / unit_cost)

            if min_buy > max_buy:
                return

            for count in range(min_buy, max_buy + 1):
                cost = count * unit_cost
                if cost <= remaining_cash + EPS:
                    buys[i] = count
                    yield from generate_buys(i + 1, remaining_cash - cost)

            buys[i] = 0

        yield from generate_buys(0, cash_after_sales)


def generate_stage2_actions_reduced(assets, cash):
    required_buys = []
    sell_limits = []
    for i in range(3):
        deficit = MINIMUM[i] - assets[i]
        required = max(0, ceil((deficit - EPS) / PACKAGE[i]))
        required_buys.append(required)
        if required:
            sell_limits.append(0)
        else:
            sell_limits.append(
                max(0, floor((assets[i] - MINIMUM[i] + EPS) / PACKAGE[i])))

    required_buys = tuple(required_buys)
    required_cost = sum(
        required_buys[i] * (PACKAGE[i] + FEE[i])
        for i in range(3)
    )

    if cash + EPS >= required_cost:
        sell_ranges = (
            range(sell_limits[0] + 1),
            range(1),
            range(1),
        )
    else:
        sell_ranges = tuple(
            range(limit + 1)
            for limit in sell_limits
        )

    for sells in product(*sell_ranges):
        cash_after_sales = cash + sum(
            sells[i] * (PACKAGE[i] - FEE[i])
            for i in range(3)
        )
        if cash_after_sales + EPS < required_cost:
            continue

        buys = required_buys
        action = tuple(buys[i] - sells[i] for i in range(3))
        assets_after = tuple(
            assets[i] - sells[i] * PACKAGE[i] + buys[i] * PACKAGE[i]
            for i in range(3)
        )
        cash_after = cash_after_sales - required_cost

        if check_state(assets_after, cash_after):
            yield action, assets_after, cash_after


def terminal_action(assets, cash):
    expected_factors = tuple(
        sum(PROB[2][j] * STAGE[2][j][i] for j in range(N_SCENARIOS))
        for i in range(3)
    )
    marginal_buy = tuple(
        PACKAGE[i] * (expected_factors[i] - 1) - FEE[i]
        for i in range(3)
    )

    marginal_sell = tuple(
        PACKAGE[i] * (1 - expected_factors[i]) - FEE[i]
        for i in range(3)
    )

    assert all(x < 0 for x in marginal_buy), (
        "Обнаружена необязательная покупка с положительной выгодой."
    )
    assert all(x < 0 for x in marginal_sell), (
        "Обнаружена необязательная продажа с положительной выгодой."
    )
    required_buys = []
    sell_limits = []
    for i in range(3):
        deficit = MINIMUM[i] - assets[i]
        required_buys.append(max(0, ceil((deficit - EPS) / PACKAGE[i])))

        if required_buys[i] > 0:
            sell_limits.append(0)
        else:
            sell_limits.append( max(0, floor((assets[i] - MINIMUM[i] + EPS) / PACKAGE[i] )))

    required_buys = tuple(required_buys)
    required_cost = sum(
        required_buys[i] * (PACKAGE[i] + FEE[i])
        for i in range(3)
    )

    if cash + EPS >= required_cost:
        best_action = required_buys
        assets_after, cash_after = apply_action(assets, cash, best_action)
        best_value = sum(
            assets_after[i] * expected_factors[i]
            for i in range(3)
        ) + cash_after
    else:
        best_value = float("-inf")
        best_action = None

        for sells in product(
            *(range(limit + 1) for limit in sell_limits)
        ):
            buys = required_buys

            assets_after = tuple(
                assets[i] - sells[i] * PACKAGE[i] + buys[i] * PACKAGE[i]
                for i in range(3)
            )

            cash_after = cash
            for i in range(3):
                cash_after += sells[i] * (PACKAGE[i] - FEE[i])
                cash_after -= buys[i] * (PACKAGE[i] + FEE[i])

            if cash_after < -EPS:
                continue

            action = tuple(buys[i] - sells[i] for i in range(3))
            value = sum(
                assets_after[i] * expected_factors[i]
                for i in range(3)
            ) + cash_after

            if value > best_value + EPS:
                best_value = value
                best_action = action

    if best_action is None:
        return None

    assets_after, cash_after = apply_action(assets, cash, best_action)
    return best_action, assets_after, cash_after, best_value

def audit_terminal_action(assets, cash):
    expected_factors = tuple(
        sum(PROB[2][j] * STAGE[2][j][i] for j in range(N_SCENARIOS))
        for i in range(3)
    )

    best_value = float("-inf")
    best_action = None
    checked = 0

    for action, assets_after, cash_after in generate_actions(assets, cash):
        if not check_state(assets_after, cash_after):
            continue

        checked += 1
        value = (
            sum(
                assets_after[i] * expected_factors[i]
                for i in range(3)
            )
            + cash_after
        )

        if value > best_value + EPS:
            best_value = value
            best_action = action

    restricted = terminal_action(assets, cash)

    if restricted is None:
        if best_action is not None:
            raise AssertionError("Полный перебор нашёл допустимое действие.")
        return checked

    if best_action is None:
        raise AssertionError("Полный перебор не нашёл допустимого действия.")

    if abs(best_value - restricted[3]) > 1e-6:
        raise AssertionError(
            f"terminal_action не совпадает с полным перебором: "
            f"{restricted[3]:.9f} против {best_value:.9f}"
        )

    return checked


@lru_cache(maxsize=None)
def bellman(stage, assets, cash):
    assets = tuple(assets)
    cash = float(cash)
    if stage == N_STAGES - 1:
        terminal = terminal_action(assets, cash)
        if terminal is None:
            raise RuntimeError("На последнем этапе нет допустимого управления.")

        action, assets_after, cash_after, expected_final = terminal
        return expected_final, action

    best_value = float("-inf")
    best_action = None

    action_generator = (
        generate_actions(assets, cash)
        if stage == 0
        else generate_stage2_actions_reduced(assets, cash))

    for action, assets_after, cash_after in action_generator:
        expected_value = 0.0

        for scenario in range(N_SCENARIOS):
            next_assets = apply_market(assets_after, scenario, stage)
            next_assets, next_cash = normalize_state(next_assets, cash_after)

            next_value, _ = bellman( stage + 1,next_assets,next_cash)
            expected_value += PROB[stage][scenario] * next_value

        if expected_value > best_value + EPS:
            best_value = expected_value
            best_action = action

    if best_action is None:
        raise RuntimeError(f"Не найдено допустимое управление на этапе {stage + 1}.")

    return best_value, best_action



def audit_stage2_on_optimal_path(first_action):
    assets_after_first, cash_after_first = apply_action( INITIAL_ASSETS, INITIAL_CASH, first_action)
    results = []

    for scenario1 in range(N_SCENARIOS):
        assets2 = apply_market(assets_after_first, scenario1, 0)
        assets2, cash2 = normalize_state(assets2, cash_after_first)

        full_best_value = float("-inf")
        full_best_action = None
        checked_actions = 0

        for action, assets_after_trade, cash_after_trade in generate_actions(assets2, cash2):
            checked_actions += 1
            expected_value = 0.0
            feasible = True

            for scenario2 in range(N_SCENARIOS):
                assets3 = apply_market(assets_after_trade, scenario2, 1)
                assets3, cash3 = normalize_state(assets3, cash_after_trade)
                terminal = terminal_action(assets3, cash3)
                if terminal is None:
                    feasible = False
                    break
                expected_value += PROB[1][scenario2] * terminal[3]

            if feasible and expected_value > full_best_value + EPS:
                full_best_value = expected_value
                full_best_action = action

        pruned_value = float("-inf")
        pruned_action = None
        reduced_actions_checked = 0

        for action, assets_after_trade, cash_after_trade in generate_stage2_actions_reduced(
                assets2, cash2
        ):
            reduced_actions_checked += 1
            expected_value = 0.0
            feasible = True

            for scenario2 in range(N_SCENARIOS):
                assets3 = apply_market(assets_after_trade, scenario2, 1)
                assets3, cash3 = normalize_state(assets3, cash_after_trade)

                terminal = terminal_action(assets3, cash3)
                if terminal is None:
                    feasible = False
                    break

                expected_value += PROB[1][scenario2] * terminal[3]

            if feasible and expected_value > pruned_value + EPS:
                pruned_value = expected_value
                pruned_action = action

        if abs(full_best_value - pruned_value) > 1e-6:
            raise AssertionError(
                "Отсечение второго этапа изменило результат на ветви "
                f"{SCENARIO_NAMES[scenario1]}: полный перебор="
                f"{full_best_value:.9f}, сокращенный="
                f"{pruned_value:.9f}."
            )

        results.append({
            "scenario": SCENARIO_NAMES[scenario1],
            "actions_checked": checked_actions,
            "reduced_actions_checked": reduced_actions_checked,
            "full_value": full_best_value,
            "full_action": full_best_action,
            "pruned_value": pruned_value,
            "pruned_action": pruned_action,
        })

    return results


def audit_stage2_on_all_reachable_states():
    checked_states = 0
    checked_full_actions = 0
    checked_reduced_actions = 0

    initial_assets, initial_cash = normalize_state(
        INITIAL_ASSETS, INITIAL_CASH
    )

    reachable_states = set()

    for first_action, assets_after, cash_after in generate_actions(
        initial_assets, initial_cash
    ):
        for scenario1 in range(N_SCENARIOS):
            assets2 = apply_market(assets_after, scenario1, 0)
            assets2, cash2 = normalize_state(assets2, cash_after)

            reachable_states.add((assets2, cash2))

    print(
        "Уникальных достижимых состояний второго этапа:",
        len(reachable_states)
    )


    for assets2, cash2 in reachable_states:
        full_best_value = float("-inf")
        reduced_best_value = float("-inf")

        for action, assets_trade, cash_trade in generate_actions(
            assets2, cash2
        ):
            checked_full_actions += 1
            expected_value = 0.0

            for scenario2 in range(N_SCENARIOS):
                assets3 = apply_market(assets_trade, scenario2, 1)
                assets3, cash3 = normalize_state(
                    assets3, cash_trade
                )
                terminal = terminal_action(assets3, cash3)

                if terminal is None:
                    break

                expected_value += (
                    PROB[1][scenario2] * terminal[3]
                )
            else:
                full_best_value = max(
                    full_best_value, expected_value
                )

        for action, assets_trade, cash_trade in (
            generate_stage2_actions_reduced(assets2, cash2)
        ):
            checked_reduced_actions += 1
            expected_value = 0.0

            for scenario2 in range(N_SCENARIOS):
                assets3 = apply_market(assets_trade, scenario2, 1)
                assets3, cash3 = normalize_state(
                    assets3, cash_trade
                )
                terminal = terminal_action(assets3, cash3)

                if terminal is None:
                    break

                expected_value += (
                    PROB[1][scenario2] * terminal[3]
                )
            else:
                reduced_best_value = max(
                    reduced_best_value, expected_value
                )

        if full_best_value == float("-inf"):
            if reduced_best_value != float("-inf"):
                raise AssertionError(
                    "Сокращённый перебор нашёл план, "
                    "которого нет в полном переборе."
                )

            raise AssertionError(
                "Для достижимого состояния не найден "
                "допустимый план на оставшиеся этапы: "
                f"активы={assets2}, деньги={cash2}"
            )

        if reduced_best_value == float("-inf"):
            raise AssertionError(
                "Сокращённый перебор не нашёл допустимого плана: "
                f"активы={assets2}, деньги={cash2}"
            )

        if abs(full_best_value - reduced_best_value) > 1e-6:
            raise AssertionError(
                "Сокращение изменило оптимальное значение: "
                f"активы={assets2}, деньги={cash2}, "
                f"полный перебор={full_best_value:.9f}, "
                f"сокращённый={reduced_best_value:.9f}"
            )

        checked_states += 1

    return (
        checked_states,
        checked_full_actions,
        checked_reduced_actions,
    )
def audit_terminal_on_optimal_path(first_action):
    assets_after_first, cash_after_first = apply_action(
        INITIAL_ASSETS, INITIAL_CASH, first_action
    )

    checked_states = 0

    for scenario1 in range(N_SCENARIOS):
        assets2 = apply_market(assets_after_first, scenario1, 0)
        assets2, cash2 = normalize_state(assets2, cash_after_first)

        _, action2 = bellman(1, assets2, cash2)
        assets_after_second, cash_after_second = apply_action(
            assets2, cash2, action2
        )

        for scenario2 in range(N_SCENARIOS):
            assets3 = apply_market(assets_after_second, scenario2, 1)
            assets3, cash3 = normalize_state(
                assets3, cash_after_second
            )

            checked_states += audit_terminal_action(assets3, cash3)

    return checked_states

def action_text(action):
    operations = []
    for i, count in enumerate(action):
        if count > 0:
            operations.append(f"купить {ASSET_NAMES[i]}: {count} пак.")
        elif count < 0:
            operations.append(f"продать {ASSET_NAMES[i]}: {-count} пак.")
    return "; ".join(operations) if operations else "сделки не совершать"


def commission_for(action):
    return sum(abs(action[i]) * FEE[i] for i in range(3))


def restore_strategy():
    nodes = []
    leaves = []

    def walk(stage, history, assets, cash, probability_prefix,
             accumulated_commission, operation_history):
        assets, cash = normalize_state(assets, cash)
        value, action = bellman(stage, assets, cash)
        assets_after, cash_after = apply_action(assets, cash, action)

        if not check_state(assets_after, cash_after):
            raise AssertionError("Нарушено ограничение после сделки.")

        current_commission = commission_for(action)
        new_commission = accumulated_commission + current_commission

        new_operations = operation_history
        if action != (0, 0, 0):
            new_operations += (f"Этап {stage + 1}: {action_text(action)}",)

        nodes.append({
            "stage": stage + 1,
            "history": history,
            "assets_before": assets,
            "cash_before": cash,
            "action": action,
            "action_text": action_text(action),
            "assets_after": assets_after,
            "cash_after": cash_after,
            "commission": current_commission,
            "bellman_value": value,})

        for scenario in range(N_SCENARIOS):
            next_assets = apply_market(assets_after, scenario, stage)
            probability = probability_prefix * PROB[stage][scenario]
            next_history = history + (scenario,)

            if stage < N_STAGES - 1:
                walk(stage + 1,next_history,next_assets,cash_after,probability,new_commission, new_operations,
                )
            else:
                final_capital = sum(next_assets) + cash_after
                net_income = final_capital - (sum(INITIAL_ASSETS) + INITIAL_CASH)
                leaves.append({
                    "history": next_history,
                    "probability": probability,
                    "operations": " | ".join(new_operations) or "нет",
                    "commission": new_commission,
                    "final_assets": next_assets,
                    "final_cash": cash_after,
                    "final_capital": final_capital,
                    "net_income": net_income,
                    "return_pct": net_income / (
                        sum(INITIAL_ASSETS) + INITIAL_CASH) * 100.0,
                })

    walk(0, (), INITIAL_ASSETS, INITIAL_CASH,1.0, 0.0, ())
    return nodes, leaves


def save_tree_csv(leaves):
    filename = "tree_outcomes_bellman.csv"

    fieldnames = [
        "Сценарий 1",
        "Сценарий 2",
        "Сценарий 3",
        "Вероятность",
        "Операции",
        "Комиссии",
        "ЦБ1",
        "ЦБ2",
        "Депозит",
        "Свободные средства",
        "Конечный капитал",
        "Чистый доход",
        "Доходность, %",]

    with open(filename, "w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()

        for leaf in leaves:
            writer.writerow({
                "Сценарий 1": SCENARIO_NAMES[leaf["history"][0]],
                "Сценарий 2": SCENARIO_NAMES[leaf["history"][1]],
                "Сценарий 3": SCENARIO_NAMES[leaf["history"][2]],
                "Вероятность": leaf["probability"],
                "Операции": leaf["operations"],
                "Комиссии": leaf["commission"],
                "ЦБ1": leaf["final_assets"][0],
                "ЦБ2": leaf["final_assets"][1],
                "Депозит": leaf["final_assets"][2],
                "Свободные средства": leaf["final_cash"],
                "Конечный капитал": leaf["final_capital"],
                "Чистый доход": leaf["net_income"],
                "Доходность, %": leaf["return_pct"],
            })

    return filename


def test_tied_optima():
    candidates = [(100.0, (0, 0, 0)),(100.0, (1, 0, 0)),]

    best_value = float("-inf")
    best_action = None

    for value, action in candidates:
        if value > best_value + EPS:
            best_value = value
            best_action = action

    assert best_value == 100.0
    assert best_action == (0, 0, 0)

    print("Тест одинаковых оптимальных значений: успешно")


def run_tests(nodes, leaves, bellman_value):
    test_results = []
    test_tied_optima()
    assets, cash = apply_action(
        INITIAL_ASSETS, INITIAL_CASH, (1, 0, 0)
    )

    expected_assets = (125.0, 800.0, 400.0)
    expected_cash = 574.0

    passed = (
        all(abs(assets[i] - expected_assets[i]) < 1e-8
            for i in range(3))
        and abs(cash - expected_cash) < 1e-8
    )

    test_results.append((
        "Покупка одного пакета ЦБ1",
        "Активы=(100, 800, 400), деньги=600, действие=(1, 0, 0)",
        "Активы=(125, 800, 400), деньги=574",
        f"Активы={assets}, деньги={cash}",
        passed
    ))

    assets, cash = apply_action(
        INITIAL_ASSETS, INITIAL_CASH, (-1, 0, 0)
    )

    expected_assets = (75.0, 800.0, 400.0)
    expected_cash = 624.0

    passed = (
        all(abs(assets[i] - expected_assets[i]) < 1e-8
            for i in range(3))
        and abs(cash - expected_cash) < 1e-8
    )

    test_results.append((
        "Продажа одного пакета ЦБ1",
        "Активы=(100, 800, 400), деньги=600, действие=(-1, 0, 0)",
        "Активы=(75, 800, 400), деньги=624",
        f"Активы={assets}, деньги={cash}",
        passed
    ))

    zero_assets = (0.0, 0.0, 0.0)
    zero_cash = 371.0

    actions = list(generate_actions(zero_assets, zero_cash))
    terminal = terminal_action(zero_assets, zero_cash)

    expected_action = (2, 1, 1)

    passed = (
        terminal is not None
        and terminal[0] == expected_action
        and check_state(terminal[1], terminal[2])
        and abs(terminal[2]) < 1e-8
    )

    test_results.append((
        "Нулевой портфель",
        "Активы=(0, 0, 0), деньги=371",
        "Действие=(2, 1, 1), остаток денег=0",
        f"Действие={None if terminal is None else terminal[0]}, "
        f"допустимых действий={len(actions)}",
        passed
    ))

    minimum_assets = MINIMUM
    minimum_cash = 0.0

    terminal = terminal_action(minimum_assets, minimum_cash)

    passed = (
        terminal is not None
        and terminal[0] == (0, 0, 0)
        and check_state(terminal[1], terminal[2])
    )

    test_results.append((
        "Отсутствие необходимости в сделках",
        "Активы=(30, 150, 100), деньги=0",
        "Действие=(0, 0, 0)",
        f"Действие={None if terminal is None else terminal[0]}",
        passed
    ))

    small_assets = (55.0, 150.0, 100.0)
    small_cash = 0.0

    expected_factors = tuple(
        sum(PROB[2][j] * STAGE[2][j][i] for j in range(N_SCENARIOS))
        for i in range(3)
    )

    full_results = []

    for action, assets_after, cash_after in generate_actions(
            small_assets, small_cash
    ):
        value = (
                sum(
                    assets_after[i] * expected_factors[i]
                    for i in range(3)
                )
                + cash_after
        )
        full_results.append((value, action))

    full_best_value, full_best_action = max(
        full_results, key=lambda item: item[0]
    )

    terminal = terminal_action(small_assets, small_cash)

    passed = (
            terminal is not None
            and abs(terminal[3] - full_best_value) < 1e-8
            and terminal[0] == full_best_action
            and full_best_action == (0, 0, 0)
            and abs(full_best_value - 314.5) < 1e-8
    )

    test_results.append((
        "Полный перебор на малом примере",
        "Активы=(55, 150, 100), деньги=0",
        "Оптимальное действие=(0, 0, 0), значение=314.5",
        f"Действие={terminal[0] if terminal else None}, "
        f"значение={terminal[3] if terminal else None}; "
        f"полный перебор={full_best_value}",
        passed
    ))

    market_assets = (30.0, 150.0, 100.0)

    changed_assets = apply_market(
        market_assets, 1, 1
    )

    expected_market_assets = (31.5, 150.0, 100.0)

    passed = all(
        abs(changed_assets[i] - expected_market_assets[i]) < 1e-8
        for i in range(3)
    )

    test_results.append((
        "Рыночные множители, равные 1",
        "Активы=(30, 150, 100), этап=2, нейтральный сценарий",
        "Активы=(31.5, 150, 100)",
        f"Активы={changed_assets}",
        passed))


    for name, input_data, expected, obtained, passed in test_results:
        print(f"\nТест: {name}")
        print(f"Входные данные: {input_data}")
        print(f"Ожидаемый результат: {expected}")
        print(f"Полученный результат: {obtained}")
        print(f"Результат теста: {'успешно ' if passed else 'ошибка'}")

        assert passed, f"Не пройден тест: {name}"

    print("\nВсе дополнительные тесты пройдены.")

    assert len(nodes) == 13
    assert len(leaves) == 27

    probability_sum = sum(x["probability"] for x in leaves)

    assert abs(probability_sum - 1.0) < 1e-8

    for node in nodes:
        assert check_state(node["assets_after"], node["cash_after"] )
        assert all(isinstance(x, int) for x in node["action"])

    expected_by_tree = sum(x["probability"] * x["final_capital"]
        for x in leaves)

    assert abs(expected_by_tree - bellman_value) < 1e-5

    return probability_sum, expected_by_tree

def measure_memory():
    tracemalloc.start()

    bellman.cache_clear()

    bellman(0,INITIAL_ASSETS,INITIAL_CASH)

    current, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    bellman.cache_clear()

    print(f"Текущая память: {current / 1024:.2f} КБ")
    print(f"Пиковая память: {peak / 1024:.2f} КБ")


def main():
    start = perf_counter()

    initial_capital = sum(INITIAL_ASSETS) + INITIAL_CASH
    for probabilities in PROB:
        assert abs(sum(probabilities) - 1.0) < 1e-10

    initial_assets, initial_cash = normalize_state(INITIAL_ASSETS, INITIAL_CASH)
    expected_capital, first_action = bellman(0, initial_assets, initial_cash)

    audit_results = audit_stage2_on_optimal_path(first_action)

    all_states_results = audit_stage2_on_all_reachable_states()

    print("\nПроверка сокращения на всех достижимых состояниях:")
    print("Количество проверенных состояний:", all_states_results[0])
    print("Действий полного перебора:", all_states_results[1])
    print("Действий сокращённого перебора:", all_states_results[2])

    terminal_checks = audit_terminal_on_optimal_path(first_action)
    print("Проверено допустимых действий на последнем этапе:",terminal_checks )
    nodes, leaves = restore_strategy()

    probability_sum, expected_by_tree = run_tests(nodes, leaves, expected_capital)

    expected_income = expected_capital - initial_capital
    expected_return = expected_income / initial_capital * 100.0
    loss_probability = sum(
        x["probability"] for x in leaves
        if x["net_income"] < -EPS)
    min_income = min(x["net_income"] for x in leaves)
    max_income = max(x["net_income"] for x in leaves)

    print(f"Начальный капитал: {initial_capital:.6f} д.е.")
    print(f"Первое оптимальное действие: {action_text(first_action)}")
    for item in audit_results:
        print(
            f"  После сценария '{item['scenario']}': "
            f"сокращённый перебор = {item['reduced_actions_checked']}; "
            f"проверено действий полного перебора = {item['actions_checked']}; "
            f"полное и сокращенное значения = {item['full_value']:.6f}; "
            f"действия совпали = {item['full_action'] == item['pruned_action']}" )
    print("Оптимальная стратегия")

    for node in nodes:
        history = (
            "Начальное состояние"
            if not node["history"]
            else " → ".join(SCENARIO_NAMES[x] for x in node["history"])
        )
        print(f"\nЭтап {node['stage']}: {history}")
        print(
            "До сделки: активы="
            f"{tuple(round(x, 4) for x in node['assets_before'])}, "
            f"свободные средства={node['cash_before']:.2f}"
        )
        print(f"Действие: {node['action_text']}")
        print(
            "После сделки: активы="
            f"{tuple(round(x, 4) for x in node['assets_after'])}, "
            f"свободные средства={node['cash_after']:.2f}"
        )
        print(f"Комиссия: {node['commission']:.2f} д.е.")
        print(f"Значение функции Беллмана: {node['bellman_value']:.6f}")


    print("Конечные исходы")

    for number, leaf in enumerate(leaves, 1):
        history = " → ".join(
            SCENARIO_NAMES[x] for x in leaf["history"]
        )
        print(
            f"{number:02d}. {history}; "
            f"P={leaf['probability']:.4f}; "
            f"комиссии={leaf['commission']:.2f}; "
            f"капитал={leaf['final_capital']:.4f}; "
            f"доход={leaf['net_income']:.4f}; "
            f"доходность={leaf['return_pct']:.4f}%")


    print(f"Начальный капитал: {initial_capital:.6f} д.е.")
    print(f"Ожидаемый конечный капитал: {expected_capital:.6f} д.е.")
    print(f"Ожидаемый чистый доход: {expected_income:.6f} д.е.")
    print(f"Ожидаемая доходность: {expected_return:.6f} %")
    print(f"Вероятность убытка:  {loss_probability:.6f} ({loss_probability * 100:.2f} %)")
    print(f"Минимальный доход:  {min_income:.6f} д.е.")
    print(f"Максимальный доход:  {max_income:.6f} д.е.")
    print(f"Сумма вероятностей исходов:{probability_sum:.6f}")
    print(f"Проверка по дереву:{expected_by_tree:.6f} д.е.")

    csv_file = save_tree_csv(leaves)
    print(f"\nТаблица дерева сохранена: {csv_file}")

    audit_passed = True

    for item in audit_results:
        value_matches = abs(
            item["full_value"] - item["pruned_value"]
        ) < 1e-6

        action_matches = (
                item["full_action"] == item["pruned_action"]
        )

        if not value_matches:
            audit_passed = False

        print(
            f"{item['scenario']}: "
            f"полный перебор = {item['full_value']:.6f}; "
            f"сокращенный перебор = {item['pruned_value']:.6f}; "
            f"значения совпадают = {value_matches}; "
            f"действия совпадают = {action_matches}; "
            f"полный перебор проверил {item['actions_checked']} действий; "
            f"сокращенный — {item['reduced_actions_checked']}."
        )

    elapsed = perf_counter() - start

    print(f"Время полного выполнения: {elapsed:.4f} сек.")
    measure_memory()
if __name__ == "__main__":
    main()

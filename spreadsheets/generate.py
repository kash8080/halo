"""Seeded schedules with independent numeric projections and single-cell defects."""

from itertools import combinations, permutations, product
from random import Random
from string import ascii_uppercase

from spreadsheets.projects import Project

VERSION = 2
_CATEGORIES = ("monthly", "sign", "range", "anchor", "cross_sheet", "clean")
_LAYOUTS = {
    "train": (
        "Loan",
        "Month",
        ("Opening debt", "Interest", "Closing debt"),
        "Repayment",
        "Total interest",
        "Roll opening debt forward after each repayment. Compute simple interest on each opening "
        "balance at the contract rate. Accumulate interest separately until the end of the loan.",
        "The loan settles after the last scheduled repayment. Charge one month of simple "
        "contract interest on each opening debt. Interest never compounds.",
    ),
    "timing": (
        "Savings",
        "Month",
        ("Earnings", "Change", "End balance"),
        "Withdrawal",
        "Total earnings",
        "Credit simple interest on the start of each month at the contract rate, then deduct the "
        "scheduled withdrawal. Carry the entire end balance forward.",
        "Reconcile the savings account using the listed withdrawals. Each month starts with last "
        "month’s closing funds and earns one month of contract interest before withdrawal.",
    ),
    "dev": (
        "Factory",
        "Line",
        ("Overhead", "Contribution", "Profit"),
        "Direct cost",
        "Operating profit",
        "For each line, deduct direct cost from Plan sales to get contribution. Allow one month "
        "of overhead on Plan equipment value at the contract rate to determine profit.",
        "Review plant profits using Plan equipment and sales. Sales less direct costs contribute toward overhead, "
        "which equals one month of the contract charge on each line’s equipment value.",
    ),
    "final": (
        "Leases",
        "Unit",
        ("Gross rent", "After reserve", "Distribution"),
        "Service fee",
        "Total distributed",
        "Each property earns one month of gross rent at the contract yield on Plan property value. Set "
        "aside the reserve fraction of rent before paying the service fee. Distribute the rest.",
        "Check lease distributions using Plan property values. Use one month of the contract return "
        "on each property, hold back the reserve fraction, then deduct that unit’s service fee.",
    ),
}


def _layout(split, seed, index):
    options = list(product((True, False), range(3, 6), permutations((1, 2, 3)), ("plain", "running", "average")))
    block, offset = divmod(index, len(options))
    Random(f"{split}-{seed}-layout-{block}").shuffle(options)
    return options[offset]


def _project_values(split, inputs, rows, total, check, summaries, mode, window, signs):
    running = 0.0
    balance = inputs["Terms!B5"] if split in ("train", "timing") else None
    outputs = {total: 0.0}
    for i, (a, b, c, source, rate_cell, annual) in enumerate(rows, 2):
        cost = signs[source] * inputs[f"{source}!B{i}"]
        rate = inputs[rate_cell] / 12 if annual else inputs[rate_cell]
        if split == "train":
            outputs[a], outputs[b] = balance, balance * rate
            amount = outputs[b]
            balance -= cost
            outputs[c] = balance
        elif split == "timing":
            outputs[a] = balance * rate
            outputs[b] = outputs[a] - cost
            amount = outputs[a]
            balance = balance * (1 + rate) - cost
            outputs[c] = balance
        elif split == "dev":
            outputs[a] = inputs[f"Plan!C{i}"] * rate
            outputs[b] = inputs[f"Plan!D{i}"] - cost
            outputs[c] = outputs[b] - outputs[a]
            amount = outputs[c]
        else:
            outputs[a] = inputs[f"Plan!C{i}"] * rate
            outputs[b] = outputs[a] * (1 - inputs["Terms!B6"])
            outputs[c] = outputs[b] - cost
            amount = outputs[c]
        running += amount
        if window[0] <= i - 1 <= window[1]:
            outputs[total] += amount
        if summaries:
            outputs[summaries[i - 2]] = running / (i - 1) if mode == "average" else running
    outputs[check] = running - outputs[total]
    return outputs


def _quote(column, tier, annual, rng):
    ref = rng.choice((f"${column}${tier}", f"${column}{tier}", f"{column}${tier}"))
    return f"Terms!{ref}" + ("/12" if annual else "")


def _subtotal(rows, column, first, last):
    return f"=SUM({rows[first - 1][column]}:{rows[last - 1][column].split('!')[1]})"


def _mutate(split, category, cells, rows, column, total, window, rng):
    if category == "clean":
        return {}
    if category == "range":
        first, last = window
        options = [
            pair
            for pair in combinations(range(1, len(rows) + 1), 2)
            if abs(pair[0] - first) + abs(pair[1] - last) == 1
        ]
        left, right = rng.choice(options)
        bad = _subtotal(rows, column, left, right)
        key = total
    else:
        *metrics, source, rate_cell, annual = rng.choice(rows)
        if category in ("monthly", "anchor"):
            key = metrics[1 if split == "train" else 0]
            if category == "monthly":
                bad = cells[key].removesuffix("/12") if annual else cells[key] + "/12"
            else:
                # A copied formula drifts into the neighbouring contract tier.
                col, tier = rate_cell[-2:]
                bad = cells[key].partition("*")[0] + "*" + _quote(col, "3" if tier == "2" else "2", annual, rng)
        else:
            key = next(k for k in metrics if f"{source}!B" in cells[k])
            if category == "sign":
                bad = cells[key].translate(str.maketrans("+-", "-+"))
            else:
                bad = cells[key].replace(f"{source}!B", "Prior!B" if source == "Plan" else "Plan!B")
    correct, cells[key] = cells[key], bad
    return {key: correct}


def generate(split: str, seed: int, index: int) -> Project:
    """Choose a layout and build the correct schedule before sampling a defect."""
    if split not in _LAYOUTS or index < 0:
        raise ValueError("Use train, timing, dev or final and a nonnegative project index")
    name, unit, labels, expense, subtotal, *instructions = _LAYOUTS[split]
    project_id = f"{split}-{seed}-{index}"
    rng = Random(project_id)
    horizontal, count, order, mode = _layout(split, seed, index)
    window = rng.choice(list(combinations(range(1, count + 1), 2)))
    first, last = window
    instruction = (
        f"{rng.choice(instructions)} Each {unit.lower()} lists the source for {expense.lower()}, "
        f"contract tier and quote frequency. Deduct each {expense.lower()} as its sheet records it. "
        f"A sheet marked entered negative lists them as negative numbers, and an amount with the "
        f"opposite sign is a credit. Report {subtotal.lower()} for {unit.lower()}s "
        f"{first} through {last} inclusive. Running figures start at 1."
    )
    orientation = "columns" if horizontal else "rows"
    family = f"{name}-{orientation}-{count}-{''.join(map(str, order))}-{mode}"

    def address(period, field):
        if split == "timing":
            period = (period + 2) % (count + 3)
        x, y = (period, field) if horizontal else (field, period)
        return f"{name}!{ascii_uppercase[x]}{y + 1}"

    cells = {
        "Terms!A1": "Tier",
        "Terms!A2": "Silver",
        "Terms!A3": "Gold",
        "Plan!A1": unit,
        "Prior!A1": unit,
        address(0, 0): f"{unit} / source / tier / frequency",
    }
    cells["Terms!B1"], cells["Terms!C1"] = rng.sample(["Annual", "Monthly"], 2)
    rates = {}
    for column in "BC":
        scale = 1000 if cells[f"Terms!{column}1"] == "Annual" else 12000
        for tier, quote in enumerate(rng.sample(range(40, 111), 2), 2):
            rates[f"Terms!{column}{tier}"] = quote / scale
    cells.update(rates)
    if split in ("train", "timing"):
        cells.update({"Terms!A5": "Starting balance", "Terms!B5": rng.randrange(80000, 200000)})
    if split == "final":
        cells.update({"Terms!A6": "Reserve fraction", "Terms!B6": rng.randint(5, 20) / 100})
    if split in ("dev", "final"):
        cells["Plan!C1"] = "Equipment value" if split == "dev" else "Property value"
    if split == "dev":
        cells["Plan!D1"] = "Sales"

    for field, label in zip(order, labels, strict=True):
        cells[address(0, field)] = label
    # Each source sheet states its own convention, so a plus sign is legitimate in some workbooks.
    signs = {sheet: rng.choice((1, -1)) for sheet in ("Plan", "Prior")}
    for sheet, sign in signs.items():
        cells[f"{sheet}!B1"] = expense + (", entered negative" if sign < 0 else "")
    rows = []
    opening = "Terms!B5"
    for period in range(1, count + 1):
        i = period + 1
        a, b, c = (address(period, field) for field in order)
        source = rng.choice(("Plan", "Prior"))
        rate_cell = rng.choice(list(rates))
        col, tier = rate_cell[-2:]
        frequency = cells[f"Terms!{col}1"]
        annual = frequency == "Annual"
        rows.append((a, b, c, source, rate_cell, annual))
        cells[address(period, 0)] = f"{period} / {source} / {cells[f'Terms!A{tier}']} / {frequency}"
        cells[f"Plan!A{i}"] = cells[f"Prior!A{i}"] = period
        planned, prior = rng.sample(range(120, 751), 2)
        cells[f"Plan!B{i}"], cells[f"Prior!B{i}"] = signs["Plan"] * planned, signs["Prior"] * prior
        cost = ("-" if signs[source] > 0 else "+") + f"{source}!B{i}"
        rate = _quote(col, tier, annual, rng)
        if split in ("dev", "final"):
            cells[f"Plan!C{i}"] = rng.randint(300000, 900000)
        if split == "train":
            cells[a], cells[b], cells[c] = f"={opening}", f"={a}*{rate}", f"={a}{cost}"
        elif split == "timing":
            cells[a], cells[b], cells[c] = f"={opening}*{rate}", f"={a}{cost}", f"={opening}+{b}"
        elif split == "dev":
            cells[f"Plan!D{i}"] = rng.randint(9000, 14000)
            cells[a], cells[b], cells[c] = f"=Plan!C{i}*{rate}", f"=Plan!D{i}{cost}", f"={b}-{a}"
        else:
            cells[a] = f"=Plan!C{i}*{rate}"
            cells[b], cells[c] = f"={a}-{a}*Terms!$B$6", f"={b}{cost}"
        opening = c

    column = {"train": 1, "timing": 0, "dev": 2, "final": 2}[split]
    summaries = []
    if mode != "plain":
        cells[address(0, 4)] = (
            f"Running {subtotal.lower()}" if mode == "running" else f"Average {labels[column].lower()} to date"
        )
        for period in range(1, count + 1):
            key = address(period, 4)
            summaries.append(key)
            aggregate = _subtotal(rows, column, 1, period)
            cells[key] = aggregate if mode == "running" else f"{aggregate}/{period}"
    total, check = (address(count + offset, 1) for offset in (1, 2))
    cells[address(count + 1, 0)] = subtotal
    cells[total] = _subtotal(rows, column, first, last)
    cells[address(count + 2, 0)] = "Outside reporting window"
    cells[check] = f"{_subtotal(rows, column, 1, count)}-{total}"
    costs = {f"{row[3]}!B{i}": cells[f"{row[3]}!B{i}"] for i, row in enumerate(rows, 2)}
    changes = (
        # Every cost turns into a credit, which separates signed formulas from magnitudes.
        {**{k: v * 1.2 for k, v in rates.items()}, **{k: -0.9 * v for k, v in costs.items()}},
        {k: v * rng.uniform(0.4, 0.9) for k, v in rates.items()},
        {
            key: value * rng.uniform(1.01, 1.08)
            for key, value in cells.items()
            if key in costs or key.startswith(("Plan!C", "Plan!D")) and isinstance(value, int)
        },
    )
    if "Terms!B5" in cells:
        changes[0]["Terms!B5"] = cells["Terms!B5"] + rng.randint(1000, 5000)
    if "Terms!B6" in cells:
        changes[2]["Terms!B6"] = 0.25
    expected = tuple(
        _project_values(split, cells | change, rows, total, check, summaries, mode, window, signs)
        for change in ({}, *changes)
    )

    block, offset = divmod(index, len(_CATEGORIES))
    category = Random(f"{split}-{seed}-mutation-{block}").sample(_CATEGORIES, len(_CATEGORIES))[offset]
    repair = _mutate(split, category, cells, rows, column, total, window, rng)
    return Project(
        cells=cells,
        editable=tuple(cell for cell in expected[0] if cell != check and cell not in summaries),
        scenarios=changes,
        expected=expected,
        repair=repair,
        instruction=instruction,
        category=category,
        family=family,
        project_id=project_id,
    )

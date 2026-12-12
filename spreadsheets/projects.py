"""Independent expectations and a two-sheet loan control."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Project:
    cells: dict[str, str | float]
    editable: tuple[str, ...]
    scenarios: tuple[dict[str, float], ...]
    expected: tuple[dict[str, float], ...]
    repair: dict[str, str]
    instruction: str
    category: str
    family: str
    project_id: str


def loan() -> Project:
    inputs = {"Inputs!B1": 12000, "Inputs!B2": 0.10}
    scenarios = ({"Inputs!B2": 0.15}, {"Inputs!B1": 24000}, {"Inputs!B1": 6000})
    expected = []
    for change in ({}, *scenarios):
        values = inputs | change
        principal = values["Inputs!B1"]
        interest = principal * (values["Inputs!B2"] / 12)
        expected.append({"Debt!B1": principal, "Debt!B2": interest, "Debt!B3": principal + interest})
    return Project(
        cells={
            **inputs,
            "Inputs!A1": "Principal",
            "Inputs!A2": "Annual rate",
            "Debt!A1": "Draw",
            "Debt!B1": "=Inputs!B1",
            "Debt!A2": "Monthly interest",
            "Debt!B2": "=Inputs!B1*Inputs!B2",
            "Debt!A3": "Amount due",
            "Debt!B3": "=B1+B2",
        },
        editable=("Debt!B1", "Debt!B2"),
        scenarios=scenarios,
        expected=tuple(expected),
        repair={"Debt!B2": "=Inputs!B1*Inputs!B2/12"},
        instruction="Check the draw and one month of simple interest. Keep the amount due live.",
        category="monthly",
        family="control",
        project_id="loan",
    )

"""Counts the orders that come from known customers.

Looks customers up in a list, or in a set with ``--fast``.
"""

from __future__ import annotations

from collections.abc import Collection
import sys


def load_customers() -> list[int]:
    """Returns the known customer numbers."""
    return list(range(0, 900_000, 3))


def load_orders() -> list[int]:
    """Returns the customer number of each order."""
    return list(range(0, 900_000, 12_500))


def make_lookup(customers: list[int], fast: bool) -> Collection[int]:
    """Returns the customers in the form that is searched."""
    return set(customers) if fast else customers


def count_known(orders: list[int], customers: Collection[int]) -> int:
    """Counts the orders whose customer is known."""
    known = 0
    for customer in orders:
        if customer in customers:
            known += 1
    return known


def main(fast: bool) -> None:
    """Prints the number of orders from known customers."""
    lookup = make_lookup(load_customers(), fast)
    print(count_known(load_orders(), lookup), "orders from known customers")


if __name__ == "__main__":
    main(fast="--fast" in sys.argv[1:])

"""Classical ML catalog runtime: demo pipelines without neural networks.

Owned by the my_ml repository. Agents read catalog cards; this package only
runs the matching method on a tiny built-in dataset and writes metrics.
"""

from myml.registry import METHODS, get_method

__all__ = ["METHODS", "get_method"]

"""Import this in tests of the older rules: the fake scans in them are no bodies the trained networks know, so the networks
are left out (and nothing is said about it). The networks have their own tests: test_anatomy.py."""
from ribprint import anatomy

anatomy.look = lambda *a, **k: (None, None)

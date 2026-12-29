import unittest

from scripts.training_memory_preflight import check


class MemoryPreflightTests(unittest.TestCase):
    def snapshot(self,limit=49.7,used=20,available=17):
        return {"physical_gib":31.7,"available_gib":available,"commit_limit_gib":limit,"commit_used_gib":used}

    def test_free_ram_does_not_hide_insufficient_commit_capacity(self):
        with self.assertRaisesRegex(RuntimeError,"setup_training_pagefile.ps1"):
            check(self.snapshot(limit=33.7,available=17))

    def test_expanded_commit_capacity_keeps_the_original_runtime_guards(self):
        result=check(self.snapshot())
        self.assertEqual(result["status"],"passed")
        self.assertEqual(result["physical_ram_guard_gib"],4)
        self.assertEqual(result["commit_guard_fraction"],.90)

    def test_preflight_requires_headroom_in_addition_to_pagefile_capacity(self):
        for state in (self.snapshot(available=5),self.snapshot(used=43)):
            with self.assertRaisesRegex(RuntimeError,"headroom"):check(state)

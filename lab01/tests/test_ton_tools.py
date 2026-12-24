import unittest

from ton_tools import TonTools


class TonToolsTests(unittest.TestCase):
    def setUp(self):
        self.tools = TonTools()

    def test_sample_metadata(self):
        info = self.tools.get_sample_info()
        self.assertEqual(info["dataset_id"], "ton_demo")
        self.assertTrue(info["synthetic"])
        self.assertEqual(info["transaction_count"], 6)
        self.assertEqual(info["coverage_end_utc"], "2026-12-02T00:00:00Z")
        self.assertEqual(
            info["fields"],
            ["tx_id", "timestamp_utc", "sender", "recipient", "amount_nanoton"],
        )

    def test_interval_includes_start_and_excludes_end(self):
        periods = [
            ("2026-12-01T00:00:00Z", "2026-12-01T00:15:00Z", 2),
            ("2026-12-01T00:15:00Z", "2026-12-01T00:16:00Z", 1),
            ("2026-12-01T23:59:00Z", "2026-12-02T00:00:00Z", 1),
            ("2026-12-01T03:00:00Z", "2026-12-01T04:00:00Z", 0),
        ]
        for start, end, count in periods:
            with self.subTest(start=start, end=end):
                self.assertEqual(
                    self.tools.check_period(start, end),
                    {"status": "covered", "transaction_count": count},
                )

    def test_date_range_outside_coverage(self):
        periods = [
            ("2026-11-30T23:59:59Z", "2026-12-01T00:15:00Z"),
            ("2026-12-01T23:59:00Z", "2026-12-02T00:00:01Z"),
            ("2026-12-02T00:00:00Z", "2026-12-02T00:01:00Z"),
        ]
        for start, end in periods:
            with self.subTest(start=start, end=end):
                result = self.tools.check_period(start, end)
                self.assertEqual(result["status"], "outside_coverage")
                self.assertEqual(result["coverage_end_utc"], "2026-12-02T00:00:00Z")

    def test_empty_or_reversed_period(self):
        start = "2026-12-01T00:15:00Z"
        for end in ("2026-12-01T00:15:00Z", "2026-12-01T00:14:59Z"):
            with self.subTest(end=end):
                self.assertEqual(self.tools.check_period(start, end)["status"], "invalid_period")

    def test_valid_utc_offset_syntax(self):
        result = self.tools.check_period(
            "2026-12-01T00:00:00+00:00", "2026-12-01T00:15:00+00:00"
        )
        self.assertEqual(result["transaction_count"], 2)

    def test_invalid_dates_are_returned_as_tool_errors(self):
        invalid = (
            "2026-13-01T00:00:00Z",
            "2026-02-30T00:00:00Z",
            "2026-12-01T00:00:00",
            "2026-12-01T00:00:00+03:00",
            "2026-12-01",
            None,
        )
        for start in invalid:
            with self.subTest(start=start):
                result = self.tools.run(
                    "check_period", {"start_utc": start, "end_utc": "2026-12-01T00:15:00Z"}
                )
                self.assertEqual(result["status"], "invalid_date")

    def test_tool_allow_list_and_arguments(self):
        calls = [
            ("unknown", {}),
            ("get_sample_info", {"extra": True}),
            ("check_period", {"start_utc": "2026-12-01T00:00:00Z"}),
            ("check_period", {"start_utc": None, "end_utc": None, "extra": None}),
        ]
        for name, args in calls:
            with self.subTest(name=name, args=args):
                self.assertEqual(self.tools.run(name, args)["status"], "invalid_call")


if __name__ == "__main__":
    unittest.main()

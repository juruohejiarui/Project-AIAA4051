import unittest

from route_sampling import route_pools, verified_route


def row(qid, *, em=0, context="ctx"):
    return {"id": qid, "em": em, "visible_context_hash": context, "error": "", "provider_refusal": False}


class RouteTests(unittest.TestCase):
    def test_route_requires_supported_verbatim_evidence(self):
        proposal = {"target": "place", "steps": ["identify", "location"], "confidence": "high",
                    "quote": "Nashville is in Tennessee"}
        self.assertEqual(verified_route(proposal, "Nashville is in Tennessee."),
                         ("place", "identify", "location"))
        self.assertIsNone(verified_route(proposal, "Evidence unavailable."))
        self.assertIsNone(verified_route(dict(proposal, steps=["made_up"]), "Nashville is in Tennessee."))

    def test_distinct_routes_and_same_skill_observations(self):
        failures = [row(qid) for qid in "abcde"]
        own = [*failures, row("s", em=1)]
        other = [row("c", em=1), row("x", em=1)]
        locations = ("place", "location")
        lineage = ("person", "identify", "kinship")
        direct_role = ("person", "role")
        paths = {(qid, "ctx"): path for qid, path in
                 {"a": locations, "b": locations, "s": locations, "c": lineage, "d": lineage,
                  "e": direct_role, "x": direct_role}.items()}
        labels = {r["id"]: ("missing_hop", "high") for r in failures}
        pools, stats = route_pools(failures, labels, paths, own, [*own, *other], {"a"})
        self.assertEqual(pools["regression"], ["a"])
        self.assertEqual(pools["unstable"], ["b"])
        self.assertEqual(pools["gap"], ["c", "d"])
        self.assertTrue(stats["c"]["other_success_observed"])
        self.assertEqual(stats["e"]["pool"], "ordinary")

    def test_gap_needs_distinct_failed_questions(self):
        failure = row("a")
        pools, _ = route_pools([failure], {"a": ("missing_hop", "high")},
                                {("a", "ctx"): ("person", "kinship")}, [failure, failure], [], set())
        self.assertFalse(pools["gap"])

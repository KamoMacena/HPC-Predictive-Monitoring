"""Synthetic tests for Stage 5. These validate logic, not model accuracy on the cluster."""
from __future__ import annotations

import importlib
import json
import os
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

import stage5_core as core


class TestStage5Core(unittest.TestCase):
    def test_slurm_nodelist_expansion(self):
        self.assertEqual(core.split_nodes("compute[001-003]"), ["compute001", "compute002", "compute003"])
        self.assertEqual(core.split_nodes("headnode,compute[001,003]"), ["headnode", "compute001", "compute003"])

    def test_oom_message_classification(self):
        self.assertEqual(core.classify_message("Out of memory: Killed process 123 (ganesha.nfsd)"), "oom_kill")
        self.assertEqual(core.classify_message("nfs: server 10.0.0.1 not responding"), "nfs_unresponsive")

    def test_service_and_user_ooms_are_separate_episodes(self):
        t0 = pd.Timestamp("2026-11-23T06:01:00Z")
        logs = pd.DataFrame([
            {"timestamp_utc": t0, "node_id": "headnode", "unit": "kernel", "program": "kernel",
             "message": "oom-kill: task_memcg=/system.slice/nfs-ganesha.service,task=ganesha.nfsd",
             "cgroup": "", "process": "kernel", "priority": 3, "source": "test"},
            {"timestamp_utc": t0 + pd.Timedelta(seconds=1), "node_id": "headnode", "unit": "kernel", "program": "kernel",
             "message": "Out of memory: Killed process 529 (ganesha.nfsd)",
             "cgroup": "", "process": "kernel", "priority": 3, "source": "test"},
            {"timestamp_utc": t0 + pd.Timedelta(minutes=2), "node_id": "headnode", "unit": "kernel", "program": "kernel",
             "message": "oom-kill: task_memcg=/user.slice/user-1000.slice/session-1.scope,task=python",
             "cgroup": "", "process": "kernel", "priority": 3, "source": "test"},
            {"timestamp_utc": t0 + pd.Timedelta(minutes=2, seconds=1), "node_id": "headnode", "unit": "kernel", "program": "kernel",
             "message": "Out of memory: Killed process 800 (python)",
             "cgroup": "", "process": "kernel", "priority": 3, "source": "test"},
        ])
        logs["source_event_type"] = ""
        logs["event_class"] = [core.classify_message(m, u) for m, u in zip(logs.message, logs.unit)]
        episodes = core.build_log_episodes(logs, gap_minutes=15)
        oom = episodes[episodes.event_class.eq("oom_kill")]
        self.assertEqual(len(oom), 2)
        scopes = set(oom.suggested_scope)
        self.assertIn("infrastructure", scopes)
        self.assertIn("workload", scopes)

    def test_job_overlap_is_context_not_final_admission(self):
        jobs = pd.DataFrame([{
            "job_id": "812", "name": "stress-ng", "nodes": "compute[001-003]",
            "start_utc": "2026-11-27T10:00:00Z", "end_utc": "2026-11-27T10:30:00Z",
            "state": "FAILED", "kind": "stress_test", "is_test": True,
        }])
        eps = pd.DataFrame([{
            "event_id": "LOG-1", "node_id": "compute002", "start_utc": pd.Timestamp("2026-11-27T10:10:00Z"),
            "end_utc": pd.Timestamp("2026-11-27T10:11:00Z"), "messages": "OOM task job_812", "event_class": "oom_kill",
        }])
        corr = core.correlate_logs_with_jobs(eps, jobs)
        self.assertEqual(corr.iloc[0].job_relation, "explicit_job_id")
        self.assertEqual(corr.iloc[0].suggested_scope, "controlled_fault")
        # This is still only a suggested scope; episode verification remains pending.
        self.assertEqual(eps.iloc[0].event_id, "LOG-1")

    def test_event_signature_distinguishes_partial_and_complete_post(self):
        anchor = pd.Timestamp("2026-11-01T03:00:00Z")
        times = pd.date_range(anchor - pd.Timedelta(minutes=180), periods=211, freq="min")
        frame = pd.DataFrame({
            "node_id": "headnode", "timestamp_utc": times, "telemetry_present_norm": True,
            "cpu_busy_pct": np.linspace(10, 50, len(times)), "cpu_iowait_pct": np.linspace(1, 5, len(times)),
            "load1": np.linspace(0.1, 3, len(times)), "load5": np.linspace(0.2, 2, len(times)),
            "mem_available_pct": np.linspace(80, 40, len(times)), "root_used_pct": np.linspace(40, 50, len(times)),
        })
        features = ["cpu_busy_pct", "cpu_iowait_pct", "load1", "load5", "mem_available_pct", "root_used_pct"]
        full = core.build_event_signature(frame, "headnode", anchor, features, 180, 30, 60, 10)
        self.assertEqual(full["pre_rows"], 180)
        self.assertEqual(full["post_rows"], 30)
        self.assertTrue(full["pre_complete"])
        self.assertTrue(full["post_sufficient"])
        self.assertTrue(full["post_complete"])
        partial_frame = frame[frame.timestamp_utc < anchor + pd.Timedelta(minutes=15)]
        partial = core.build_event_signature(partial_frame, "headnode", anchor, features, 180, 30, 60, 10)
        self.assertTrue(partial["post_sufficient"])
        self.assertFalse(partial["post_complete"])

    def test_knn_is_role_scope_and_time_aware(self):
        keys = [f"feature_{i}" for i in range(6)]
        rows = []
        base_time = pd.Timestamp("2026-11-01T00:00:00Z")
        for i in range(6):
            sig = {k: float(i * (j + 1) + j * 0.7) for j, k in enumerate(keys)}
            rows.append({
                "incident_id": f"I{i}", "node_id": "headnode", "node_role": "headnode",
                "scope": "infrastructure", "event_class": "oom_kill", "event_family": "memory_pressure",
                "cause": "memory failure", "verification_status": "confirmed", "source": "test",
                "available_utc": (base_time + pd.Timedelta(hours=i)).isoformat(),
                "pre_signature_json": json.dumps(sig), "full_signature_json": json.dumps(sig),
            })
        # Future case has a different role and is never eligible for this query.
        rows.append({
            "incident_id": "FUTURE", "node_id": "compute001", "node_role": "compute",
            "scope": "infrastructure", "event_class": "oom_kill", "event_family": "memory_pressure",
            "cause": "future compute failure", "verification_status": "confirmed", "source": "test",
            "available_utc": (base_time + pd.Timedelta(days=2)).isoformat(),
            "pre_signature_json": json.dumps({k: 999.0 for k in keys}), "full_signature_json": json.dumps({k: 999.0 for k in keys}),
        })
        library = pd.DataFrame(rows)
        query = {k: float(j * 0.7 + 0.1) for j, k in enumerate(keys)}
        result = core.retrieve_knn(query, library, node_role_filter="headnode", scope_filter="infrastructure",
                                   query_time=base_time + pd.Timedelta(days=1), mode="pre")
        self.assertEqual(result["eligible_incidents"], 6)
        self.assertEqual(result["matches"][0]["incident_id"], "I0")


class TestStage5LiveAPI(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(prefix="stage5_api_test_")
        os.environ["STAGE5_DB_PATH"] = str(Path(cls.tmp.name) / "live_capture.sqlite")
        os.environ.pop("STAGE5_API_TOKEN", None)
        import stage5_api
        cls.api = importlib.reload(stage5_api)
        from fastapi.testclient import TestClient
        cls.client = TestClient(cls.api.app)

    @classmethod
    def tearDownClass(cls):
        cls.client.close()
        cls.tmp.cleanup()
        os.environ.pop("STAGE5_DB_PATH", None)

    def test_full_candidate_review_admission_and_reversal(self):
        api = self.api
        anchor = pd.Timestamp.now(tz="UTC").floor("min") - pd.Timedelta(hours=2)
        records = []
        # Complete 180-minute pre-window and 30-minute post-window, plus the +30m boundary point.
        for offset in range(-180, 31):
            x = offset + 180
            metrics = {
                "cpu_busy_pct": 20 + (x % 40) * 0.4,
                "cpu_iowait_pct": 1 + (x % 7) * 0.2,
                "load1": 0.2 + (x % 19) * 0.1,
                "load5": 0.5 + (x % 23) * 0.08,
                "mem_available_pct": 70 - (x % 30) * 0.5,
                "root_used_pct": 45 + (x % 13) * 0.1,
                "disk_busy_pct": 3 + (x % 11) * 0.3,
                "net_rx_mb_s": 0.1 + (x % 17) * 0.02,
            }
            ts = (anchor + pd.Timedelta(minutes=offset)).isoformat()
            records.append(("headnode", ts, json.dumps(metrics), 1))
        with api.db_session() as con:
            con.executemany("INSERT OR REPLACE INTO telemetry_minute(node_id,timestamp_utc,metrics_json,telemetry_present) VALUES(?,?,?,?)", records)

        created = self.client.post("/api/v1/incidents/candidates", json={
            "node_id": "headnode", "alert_id": "A-TEST-001", "trigger_utc": anchor.isoformat(),
            "alert_sources": ["model", "rules"], "severity": "critical", "message": "synthetic headnode OOM",
            "log_evidence": [{"event_class": "oom_kill", "task_memcg": "/system.slice/nfs-ganesha.service",
                              "message": "Out of memory: Killed process 42 (ganesha.nfsd)"}],
            "job_evidence": [{"job_id": "812", "node_id": "headnode",
                              "start_utc": (anchor - pd.Timedelta(minutes=5)).isoformat(),
                              "end_utc": (anchor + pd.Timedelta(minutes=5)).isoformat(),
                              "state": "RUNNING", "kind": "slurm", "is_test": False}],
        })
        self.assertEqual(created.status_code, 200, created.text)
        candidate_id = created.json()["candidate_id"]
        final = self.client.post("/api/v1/captures/finalize")
        self.assertEqual(final.status_code, 200, final.text)
        self.assertGreaterEqual(final.json()["finalized"], 1)
        queue = self.client.get("/api/v1/incidents/review-queue")
        self.assertEqual(queue.status_code, 200, queue.text)
        queued = [item for item in queue.json()["items"] if item["candidate_id"] == candidate_id]
        self.assertEqual(len(queued), 1)
        self.assertEqual(queued[0]["log_evidence_count"], 1)
        self.assertEqual(queued[0]["job_evidence_count"], 1)

        ctx = self.client.get(f"/api/v1/incidents/candidates/{candidate_id}/context").json()
        self.assertEqual(ctx["pre_rows"], 180)
        self.assertEqual(ctx["post_rows"], 30)
        self.assertTrue(ctx["pre_complete"])
        self.assertTrue(ctx["post_complete"])
        correlations = ctx["context"]["alert_evidence"]["job_correlations"]
        self.assertEqual(correlations[0]["job_relation"], "overlapping_job_context_only")
        self.assertEqual(correlations[0]["suggested_scope"], "workload_or_unknown")
        groq_payload = self.client.get(f"/api/v1/incidents/candidates/{candidate_id}/groq-context")
        self.assertEqual(groq_payload.status_code, 200, groq_payload.text)
        self.assertEqual(groq_payload.json()["job_correlation"][0]["job_relation"], "overlapping_job_context_only")

        decision = self.client.post(f"/api/v1/incidents/candidates/{candidate_id}/decision", json={
            "decision": "confirmed_infrastructure", "event_class": "oom_kill", "cause": "protected service OOM",
            "reviewer": "test-operator", "notes": "synthetic API validation",
        })
        self.assertEqual(decision.status_code, 200, decision.text)
        self.assertTrue(decision.json()["pre_fingerprint_saved"])
        with api.db_session() as con:
            count = con.execute("SELECT COUNT(*) FROM incident_library WHERE candidate_id=?", (candidate_id,)).fetchone()[0]
        self.assertEqual(count, 1)

        # A later correction to workload scope removes the case from the infra library while preserving audit.
        correction = self.client.post(f"/api/v1/incidents/candidates/{candidate_id}/decision", json={
            "decision": "workload_failure", "event_class": "oom_kill", "cause": "user process OOM",
            "reviewer": "test-operator", "notes": "reclassified after checking the process cgroup",
        })
        self.assertEqual(correction.status_code, 200, correction.text)
        with api.db_session() as con:
            count = con.execute("SELECT COUNT(*) FROM incident_library WHERE candidate_id=?", (candidate_id,)).fetchone()[0]
            reviews = con.execute("SELECT COUNT(*) FROM review_audit WHERE candidate_id=?", (candidate_id,)).fetchone()[0]
        self.assertEqual(count, 0)
        self.assertEqual(reviews, 2)

    def test_batch_seed_library_rows_are_visible_to_live_api(self):
        import stage5_seed_library
        importlib.reload(stage5_seed_library)
        now = pd.Timestamp.now(tz="UTC").floor("min")
        feature_names = ["cpu_busy_pct", "cpu_iowait_pct", "load1", "load5",
                         "mem_available_pct", "root_used_pct"]
        sig_rows = []
        for i in range(6):
            signature = {}
            for j, feature in enumerate(feature_names):
                for stat, offset in [("median", 0.0), ("p95", 0.4), ("min", -0.4), ("max", 0.8), ("slope", 0.02)]:
                    signature[f"pre__{feature}__{stat}"] = float((i + 1) * (j + 1) + offset)
            event_time = now - pd.Timedelta(days=7-i)
            sig_rows.append({
                "incident_id": f"HIST-{i}", "node_id": "headnode", "node_role": "headnode",
                "scope": "infrastructure", "event_class": "oom_kill", "event_family": "memory_pressure",
                "cause": "verified historical service memory event", "verification_status": "confirmed",
                "anchor_utc": event_time.isoformat(),
                "end_utc": (event_time + pd.Timedelta(minutes=5)).isoformat(),
                "available_utc": (event_time + pd.Timedelta(minutes=35)).isoformat(),
                "verification_time_utc": (event_time + pd.Timedelta(minutes=36)).isoformat(),
                "pre_signature_json": json.dumps(signature), "full_signature_json": None,
            })
        seeded = stage5_seed_library.seed_library_frame(pd.DataFrame(sig_rows))
        self.assertEqual(seeded["seeded_or_refreshed"], 6)
        # Re-running the seed is idempotent: stable historical IDs are refreshed, not duplicated.
        seeded_again = stage5_seed_library.seed_library_frame(pd.DataFrame(sig_rows))
        self.assertEqual(seeded_again["seeded_or_refreshed"], 6)
        with self.api.db_session() as con:
            count = con.execute("SELECT COUNT(*) FROM incident_library WHERE source='batch_stage5_initial_library'").fetchone()[0]
        self.assertEqual(count, 6)
        summary = self.client.get("/api/v1/library/summary")
        self.assertEqual(summary.status_code, 200, summary.text)
        rows = [r for r in summary.json()["library"] if r["node_role"] == "headnode" and r["scope"] == "infrastructure"]
        self.assertEqual(sum(r["incidents"] for r in rows), 6)

        # Exercise the API retrieval path with real pre-window telemetry, including match provenance.
        telemetry_rows = []
        for offset in range(-180, 0):
            k = offset + 180
            metrics = {
                "cpu_busy_pct": 25 + (k % 31) * 0.5,
                "cpu_iowait_pct": 1 + (k % 9) * 0.15,
                "load1": 0.3 + (k % 17) * 0.1,
                "load5": 0.5 + (k % 13) * 0.09,
                "mem_available_pct": 75 - (k % 29) * 0.6,
                "root_used_pct": 45 + (k % 23) * 0.2,
            }
            telemetry_rows.append(("headnode", (now + pd.Timedelta(minutes=offset)).isoformat(), json.dumps(metrics), 1))
        with self.api.db_session() as con:
            con.executemany("INSERT OR REPLACE INTO telemetry_minute(node_id,timestamp_utc,metrics_json,telemetry_present) VALUES(?,?,?,?)", telemetry_rows)
        matches = self.client.get("/api/v1/incidents/matches", params={
            "node_id": "headnode", "alert_time": now.isoformat(), "mode": "pre", "top_k": 3,
        })
        self.assertEqual(matches.status_code, 200, matches.text)
        response = matches.json()
        self.assertEqual(response["status"], "completed")
        self.assertGreaterEqual(response["infrastructure"]["eligible_incidents"], 6)
        self.assertTrue(response["infrastructure"]["matches"])
        self.assertEqual(response["infrastructure"]["matches"][0]["source"], "batch_stage5_initial_library")

    def test_finalize_after_node_stops_reporting_keeps_partial_post_unfinished(self):
        api = self.api
        anchor = pd.Timestamp.now(tz="UTC").floor("min") - pd.Timedelta(hours=2)
        records = []
        # 180 pre rows; only 15 post rows. Wall-clock has already passed +30m.
        for offset in range(-180, 15):
            x = offset + 180
            metrics = {"cpu_busy_pct": 10 + x * .1, "cpu_iowait_pct": 1 + x * .02,
                       "load1": .2 + x * .01, "load5": .3 + x * .01,
                       "mem_available_pct": 70 - x * .05, "root_used_pct": 40 + x * .01}
            records.append(("compute001", (anchor + pd.Timedelta(minutes=offset)).isoformat(), json.dumps(metrics), 1))
        with api.db_session() as con:
            con.executemany("INSERT OR REPLACE INTO telemetry_minute(node_id,timestamp_utc,metrics_json,telemetry_present) VALUES(?,?,?,?)", records)
        created = self.client.post("/api/v1/incidents/candidates", json={
            "node_id": "compute001", "alert_id": "A-TEST-002", "trigger_utc": anchor.isoformat(),
            "message": "synthetic node stops reporting after event",
        })
        self.assertEqual(created.status_code, 200, created.text)
        candidate_id = created.json()["candidate_id"]
        final = self.client.post("/api/v1/captures/finalize")
        self.assertGreaterEqual(final.json()["finalized"], 1)
        ctx = self.client.get(f"/api/v1/incidents/candidates/{candidate_id}/context").json()
        self.assertEqual(ctx["post_rows"], 15)
        self.assertTrue(ctx["context"]["capture_quality"]["post_sufficient"])
        self.assertFalse(ctx["context"]["capture_quality"]["post_complete"])


if __name__ == "__main__":
    unittest.main(verbosity=2)

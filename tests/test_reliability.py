"""The reliability fixes that followed the first weeks of unattended running.

  R1  sleep and wake: asleep, gpud starts nothing, lets what runs finish, unloads what it loaded
      itself (the brain too), pages nobody about a missing engine, and stays asleep across a restart
  R2  an engine that stops answering is started again when its adapter can, and the page about an
      outage (or about a brain that could not come back) closes by itself when it is over
  R3  the memory guard is the ComfyUI adapter's: no start under memory pressure, a run stopped
      when the host runs out, a wait before the next start
  R4  a finished draft nobody reviewed keeps its final files when it expires
  R5  the phone: a page that means Foreman is stuck is sent again; a draft about to expire gets one
      warning; /sleep and /wake

R1 and R2 run on the virtual clock against the fake engines; R3 against the fake ComfyUI process.
"""
from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import tempfile
import types
import unittest
from unittest import mock

from foreman import ledger, retention, studio
from foreman.adapters import comfyui as comfy_mod
from foreman.adapters.mlx_serve import MlxServeEngine
from foreman.httpio import HttpError
from foreman.sim import CrashAt
from foreman.planner import PlannerConfig
from foreman.store import TERMINAL, Store

try:  # discovered with -s tests (tests/ on sys.path) or run from the project root
    from ad_fixtures import wait_for
    from test_adversarial import AdvCase, make_reachable, make_unreachable, tolerant_brain_check
    from test_ads_engines import ComfyCase, spec
    from test_brain_return import continuations_of, submit_render
    from test_phone import OWNER, PhoneCase
    from test_planner_adversarial import fake_item
except ImportError:  # pragma: no cover
    from tests.ad_fixtures import wait_for
    from tests.test_adversarial import AdvCase, make_reachable, make_unreachable, tolerant_brain_check
    from tests.test_ads_engines import ComfyCase, spec
    from tests.test_brain_return import continuations_of, submit_render
    from tests.test_phone import OWNER, PhoneCase
    from tests.test_planner_adversarial import fake_item

PRIMARY, VISION = "qwen38-flash-next", "qwen38-27b"
DAY = 86400.0


def resident(sim) -> set:
    return set().union(*(e.resident_models() for e in sim.engines.values()))


# ---------------------------------------------------------------- R1 sleep and wake

class R1Sleep(AdvCase):

    def test_sleep_lets_the_job_finish_unloads_everything_and_holds_across_a_restart(self):
        sim = self.make_with()
        job = submit_render(sim.sup)
        self.running(sim, job, 0.2)
        self.assertTrue(sim.sup.sleep("the host is needed for something else"))
        self.assertFalse(sim.sup.sleep(), "asleep already")
        self.assertTrue(sim.run_until(lambda: sim.store.job(job).state in TERMINAL and not resident(sim)
                                      and continuations_of(sim.store, job), 3600))
        self.assertEqual(sim.store.job(job).state, "succeeded", "what ran when it fell asleep finished")
        cont = continuations_of(sim.store, job)[0]
        for _ in range(900):
            sim.step()
        self.assertEqual(sim.store.job(cont.id).state, "queued", "the baton waits: nothing is dispatched asleep")
        self.assertEqual(resident(sim), set(), "its brain and its media model are unloaded")
        self.assertEqual(sim.pages, [], "a brain kept away on purpose pages nobody")
        self.assertEqual(len(sim.store.events("asleep")), 1)
        sim.restart(downtime_s=30)
        for _ in range(120):
            sim.step()
        self.assertEqual(resident(sim), set(), "a restarted gpud is still asleep: no brain comes home")
        self.assertTrue(sim.store.state()["asleep"])
        self.assertTrue(sim.sup.wake())
        self.assertFalse(sim.sup.wake(), "awake already")
        self.settle(sim)
        self.assertEqual(sim.store.job(cont.id).state, "succeeded")
        self.assertTrue(sim.brain_resident())
        self.assert_invariants(sim)

    def test_sleep_never_unloads_someone_elses_model(self):
        sim = self.make_with(capacity=256)
        self.settle(sim)
        sim.mlx.load_as_other_client(VISION)
        sim.sup.sleep()
        for _ in range(60):
            sim.step()
        self.assertEqual(resident(sim), {VISION}, "gpud's own brain went; the other client's model stayed")
        self.assertFalse([c for c in sim.mlx.calls if c[1] == "unload" and c[2] == VISION])

    def test_an_engine_down_while_asleep_is_no_page_and_gets_a_fresh_window_after_wake(self):
        sim = self.make_with()
        self.settle(sim)
        sim.sup.sleep()
        self.assertTrue(sim.run_until(lambda: not resident(sim), 600))
        tolerant_brain_check(sim)
        make_unreachable(sim.mlx)
        for _ in range(900):
            sim.step()
        self.assertEqual(sim.store.events("engine_declared_lost"), [], "the owner may have quit it for the sleep")
        self.assertEqual(sim.pages, [])
        t = sim.clock.now()
        sim.sup.wake()
        self.assertTrue(sim.run_until(lambda: sim.store.events("engine_declared_lost"), 600))
        self.assertAlmostEqual(sim.store.events("engine_declared_lost")[0]["at"] - t, sim.policy.engine_lost_s, delta=3)
        self.assertEqual([p["kind"] for p in sim.pages], ["engine_lost"])

    def test_a_gpud_restarted_right_after_wake_still_does_its_waking_work(self):
        """The wake is a row in the database, not a memory of the gpud that saw it: one killed before its
        next tick (or one that was not running at all) leaves the waking work to the next."""
        sim = self.make_with()
        self.settle(sim)
        sim.sup.sleep()
        self.assertTrue(sim.run_until(lambda: not resident(sim), 600))
        tolerant_brain_check(sim)
        make_unreachable(sim.mlx)
        for _ in range(900):
            sim.step()
        with sim.store.tx():  # waits gpud was counting when it fell asleep: a blocked job, a deferred load
            sim.store.set_state(ladder={"blocked": {"77": {"since": 1.0, "why": "memory"}},
                                        "deferred": {"ltx-2.5": {"since": 1.0, "n": 3, "until": 2.0}},
                                        "failures": {"ltx-2.5": 1}})
        t = sim.clock.now()
        sim.sup.wake()
        self.assertEqual(sim.store.state()["asleep"], 0)
        self.assertIsNotNone(sim.store.state()["asleep_since"], "kept until the leader has done the waking work")
        sim.arm(CrashAt("tick_start"))
        sim.step()
        self.assertEqual(sim.restarts, 1, "gpud died before the tick that would have seen the wake")
        for _ in range(30):
            sim.step()
        st = sim.store.state()
        self.assertEqual((st["asleep_since"], st["asleep_note"]), (None, None))
        self.assertEqual(st["ladder"], {"failures": {"ltx-2.5": 1}}, "every wait starts again; load failures stand")
        self.assertEqual(sim.store.events("engine_declared_lost"), [], "a fresh engine_lost_s from the wake")
        self.assertEqual(sim.pages, [])
        self.assertTrue(sim.run_until(lambda: sim.store.events("engine_declared_lost"), 600))
        self.assertAlmostEqual(sim.store.events("engine_declared_lost")[0]["at"] - t, sim.policy.engine_lost_s, delta=5)

    def test_sleeping_again_before_gpud_saw_the_wake_is_just_asleep(self):
        sim = self.make_with()
        self.settle(sim)
        sim.sup.sleep("first")
        sim.step()
        sim.sup.wake()
        sim.sup.sleep("second")
        for _ in range(60):
            sim.step()
        st = sim.store.state()
        self.assertEqual((st["asleep"], st["asleep_note"], resident(sim)), (1, "second", set()))

    def test_the_planner_does_not_plan_while_asleep_but_its_upkeep_runs(self):
        sim = self.make_with()
        seen = {"upkeep": 0, "plan": 0}
        sim.sup.planner = types.SimpleNamespace(
            upkeep=lambda sup, now: seen.__setitem__("upkeep", seen["upkeep"] + 1),
            maybe_plan=lambda sup, now: seen.__setitem__("plan", seen["plan"] + 1))
        sim.step()
        self.assertEqual(seen, {"upkeep": 1, "plan": 1})
        sim.sup.sleep()
        for _ in range(5):
            sim.step()
        self.assertEqual(seen, {"upkeep": 6, "plan": 1}, "retention and review bookkeeping go on; planning does not")


# ---------------------------------------------------------------- R2 revive, and pages that close themselves

class R2Revive(AdvCase):

    def down(self, sim, heal_on=None, boom=False) -> list:
        """mlx-serve stops answering; its adapter can start it (revive), which works on call `heal_on`."""
        self.settle(sim)
        tolerant_brain_check(sim)
        calls = []

        def revive():
            calls.append(sim.clock.now())
            if boom:
                raise OSError("no such app")
            if heal_on is not None and len(calls) >= heal_on:
                make_reachable(sim.mlx)
            return True
        sim.mlx.revive = revive
        make_unreachable(sim.mlx)
        return calls

    def test_an_engine_started_again_in_time_pages_nobody(self):
        sim = self.make_with()
        calls = self.down(sim, heal_on=1)
        t = sim.clock.now()
        ok, crashes = self.launchd_run(sim, sim.quiet, 3600)
        self.assertTrue(ok)
        self.assertEqual((crashes, sim.pages), ([], []))
        self.assertEqual(len(calls), 1)
        self.assertAlmostEqual(calls[0] - t, sim.policy.engine_revive_after_s, delta=3)
        ev = sim.store.events("engine_revive")[0]["data"]
        self.assertEqual((ev["engine"], ev["attempt"], ev["started"], ev["error"]), ("mlx-serve", 1, True, None))
        self.assertTrue(sim.brain_resident(), "the brain came home through the restarted engine")
        self.assertNotIn("revives", sim.store.state()["engine_health"]["mlx-serve"], "a later outage starts afresh")

    def test_it_keeps_trying_with_a_doubling_backoff_and_the_page_closes_when_the_engine_is_back(self):
        sim = self.make_with()
        calls = self.down(sim, heal_on=5)
        ok, crashes = self.launchd_run(sim, sim.quiet, 4 * 3600)
        self.assertTrue(ok)
        self.assertEqual(crashes, [])
        gaps = [round(b - a) for a, b in zip(calls, calls[1:])]
        self.assertEqual(len(calls), 5)
        for got, want in zip(gaps, (60, 120, 240, 480)):
            self.assertAlmostEqual(got, want, delta=3)
        self.assertEqual([p["kind"] for p in sim.pages], ["engine_lost"], "paged once, at engine_lost_s")
        page = sim.store.job(sim.pages[0]["job_id"])
        self.assertEqual((page.state, page.outcome["status"]), ("resolved", "resolved"))
        closed = sim.store.events("page_resolved")
        self.assertEqual((len(closed), closed[0]["data"]["by"], closed[0]["data"]["kind"]), (1, "gpud", "engine_lost"))
        self.assertIn("answers again", closed[0]["data"]["note"])

    def test_a_start_command_that_fails_is_recorded_and_never_an_outage_of_its_own(self):
        sim = self.make_with()
        calls = self.down(sim, boom=True)
        for _ in range(200):
            sim.step()
        self.assertGreaterEqual(len(calls), 2)
        ev = sim.store.events("engine_revive")[0]["data"]
        self.assertEqual((ev["started"], ev["error"]), (False, "OSError: no such app"))
        self.assertEqual(len(sim.store.events("engine_declared_lost")), 1)

    def test_nothing_is_started_while_asleep_or_in_safe_mode(self):
        sim = self.make_with()
        self.settle(sim)
        sim.sup.sleep()
        self.assertTrue(sim.run_until(lambda: not resident(sim), 600))
        calls = self.down_now(sim)
        for _ in range(600):
            sim.step()
        self.assertEqual(calls, [], "asleep: the owner may have quit the server on purpose")
        sim.sup.wake()
        with sim.store.tx():
            sim.store.set_state(safe=1, safe_reason="test")
        for _ in range(600):
            sim.step()
        self.assertEqual(calls, [], "SAFE mode: automatic recovery has stopped")

    def down_now(self, sim) -> list:
        tolerant_brain_check(sim)
        calls = []
        sim.mlx.revive = lambda: calls.append(sim.clock.now()) or True
        make_unreachable(sim.mlx)
        return calls

    def test_a_page_about_a_brain_that_could_not_come_back_closes_when_one_is_home(self):
        sim = self.make_with()
        self.settle(sim)
        with sim.store.tx():
            page = sim.sup._human_review(None, "no brain for 900s and gpud cannot bring one back by itself", sim.sup._now(),
                                         idem="brain-blocked:test", kind="brain_blocked")
            other = sim.sup._human_review(None, "task failed 3/3 attempts", sim.sup._now(), idem="other:test")
        brain = sorted(resident(sim))[0]
        before = len(sim.store.events("brain_returned"))
        sim.mlx.evict(brain)
        self.assertTrue(sim.run_until(lambda: len(sim.store.events("brain_returned")) > before, 600))
        self.assertEqual(sim.store.job(page).state, "resolved")
        self.assertEqual(sim.store.job(other).state, "awaiting_human", "only the page whose cause is over")

    def test_leaving_safe_mode_closes_its_page(self):
        sim = self.make_with()
        self.settle(sim)
        sim.sup._enter_safe("the test says so", sim.sup._now())
        page = [j for j in sim.store.jobs("awaiting_human") if j.kind == "safe_mode"][0]
        sim.sup.clear_safe()
        self.assertEqual(sim.store.job(page.id).state, "resolved", "or the phone would remind about it for days")

    def test_two_processes_migrating_the_same_database_do_not_trip_each_other(self):
        with tempfile.TemporaryDirectory() as d:
            store = Store(os.path.join(d, "f.db"))
            self.addCleanup(store.close)
            store._add_column("supervisor_state", "asleep", "INTEGER NOT NULL DEFAULT 0")  # the other one won
            with self.assertRaises(Exception):
                store._add_column("supervisor_state", "x y", "NOT A TYPE (")

    def test_the_mlx_serve_adapter_runs_the_owners_start_command_only_when_the_server_is_silent(self):
        ran, exits = [], [0]

        class Proc:
            killed = False

            def wait(self, timeout=None):
                if exits[0] is None:  # a start command that stays up (the server itself)
                    raise subprocess.TimeoutExpired("cmd", timeout)
                return exits[0]

            def kill(self):
                Proc.killed = True
            terminate = kill

        def spawn(cmd, **kw):
            ran.append((cmd, kw.get("start_new_session")))
            return Proc()
        cat = studio.catalog(False, ads=True)
        cmd = ["/usr/bin/open", "-g", "-a", "/Applications/Example.app"]
        eng = MlxServeEngine("http://127.0.0.1:9", cat, ffmpeg=None, call_timeout_s=1.0, start_cmd=cmd, spawn=spawn)
        self.assertTrue(eng.revive())
        self.assertEqual(ran, [(cmd, True)], "no shell, in a session of its own")
        exits[0] = 1
        self.assertFalse(eng.revive(), "a start command that fails")
        exits[0] = None
        self.assertTrue(eng.revive(), "one that stays up is left running")
        self.assertFalse(Proc.killed, "never waited out and killed: it may be the server")
        with mock.patch("foreman.adapters.mlx_serve.json_call", return_value=(200, {"data": []})):
            self.assertFalse(eng.revive(), "it answers: nothing is started")
        with mock.patch("foreman.adapters.mlx_serve.json_call", side_effect=HttpError(503, "loading")):
            self.assertFalse(eng.revive(), "an error status is an answer too: it runs")
        self.assertEqual(len(ran), 3)
        self.assertFalse(MlxServeEngine("http://127.0.0.1:9", cat, ffmpeg=None, spawn=spawn).revive(),
                         "no command configured")
        self.assertEqual(len(ran), 3)

    def test_the_start_command_is_an_argument_list_with_an_absolute_program(self):
        with tempfile.TemporaryDirectory() as home:
            path = os.path.join(home, "config.json")

            def load(value):
                with open(path, "w") as f:
                    json.dump({"ffmpeg": "", "mlx_start_cmd": value}, f)
                return studio.load_config(env={"FOREMAN_HOME": home})
            self.assertEqual(load(["/usr/bin/open", "-g", "-a", "/Applications/Example.app"]).mlx_start_cmd,
                             ["/usr/bin/open", "-g", "-a", "/Applications/Example.app"])
            self.assertEqual(load([]).mlx_start_cmd, [])
            for bad in ("open -a Example", ["open", "-a", "Example"], ["/usr/bin/open", 3], ["/bin/sh"] * 17):
                with self.assertRaises(ValueError, msg=repr(bad)):
                    load(bad)


# ---------------------------------------------------------------- R3 the ComfyUI memory guard

class R3MemoryGuard(ComfyCase):

    def setUp(self):
        super().setUp()
        self.level, self.swap = 1, 2.0

    def guarded(self, **kw):
        opts = dict(pressure_probe=lambda: self.level, swap_probe=lambda: self.swap, guard_every_s=0.05,
                    mem_cooldown_s=60.0)
        opts.update(kw)
        return self.engine(**opts)

    def begin(self, run_id="1.1"):
        from test_ads_engines import png  # noqa: F401  (same module either way it was imported)
        hero = png(os.path.join(self.home, "characters", "c", "stills", "hero.png"))
        op = {"op": "graph", "graph": "still", "out": "stills/s0.png", "images": {"image_1": hero},
              "params": {"prompt": "calm", "seed": 3}}
        return self.eng.start(spec(studio.COMFYUI, run_id=run_id, workdir="ads/c1", ops=[op]))

    def test_it_is_not_started_under_memory_pressure(self):
        self.eng = self.guarded()
        for level, word in ((2, "warning"), (4, "critical")):
            self.level = level
            st = self.start()
            self.assertEqual((st.state, st.deferred), ("failed", True))
            self.assertIn(f"memory pressure ({word})", st.error)
            self.assertIsNone(self.eng._pid, "nothing was started")
        self.level = 1
        self.assertEqual(self.start().state, "ready")

    def test_a_run_is_stopped_when_the_host_runs_out_and_the_next_start_waits(self):
        with mock.patch.dict(os.environ, {"FAKE_COMFY_RUN_S": "20"}):
            self.eng = self.guarded()
            self.assertEqual(self.start().state, "ready")
            pid = self.eng._pid
            h = self.begin()
            self.assertTrue(wait_for(lambda: self.eng._runs[h].swap0 is not None, 10.0), "the guard is reading")
            self.assertEqual(self.eng.poll(h).status, "running")
            self.level = 4
            self.assertTrue(wait_for(lambda: self.eng.poll(h).status != "running", 15.0))
        p = self.eng.poll(h)
        self.assertEqual((p.status, p.reason), ("failed", "engine_error"), "infrastructure: never charged to the work")
        self.assertIn("stopped for memory: the system reports critical memory pressure", p.error)
        self.assertTrue(wait_for(lambda: not self.eng._alive(pid), 5.0), "the server was stopped, the usual way")
        self.level = 1
        st = self.start()
        self.assertEqual((st.state, st.deferred), ("failed", True), "deferred: gpud waits, the job is not failed again")
        self.assertIn("was stopped for memory", st.error)
        self.eng._mem_hold = (0.0, "over")
        self.assertEqual(self.start().state, "ready", "after the wait it starts again")

    def test_a_server_kept_up_between_jobs_is_stopped_for_memory_all_the_same(self):
        with mock.patch.dict(os.environ, {"FAKE_COMFY_RUN_S": "20"}):
            self.eng = self.guarded(exit_after_job=False)
            self.assertEqual(self.start().state, "ready")
            pid = self.eng._pid
            h = self.begin()
            self.assertTrue(wait_for(lambda: self.eng._runs[h].swap0 is not None, 10.0))
            self.level = 4
            self.assertTrue(wait_for(lambda: self.eng.poll(h).status != "running", 15.0))
        self.assertEqual(self.eng.poll(h).reason, "engine_error")
        self.assertTrue(wait_for(lambda: not self.eng._alive(pid), 5.0), "left up, it would keep its memory")
        self.assertEqual(self.eng.resident_models(), set())
        self.level = 1
        st = self.start()
        self.assertEqual((st.state, st.deferred), ("failed", True), "and take the retry at once")

    def test_what_stops_a_run(self):
        eng = self.guarded(guard_every_s=0.0, run_floor_gb=12.0, swap_growth_gb=4.0)
        run = comfy_mod._Run("h", spec(studio.COMFYUI))
        self.swap, self.free_gb = 3.5, 200.0
        self.assertIsNone(eng._memory_trouble(run), "swap in use before the job began is not the job's doing")
        self.swap = 7.4
        self.assertIsNone(eng._memory_trouble(run))
        self.swap = 7.6
        self.assertIn("swap grew by 4.1 GB", eng._memory_trouble(run))
        run = comfy_mod._Run("h", spec(studio.COMFYUI))
        self.swap, self.free_gb = 3.5, 11.0
        self.assertIsNone(eng._memory_trouble(run), "one low reading is a blip")
        self.free_gb = 30.0
        self.assertIsNone(eng._memory_trouble(run))
        self.free_gb = 11.0
        self.assertIsNone(eng._memory_trouble(run))
        self.assertIn("only 11.0 GB of memory is free", eng._memory_trouble(run))
        self.level, self.free_gb = 4, 200.0
        self.assertIn("critical memory pressure", eng._memory_trouble(comfy_mod._Run("h", spec(studio.COMFYUI))))
        # a rule set to 0 is off; a probe that fails or answers nonsense is "unknown", never a reason to stop
        self.level, self.swap, self.free_gb = 1, 3.0, 1.0
        off = self.guarded(guard_every_s=0.0, run_floor_gb=0, swap_growth_gb=0)
        run = comfy_mod._Run("h", spec(studio.COMFYUI))
        self.assertIsNone(off._memory_trouble(run))
        self.swap = 90.0
        self.assertIsNone(off._memory_trouble(run))
        self.assertIsNone(off._memory_trouble(run))

        def broken():
            raise OSError("sysctl is gone")
        blind = self.engine(pressure_probe=broken, swap_probe=lambda: "many", mem_probe=broken, guard_every_s=0.0)
        run = comfy_mod._Run("h", spec(studio.COMFYUI))
        self.assertEqual([blind._memory_trouble(run) for _ in range(3)], [None, None, None])
        # read at most every guard_every_s
        slow = self.guarded(guard_every_s=3600.0)
        run = comfy_mod._Run("h", spec(studio.COMFYUI))
        self.level = 1
        self.assertIsNone(slow._memory_trouble(run))
        self.level = 4
        self.assertIsNone(slow._memory_trouble(run), "not read again yet")

    def test_a_server_killed_by_the_system_is_a_stop_for_memory_not_a_crash(self):
        with mock.patch.dict(os.environ, {"FAKE_COMFY_RUN_S": "20"}):
            self.eng = self.guarded()
            self.assertEqual(self.start().state, "ready")
            h = self.begin()
            self.assertTrue(wait_for(lambda: self.eng._runs[h].swap0 is not None, 10.0))
            os.kill(self.eng._pid, signal.SIGKILL)
            self.assertTrue(wait_for(lambda: self.eng.poll(h).status != "running", 15.0))
        p = self.eng.poll(h)
        self.assertEqual((p.status, p.reason), ("failed", "engine_error"))
        self.assertIn("was killed (SIGKILL)", p.error)
        self.assertIsNotNone(self.eng._mem_hold)
        self.assertIsNone(self.eng._pid, "the dead server is forgotten: the next one has its own identity")
        self.assertIsNone(self.eng.instance_id())


# ---------------------------------------------------------------- R4 retention keeps what was reviewed

class R4Retention(unittest.TestCase):

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = os.path.join(tmp.name, "artifacts")
        os.makedirs(self.root)
        self.outside = os.path.join(tmp.name, "precious")
        os.makedirs(self.outside)
        self.store = Store(os.path.join(tmp.name, "foreman.db"))
        self.addCleanup(self.store.close)

    def tree(self, name: str, files) -> dict:
        out = {}
        for rel in files:
            p = os.path.join(self.root, name, rel)
            os.makedirs(os.path.dirname(p), exist_ok=True)
            with open(p, "wb") as f:
                f.write(b"\x00" * 100)
            out[rel] = p
        return out

    def test_an_expired_draft_keeps_its_final_files_then_loses_them_too(self):
        f = self.tree("ads/a1", ("final/ad.mp4", "final/qa/frame-1.png", "manifest.json", "takes/beat-0-t0.mp4",
                                 "takes/beat-0-t1.mp4", "gate/beat-0-t0.asr.json", "script.json", "music/bed.wav"))
        wd = os.path.join(self.root, "ads", "a1")
        finals = [f["final/ad.mp4"], f["final/qa/frame-1.png"], f["manifest.json"]]
        it = fake_item(self.store, "t.ad", 1.0, artifacts=finals,
                       artifact_dirs=[wd, os.path.join(wd, "final"), os.path.join(wd, "final", "qa")])
        cfg = PlannerConfig()
        self.assertEqual(retention.prune_due(self.store, 13 * DAY, self.root, cfg), [], "not yet")
        done = retention.prune_due(self.store, 15 * DAY, self.root, cfg)
        self.assertEqual([(d[0], d[2]) for d in done], [(it["id"], 500)], "five working files of 100 bytes went")
        left = sorted(os.path.relpath(os.path.join(d, n), wd) for d, _s, names in os.walk(wd) for n in names)
        self.assertEqual(left, ["final/ad.mp4", "final/qa/frame-1.png", "manifest.json"])
        self.assertFalse(os.path.isdir(os.path.join(wd, "takes")), "emptied directories go too")
        now = ledger.item(self.store, it["id"])
        self.assertEqual((now["state"], now["pruned_at"]), ("expired", None))
        ev = self.store.events("artifacts_pruned")[-1]["data"]
        self.assertEqual((ev["removed"], ev["kept"]), (5, 3))
        self.assertIn("final files are kept 180 more days", ev["why"])
        self.assertEqual(retention.prune_due(self.store, 100 * DAY, self.root, cfg), [], "kept for 180 days")
        done = retention.prune_due(self.store, (14 + 180) * DAY + 2, self.root, cfg)
        self.assertEqual([d[0] for d in done], [it["id"]])
        self.assertFalse(os.path.exists(wd))
        self.assertIsNotNone(ledger.item(self.store, it["id"])["pruned_at"])
        self.assertEqual(retention.prune_due(self.store, 400 * DAY, self.root, cfg), [], "pruned once")

    def test_keep_final_days_zero_is_the_old_rule_and_failed_work_is_never_kept(self):
        raw = self.tree("run0", ("output.mp4", "frames.rgb"))
        run0 = os.path.join(self.root, "run0")
        fake_item(self.store, "t.video", 1.0, artifacts=[raw["output.mp4"], raw["frames.rgb"]], artifact_dirs=[run0])
        retention.prune_due(self.store, 15 * DAY, self.root, PlannerConfig())
        self.assertEqual(os.listdir(run0), ["output.mp4"], "raw frames are never among the files kept")
        f = self.tree("run1", ("output.mp4", "frames/0.png"))
        g = self.tree("run2", ("output.mp4",))
        run1, run2 = os.path.join(self.root, "run1"), os.path.join(self.root, "run2")
        fake_item(self.store, "t.video", 1.0, artifacts=[f["output.mp4"]], artifact_dirs=[run1])
        fake_item(self.store, "t.video", 1.0, state="failed", finished_at=1.0, artifacts=[g["output.mp4"]],
                  artifact_dirs=[run2])
        retention.prune_due(self.store, 15 * DAY, self.root, PlannerConfig(keep_final_days=0))
        self.assertFalse(os.path.exists(run1))
        self.assertFalse(os.path.exists(run2))

    def test_keeping_files_never_reaches_outside_the_root(self):
        f = self.tree("run1", ("output.mp4", "work/a.bin"))
        run = os.path.join(self.root, "run1")
        secret = os.path.join(self.outside, "keep.txt")
        with open(secret, "w") as fh:
            fh.write("do not delete")
        os.symlink(self.outside, os.path.join(run, "link-to-outside"))
        os.symlink(secret, os.path.join(run, "file-link"))
        linked = os.path.join(self.root, "run-link")
        os.symlink(self.outside, linked)
        res = retention.prune_but([run, linked, self.root, self.outside, "", os.path.join(run, "..", "..", "precious")],
                                  self.root, [f["output.mp4"], secret])
        self.assertTrue(os.path.isfile(secret), "never through a symlink, never outside the root")
        self.assertTrue(os.path.islink(linked), "a symlinked run directory is skipped")
        self.assertEqual(sorted(os.listdir(run)), ["output.mp4"], "the links inside it are removed, not followed")
        self.assertEqual((res["kept"], sorted(res["skipped"])), (1, sorted([linked, self.root, self.outside,
                                                                              os.path.join(run, "..", "..", "precious")])))


# ---------------------------------------------------------------- R5 the phone

class R5Phone(PhoneCase):

    def sends(self) -> list:
        return [c["params"] for c in self.fake.calls("sendMessage")]

    def test_a_page_that_means_foreman_is_stuck_is_sent_again(self):
        s = self.paired_svc()
        lost = self.page(kind="engine_lost", reason="engine mlx-serve unreachable for 121s")
        review = self.page(kind="human_review", reason="task task-9 failed 3/3 attempts")
        s.step()
        n = len(self.sends())
        first = self.row("page", lost)["message_id"]
        with self.store.tx():  # sends that failed before it went out count as claims, not as copies delivered
            self.store.conn.execute("UPDATE phone_messages SET attempts = 4 WHERE kind = 'page' AND item = ?", (lost,))
        for hours, more in ((5.9, 0), (0.2, 1), (11.9, 0), (0.2, 1), (23.9, 0), (0.2, 1), (23.9, 0), (0.2, 1)):
            self.clock.t += hours * 3600
            s.step()
            self.assertEqual(len(self.sends()) - n, more, f"after {hours} more hours")
            n = len(self.sends())
        last = self.sends()[-1]["text"]
        self.assertIn(f"Foreman page {lost}: engine lost", last)
        self.assertRegex(last, r"Still open after \d+ h: sent again\.")
        row = self.row("page", lost)
        self.assertEqual((row["state"], row["attempts"], first in json.loads(row["old_ids"])), ("sent", 8, True))
        self.assertEqual(self.row("page", review)["attempts"], 1, "a page that is not about being stuck goes out once")
        ledger.resolve_page(self.store, lost, "it is back", self.clock.t)
        self.clock.t += 48 * 3600
        s.step()
        self.assertEqual(len(self.sends()), n, "a resolved page is never sent again")

    def test_no_reminders_while_asleep_or_when_switched_off(self):
        s = self.paired_svc()
        lost = self.page(kind="safe_mode")
        s.step()
        n = len(self.sends())
        with self.store.tx():
            self.store.set_state(asleep=1)
        self.clock.t += 30 * 3600
        s.step()
        self.assertEqual(len(self.sends()), n, "asleep: the owner did that")
        with self.store.tx():
            self.store.set_state(asleep=0)
        s.step()
        self.assertEqual(len(self.sends()), n + 1)
        s.close()  # one phone service at a time holds phone.lock
        self.write_config(page_repeat_h=0)
        s2 = self.svc()
        other = self.page(kind="engine_lost", reason="engine mlx-serve unreachable for 121s")
        self.clock.t += 72 * 3600
        s2.step()
        self.assertEqual(len(self.sends()), n + 2, "the new page went out: this service is the one sending")
        self.clock.t += 72 * 3600
        s2.step()
        self.assertEqual(len(self.sends()), n + 2, "page_repeat_h 0: once only")
        self.assertEqual((self.row("page", lost)["attempts"], self.row("page", other)["attempts"]), (2, 1))

    def test_a_draft_about_to_expire_gets_one_warning(self):
        s = self.paired_svc()
        soon, young = self.item(), self.item()
        with self.store.tx():
            ledger.update_item(self.store, soon["id"], produced_at=self.clock.t - 12.5 * DAY)
        n = len(self.sends())
        s.step()
        s.step()
        self.assertIsNotNone(self.row("draft", soon["id"])["message_id"])
        warn = self.sends()[n:]
        n = len(self.sends()) - 1
        self.assertEqual(len(warn), 1, "the drafts go out as videos; the one text is the warning")
        self.assertRegex(warn[0]["text"], rf"This draft \(job {soon['job_id']}\) leaves the review queue in about 36 h: "
                                          r"Approve or Reject it")
        self.assertIn("final files are kept 180 more days", warn[0]["text"])
        self.assertEqual(warn[0]["reply_parameters"]["message_id"], self.row("draft", soon["id"])["message_id"])
        for _ in range(3):
            s.step()
        self.assertEqual(len(self.sends()), n + 1, "once per draft")
        self.assertIsNone(self.row("draft", young["id"])["warned_at"], "a young draft is not warned about")
        s.close()  # one phone service at a time holds phone.lock
        self.write_config(expiry_warn_days=0)
        late = self.item()
        with self.store.tx():
            ledger.update_item(self.store, late["id"], produced_at=self.clock.t - 13.5 * DAY)
        s2 = self.svc()
        for _ in range(3):
            s2.step()
        self.assertEqual(self.row("draft", late["id"])["state"], "sent")
        self.assertIsNone(self.row("draft", late["id"])["warned_at"], "expiry_warn_days 0: no warnings")

    def test_sleep_and_wake_from_the_phone_and_the_cli(self):
        s = self.paired_svc()
        said = self.say(s, "/sleep")
        self.assertIn("Foreman is asleep", said[-1]["params"]["text"])
        st = self.store.state()
        self.assertEqual((st["asleep"], st["asleep_note"]), (1, "from the phone"))
        self.assertIn("asleep", s.status_text())
        self.assertIn("was asleep already", self.say(s, "/sleep")[-1]["params"]["text"])
        code, out = self.cli("status")
        self.assertEqual(code, 0, out)
        self.assertRegex(out, r"asleep +since .*\(from the phone\)")
        self.assertIn("Foreman is awake", self.say(s, "/wake")[-1]["params"]["text"])
        self.assertEqual(self.store.state()["asleep"], 0)
        code, out = self.cli("sleep", "--note", "the sandbox needs the memory")
        self.assertEqual(code, 0, out)
        self.assertIn("Foreman is asleep", out)
        self.assertEqual(self.store.state()["asleep_note"], "the sandbox needs the memory")
        self.assertEqual([e["kind"] for e in self.store.events() if e["kind"] in ("sleep_requested", "woken")],
                         ["sleep_requested", "woken", "sleep_requested"])
        code, out = self.cli("wake")
        self.assertIn("Foreman is awake", out)
        self.assertNotIn("asleep           since", self.cli("status")[1])


if __name__ == "__main__":
    unittest.main()

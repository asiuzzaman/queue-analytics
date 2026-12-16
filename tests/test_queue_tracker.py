import unittest

from queue_analytics.queue_tracker import QueueTracker
from queue_analytics.zone import Zone

ZONE = Zone("q", [(0, 0), (100, 0), (100, 100), (0, 100)])
IN = (40, 20, 60, 80)      # feet at (50, 80): inside
OUT = (240, 20, 260, 80)   # feet at (250, 80): outside


def make(**kw):
    defaults = dict(exit_grace_seconds=1.0, min_wait_seconds=3.0, max_queue=2, alert_after_seconds=5.0,
                    min_hits=1, exit_confirm_seconds=0.0)
    defaults.update(kw)
    return QueueTracker(ZONE, **defaults)


class QueueTrackerTest(unittest.TestCase):
    def test_person_inside_is_counted_with_wait_time(self):
        q = make()
        q.update(0, [(1, IN)])
        s = q.update(4, [(1, IN)])
        self.assertEqual(s.people_in_queue, 1)
        self.assertAlmostEqual(s.current_waits[1], 4)

    def test_person_outside_is_not_counted(self):
        s = make().update(0, [(1, OUT)])
        self.assertEqual(s.people_in_queue, 0)

    def test_short_occlusion_keeps_person_in_queue(self):
        q = make()
        q.update(0, [(1, IN)])
        s = q.update(0.5, [])          # missing for 0.5 s < 1 s grace
        self.assertEqual(s.people_in_queue, 1)

    def test_leaving_records_completed_wait(self):
        q = make()
        q.update(0, [(1, IN)])
        q.update(5, [(1, IN)])
        s = q.update(7, [(1, OUT)])    # gone for 2 s > grace
        self.assertEqual(s.people_in_queue, 0)
        self.assertEqual(s.served_count, 1)
        self.assertAlmostEqual(s.avg_wait, 5)

    def test_passer_by_is_ignored_in_average(self):
        q = make()
        q.update(0, [(1, IN)])
        q.update(1, [(1, IN)])         # only 1 s inside < 3 s min wait
        s = q.update(5, [])
        self.assertEqual(s.served_count, 0)
        self.assertIsNone(s.avg_wait)

    def test_alert_only_after_queue_stays_long(self):
        q = make()
        people = [(1, IN), (2, IN)]
        self.assertFalse(q.update(0, people).alert)
        self.assertFalse(q.update(3, people).alert)
        self.assertTrue(q.update(6, people).alert)

    def test_alert_resets_when_queue_shrinks(self):
        q = make()
        q.update(0, [(1, IN), (2, IN)])
        q.update(6, [(1, IN), (2, IN)])
        q.update(8, [(1, IN)])         # person 2 gone > grace -> 1 person
        s = q.update(9, [(1, IN)])
        self.assertFalse(s.alert)


class ZoneScalingTest(unittest.TestCase):
    def test_polygon_scales_to_video_size(self):
        z = Zone("q", [(100, 100)], (1000, 500)).scaled_to(2000, 1000)
        self.assertEqual(z.polygon, [(200, 200)])



def box_at(x, w=20, h=60, feet_y=80):
    return (x - w / 2, feet_y - h, x + w / 2, feet_y)


class IdSwitchTest(unittest.TestCase):
    def test_id_switch_in_place_is_not_double_counted(self):
        q = make(exit_grace_seconds=2.0)
        q.update(0, [(1, box_at(50))])
        q.update(1, [(1, box_at(50))])
        s = q.update(1.2, [(7, box_at(51))])   # tracker re-labels person 1 as 7
        self.assertEqual(s.people_in_queue, 1)
        self.assertAlmostEqual(s.current_waits[7], 1.2)   # wait time carried over
        self.assertEqual(s.id_merges, 1)

    def test_id_switch_while_moving_uses_predicted_position(self):
        q = make(exit_grace_seconds=2.0)
        for i in range(5):                      # walking right at 10 px per 0.1 s
            q.update(i * 0.1, [(1, box_at(20 + i * 10))])
        # lost for 0.3 s; person kept walking to x=90, then reappears with a new ID
        s = q.update(0.7, [(9, box_at(90))])
        self.assertEqual(s.people_in_queue, 1)
        self.assertIn(9, s.current_waits)

    def test_new_person_far_away_is_counted_separately(self):
        q = make(exit_grace_seconds=2.0)
        q.update(0, [(1, box_at(10))])
        s = q.update(0.5, [(2, box_at(90))])    # 80 px away, person 1 just occluded
        self.assertEqual(s.people_in_queue, 2)
        self.assertEqual(s.id_merges, 0)

    def test_two_visible_people_are_never_merged(self):
        q = make(exit_grace_seconds=2.0)
        q.update(0, [(1, box_at(50))])
        s = q.update(0.1, [(1, box_at(50)), (2, box_at(55))])  # 1 still visible
        self.assertEqual(s.people_in_queue, 2)


class FalseCountTest(unittest.TestCase):
    def test_track_needs_min_hits_before_counting(self):
        q = make(min_hits=3)
        self.assertEqual(q.update(0.0, [(1, IN)]).people_in_queue, 0)
        self.assertEqual(q.update(0.1, [(1, IN)]).people_in_queue, 0)
        self.assertEqual(q.update(0.2, [(1, IN)]).people_in_queue, 1)

    def test_flicker_false_positive_is_dropped_without_grace(self):
        q = make(min_hits=3, exit_grace_seconds=2.0)
        q.update(0.0, [(1, IN)])               # one-frame ghost box
        s = q.update(0.1, [])
        self.assertEqual(s.people_in_queue, 0)
        self.assertEqual(s.served_count, 0)

    def test_confirmed_person_keeps_original_entry_time(self):
        q = make(min_hits=3)
        for t in (0.0, 0.1, 0.2):
            s = q.update(t, [(1, IN)])
        self.assertAlmostEqual(s.current_waits[1], 0.2)

    def test_visible_outside_leaves_after_confirm_not_grace(self):
        q = make(exit_grace_seconds=2.0, exit_confirm_seconds=0.3)
        q.update(0, [(1, IN)])
        self.assertEqual(q.update(0.1, [(1, OUT)]).people_in_queue, 1)   # could be box jitter
        self.assertEqual(q.update(0.5, [(1, OUT)]).people_in_queue, 0)   # clearly left

    def test_jitter_across_edge_resets_exit_timer(self):
        q = make(exit_grace_seconds=2.0, exit_confirm_seconds=0.3)
        q.update(0, [(1, IN)])
        q.update(0.1, [(1, OUT)])
        q.update(0.2, [(1, IN)])
        self.assertEqual(q.update(0.45, [(1, OUT)]).people_in_queue, 1)  # timer restarted at 0.45

    def test_lost_while_heading_out_is_closed(self):
        q = make(exit_grace_seconds=2.0)
        for i in range(5):                      # walking right towards the edge at x=100
            q.update(i * 0.1, [(1, box_at(50 + i * 10))])
        s = q.update(0.8, [])                   # predicted x = 90 + 0.4 s * 100 px/s = 130 > 100
        self.assertEqual(s.people_in_queue, 0)

    def test_lost_while_standing_still_uses_grace(self):
        q = make(exit_grace_seconds=2.0)
        q.update(0, [(1, box_at(50))])
        q.update(0.5, [(1, box_at(50))])
        self.assertEqual(q.update(1.5, []).people_in_queue, 1)           # hidden, not gone


if __name__ == "__main__":
    unittest.main()

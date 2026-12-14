import itertools
from types import SimpleNamespace

from opendbc.car import structs
from opendbc.sunnypilot.car.hyundai.values import HyundaiFlagsSP
from openpilot.selfdrive.controls.radard import RADAR_TO_CAMERA, STICKY_HOLD, KalmanParams, RadarD, StickyMatch, Track, get_lead, \
  low_speed_override_allowed, match_vision_to_track
from openpilot.common.realtime import DT_MDL

KEEPALIVE_TRACKS = HyundaiFlagsSP.RADAR_KEEPALIVE_TRACKS.value


def car(brand="hyundai", flags=KEEPALIVE_TRACKS):
  return structs.CarParams(brand=brand), structs.CarParamsSP(flags=flags)


def track(identifier, d_rel, y_rel, v_rel, v_ego):
  t = Track(identifier, v_rel + v_ego, KalmanParams(DT_MDL))
  t.update(d_rel, y_rel, v_rel, v_rel + v_ego)
  return t


def lead_msg(prob, x=0.0, y=0.0, v=0.0, ystd=0.5, vstd=0.5, xstd=1.0, a=0.0):
  return SimpleNamespace(prob=prob, x=[x], y=[y], v=[v], a=[a], xStd=[xstd], yStd=[ystd], vStd=[vstd])


PINNED_STD = 59874.14  # the driving model's xStd and vStd on the EV6's drives: e**11, every frame


class TestKeepAliveTracksLowSpeed:
  def test_low_speed_override_only_off_for_keepalive_tracks(self):
    assert not low_speed_override_allowed(*car())
    assert low_speed_override_allowed(*car(flags=0))
    assert low_speed_override_allowed(*car(flags=HyundaiFlagsSP.RADAR_KEEPALIVE.value))  # the keep-alive alone reads nothing
    assert low_speed_override_allowed(*car(brand="toyota"))  # other brands' SP flags reuse the bits
    assert not RadarD(*car()).low_speed_override
    assert RadarD(*car(flags=0)).low_speed_override

  def test_no_radar_only_lead_at_low_speed(self):
    # crawling at 1.4 m/s with no camera lead; a stationary point 11 m ahead in the path (the road test's road marking)
    v_ego = 1.4
    tracks = {0: track(0, 11.0, 0.45, -v_ego, v_ego)}
    for CP, CP_SP, present in ((*car(), False), (*car(flags=0), True)):
      lead = get_lead(v_ego, True, tracks, lead_msg(0.0), v_ego, 0.0, CP, CP_SP,
                      low_speed_override=low_speed_override_allowed(CP, CP_SP))
      assert lead["present"] == present

  def test_camera_lead_refined_by_track(self):
    # a car the camera sees 20 m ahead at 8 m/s: the matching radar track gives the lead
    v_ego = 3.0
    tracks = {0: track(0, 20.2, 0.1, 5.0, v_ego), 1: track(1, 9.0, -0.9, -v_ego, v_ego)}
    CP, CP_SP = car()
    lead = get_lead(v_ego, True, tracks, lead_msg(0.9, x=20.0 + RADAR_TO_CAMERA, y=-0.1, v=8.0), v_ego, 0.9, CP, CP_SP,
                    low_speed_override=low_speed_override_allowed(CP, CP_SP))
    assert lead["present"] and lead["radar"]
    assert lead["radarTrackId"] == 0
    assert abs(lead["dRel"] - 20.2) < 1e-6


class FakeSM:
  def __init__(self, v_ego):
    lead = SimpleNamespace(prob=0.0, x=[0.0], y=[0.0], v=[0.0], a=[0.0], xStd=[1.0], yStd=[1.0], vStd=[1.0])
    self.msgs = {'carState': SimpleNamespace(vEgo=v_ego),
                 'modelV2': SimpleNamespace(velocity=SimpleNamespace(x=[v_ego]), leadsV3=[lead, lead])}
    self.seen = {'modelV2': True}
    self.recv_frame = {'carState': 1}
    self.logMonoTime = {'modelV2': 0}

  def __getitem__(self, k):
    return self.msgs[k]

  def all_checks(self):
    return True


class TestKeepAliveTracksThroughRadard:
  def test_one_missed_message_keeps_radards_track(self):
    # the car's message (0x210) missed for one radar cycle: radard keeps the car's Track (its Kalman state), and its weak
    # second return in 0x211 stays hidden (code review)
    from opendbc.sunnypilot.car.hyundai.tests.test_radar_keepalive_tracks import TestRadarTracks
    feeder = TestRadarTracks('test_track_ids')
    feeder.setUp()
    RD = RadarD(feeder.RI.CP, feeder.RI.CP_SP)
    sm = FakeSM(10.0)

    def cycle(car_d, skip=()):
      rr = feeder.feed_tracks([(car_d, 0.3, -1.5, 8), None, (car_d + 4.2, 0.6, -1.4, -14)], skip=skip)
      RD.update(sm, rr)
      return sorted(round(pt.dRel, 1) for pt in rr.points)

    assert cycle(20.0) == [20.0]
    (car_id,) = RD.tracks
    car_track = RD.tracks[car_id]
    assert cycle(19.9, skip=(0x210,)) == [20.0]
    assert RD.tracks[car_id] is car_track
    assert cycle(19.8) == [19.8]
    assert RD.tracks[car_id] is car_track


def held(track_id, d, x):
  # a StickyMatch holding track_id, which upstream matched (often) while the camera read it at x m when it was d m out; the
  # radar measures it
  m = StickyMatch()
  m.track_id, m.ratios, m.measured = track_id, {track_id: (d / x, 50)}, {track_id}
  return m


def point(track_id, d_rel, y_rel, v_rel, measured=True):
  pt = structs.RadarData.RadarPoint(trackId=track_id, dRel=d_rel, yRel=y_rel, vRel=v_rel)
  pt.deprecated.measured = measured
  return pt


def cam(x, v, y=0.0, ystd=0.5, a=0.0):
  # the camera's lead x m out, with xStd and vStd pinned as the driving model's are
  return lead_msg(0.9, x=x + RADAR_TO_CAMERA, y=y, v=v, ystd=ystd, xstd=PINNED_STD, vstd=PINNED_STD, a=a)


class TestKeepAliveTracksStickyMatch:
  # with xStd and vStd pinned, prob() ranks tracks by lateral offset alone: a track centred on the camera's lead but far
  # off its distance is upstream's best, not sane, so upstream gives the camera's distance though a track matches
  def test_far_lead_keeps_its_track(self):
    v_ego = 15.0
    tracks = {7: track(7, 118.0, 0.6, -1.0, v_ego), 9: track(9, 160.0, 0.0, -1.0, v_ego)}
    lead = cam(100.0, 14.0)
    assert match_vision_to_track(v_ego, lead, tracks) is None
    assert held(7, 118.0, 100.0)(v_ego, lead, tracks) is tracks[7]

  def test_near_lead_keeps_its_track(self):
    v_ego = 10.0
    tracks = {7: track(7, 22.0, 0.6, -1.0, v_ego), 9: track(9, 60.0, 0.0, -1.0, v_ego)}
    lead = cam(21.0, 9.0)
    assert match_vision_to_track(v_ego, lead, tracks) is None
    assert held(7, 22.0, 21.0)(v_ego, lead, tracks) is tracks[7]

  def test_only_within_upstreams_gate(self):
    # never a track upstream's 25%/5 m gate rejects: 7.5 m off the camera's 10 m, or the old lead 78 m out when the camera's
    # lead is a car that cut in at 60 m (code review)
    for v_ego, d, x, v in ((5.0, 17.5, 10.0, 4.0), (25.0, 78.0, 60.0, 23.5)):
      tracks = {7: track(7, d, 0.3, v - v_ego, v_ego)}
      assert held(7, d, x)(v_ego, cam(x, v), tracks) is None

  def test_upstream_match_wins(self):
    # a wrong nearer track held (a road marking) gives way to the car upstream's gate matches (code review)
    v_ego = 3.0
    tracks = {7: track(7, 10.0, 0.2, -v_ego, v_ego), 8: track(8, 15.2, 0.0, -1.0, v_ego)}
    m = held(7, 10.0, 15.0)
    assert m(v_ego, lead_msg(0.9, x=15.0 + RADAR_TO_CAMERA, y=0.0, v=2.0), tracks) is tracks[8]
    assert m.track_id == 8 and abs(m.ratios[8][0] - 15.2 / 15.0) < 1e-6

  def test_competing_track_let_go(self):
    # another track that might be the camera's lead lets go of the held one (the camera's lead, as upstream): a car cut
    # in with a track (code review), clutter short of the car or a return beyond it in a queue (code review), the car
    # itself while a wrong track is held (code review). Sticky never picks a track upstream didn't
    for v_ego, held_d, other_d, x, v in ((20.0, 40.0, 33.5, 33.0, 18.0),  # cut-in
                                          (3.0, 14.2, 10.5, 14.0, 0.2),   # clutter short of the car
                                          (3.0, 14.2, 16.5, 16.0, 0.2),   # a return beyond it
                                          (0.5, 9.4, 4.0, 6.8, 0.5)):     # the car's track, its second return held
      tracks = {7: track(7, held_d, 0.6, v - v_ego, v_ego), 8: track(8, other_d, 0.4, v - v_ego, v_ego),
                9: track(9, 4 * x + 30, 0.0, -1.0, v_ego)}
      lead = cam(x, v)
      assert match_vision_to_track(v_ego, lead, tracks) is None
      m = held(7, held_d, x)
      assert m(v_ego, lead, tracks) is None and m.track_id is None
      del tracks[8]
      assert held(7, held_d, x)(v_ego, lead, tracks) is tracks[7]  # alone it's kept

  def test_braking_cut_in_let_go(self):
    # a car cuts in 35 m out braking hard, 4.5 m/s slower than the camera (lagging) says: it still lets go (code review)
    v_ego = 20.0
    tracks = {3: track(3, 40.0, 0.3, 0.0, v_ego), 5: track(5, 35.0, 0.6, -6.0, v_ego), 9: track(9, 150.0, 0.0, 0.0, v_ego)}
    lead = cam(35.0, 18.5)
    assert match_vision_to_track(v_ego, lead, tracks) is None
    assert held(3, 40.0, 35.0)(v_ego, lead, tracks) is None
    del tracks[5]
    assert held(3, 40.0, 35.0)(v_ego, lead, tracks) is tracks[3]  # alone (the cut-in untracked, read where usual) it's kept

  def test_camera_reading_off_usual_let_go(self):
    # the camera reading the track nearer than usual (a car cut in, no track yet) or farther (the camera's lead is now a
    # car beyond it: the old one turning off) (code review); as usual, kept
    v_ego = 25.0
    tracks = {7: track(7, 72.0, 0.3, -1.5, v_ego), 9: track(9, 120.0, 0.0, -1.5, v_ego)}
    lead = cam(60.0, 23.5)
    assert held(7, 72.0, 70.0)(v_ego, lead, tracks) is None
    assert held(7, 72.0, 61.0)(v_ego, lead, tracks) is tracks[7]
    v_ego = 15.0
    tracks = {7: track(7, 30.0, 0.3, -1.0, v_ego), 9: track(9, 100.0, 0.0, -1.0, v_ego)}
    assert held(7, 30.0, 29.5)(v_ego, cam(37.0, 15.0), tracks) is None
    assert held(7, 30.0, 29.5)(v_ego, cam(29.5, 14.0), tracks) is tracks[7]

  def test_tracked_cut_in_faster_than_the_camera_says_let_go(self):
    # a car cuts in with a track, 4 m/s faster than the camera's (lagging) speed for it: still a competitor (code review)
    v_ego = 20.0
    tracks = {1: track(1, 40.0, 0.5, -3.0, v_ego), 2: track(2, 35.0, 0.0, -1.0, v_ego), 3: track(3, 150.0, 0.4, -1.0, v_ego)}
    lead = cam(34.5, 15.0, y=-0.4)
    assert match_vision_to_track(v_ego, lead, tracks) is None
    assert held(1, 40.0, 39.5)(v_ego, lead, tracks) is None
    del tracks[2]
    assert held(1, 40.0, 39.5)(v_ego, lead, tracks) is tracks[1]

  def test_coasted_track_not_held(self):
    # the radar predicting a track it lost (coasted, RadarPoint.deprecated.measured False) isn't held (code review)
    v_ego = 15.0
    tracks = {7: track(7, 118.0, 0.6, -1.0, v_ego), 9: track(9, 160.0, 0.0, -1.0, v_ego)}
    m = held(7, 118.0, 100.0)
    m.measured = set()
    assert m(v_ego, cam(100.0, 14.0), tracks) is None

  def test_hold_ends(self):
    # held at most STICKY_HOLD since upstream last matched the track, whatever else goes wrong (code review)
    v_ego = 15.0
    tracks = {7: track(7, 118.0, 0.6, -1.0, v_ego), 9: track(9, 160.0, 0.0, -1.0, v_ego)}
    m = held(7, 118.0, 100.0)
    got = [m(v_ego, cam(100.0, 14.0), tracks) for _ in range(int(STICKY_HOLD / DT_MDL) + 5)]
    assert all(g is tracks[7] for g in got[:int(STICKY_HOLD / DT_MDL)]) and not any(got[int(STICKY_HOLD / DT_MDL):])

  def test_braking_cut_in_beyond_8_mps_let_go(self):
    # a car cuts in braking 9.5 m/s slower than the camera's (lagging) speed for it: upstream would accept it, so it
    # competes (code review)
    v_ego = 20.0
    tracks = {3: track(3, 40.0, 0.3, 0.0, v_ego), 5: track(5, 35.0, 0.6, -11.0, v_ego), 9: track(9, 150.0, 0.0, 0.0, v_ego)}
    lead = cam(35.0, 18.5)
    assert match_vision_to_track(v_ego, lead, tracks) is None
    assert held(3, 40.0, 35.0)(v_ego, lead, tracks) is None

  def test_stray_match_not_held(self):
    # upstream matched the track only a few times (one frame's lateral noise): not held (code review)
    v_ego = 15.0
    tracks = {7: track(7, 118.0, 0.6, -1.0, v_ego), 9: track(9, 160.0, 0.0, -1.0, v_ego)}
    for n, kept in ((1, False), (9, False), (10, True)):
      m = held(7, 118.0, 100.0)
      m.ratios[7] = (1.18, n)
      assert (m(v_ego, cam(100.0, 14.0), tracks) is tracks[7]) == kept, n

  def test_braking_lead_kept(self):
    # the model's speed lags a braking lead: a track up to STICKY_SPEED[0] slower than the camera's lead is kept while the
    # lead or the track brakes, and only STICKY_SPEED[1] otherwise (a car slowing to turn off, a stationary return) (code
    # review); never one faster by STICKY_SPEED[1]
    v_ego = 20.0
    for v_track, a_cam, kept in ((16.0, -3.0, True), (16.0, 0.0, False), (11.0, -3.0, False), (24.0, -3.0, False), (18.0, 0.0, True)):
      tracks = {7: track(7, 31.0, 0.3, v_track - v_ego, v_ego), 9: track(9, 90.0, 0.0, -1.0, v_ego)}
      lead = cam(30.0, 20.0, a=a_cam)
      assert match_vision_to_track(v_ego, lead, tracks) is None
      assert (held(7, 31.0, 30.0)(v_ego, lead, tracks) is tracks[7]) == kept, (v_track, a_cam)

  def test_track_out_of_the_lane_let_go(self):
    # the matched car moved over a lane; the camera's lead (in ours) 60 m out; the lane bound is capped however unsure the
    # camera is (code review)
    v_ego = 15.0
    lead = cam(60.0, 14.0, ystd=1.8)
    for y, kept in ((3.4, False), (0.3, True)):
      tracks = {7: track(7, 70.0, y, -1.0, v_ego), 9: track(9, 140.0, 0.0, -1.0, v_ego)}
      assert match_vision_to_track(v_ego, lead, tracks) is None
      assert (held(7, 70.0, 60.0)(v_ego, lead, tracks) is tracks[7]) == kept

  def test_other_speed_let_go(self):
    # the held car keeps going at 26 m/s, the camera's lead (a cut-in with no track yet) at 12 m/s (code review); the
    # bound is STICKY_SPEED whatever the model's vStd (pinned)
    v_ego = 20.0
    lead = cam(60.0, 12.0)
    for v_rel, kept in ((6.0, False), (-6.5, True)):
      tracks = {7: track(7, 70.0, 0.3, v_rel, v_ego), 9: track(9, 140.0, 0.0, v_rel, v_ego)}
      assert match_vision_to_track(v_ego, lead, tracks) is None
      assert (held(7, 70.0, 60.0)(v_ego, lead, tracks) is tracks[7]) == kept

  def test_through_radard_no_flicker(self):
    # the camera's lateral wobbling: on some frames a car 160 m out is the most central track, upstream's best, not sane.
    # The lead stays the radar's with the keep-alive tracks (each upstream match restarting STICKY_HOLD), and flickers
    # between the two as upstream otherwise
    for flags, want_flicker in ((KEEPALIVE_TRACKS, False), (0, True)):
      RD = RadarD(*car(flags=flags))
      sm = FakeSM(15.0)
      radar = []
      for i in range(120):
        lead = SimpleNamespace(prob=0.95, x=[100.0 + RADAR_TO_CAMERA], y=[0.0 if i % 2 else -0.5], v=[14.0], a=[0.0],
                               xStd=[PINNED_STD], yStd=[0.5], vStd=[PINNED_STD])
        sm.msgs['modelV2'] = SimpleNamespace(velocity=SimpleNamespace(x=[15.0]), leadsV3=[lead, lead])
        rr = structs.RadarData(points=[point(3, 104.0 - 0.02 * i, 0.0, -1.0), point(4, 160.0, 0.6, -1.0)])
        RD.update(sm, rr)
        radar.append(RD.radar_state.leadOne.radar)
      flips = sum(a != b for a, b in itertools.pairwise(radar[25:]))
      assert (flips > 5) == want_flicker, (flags, radar)

  def test_through_radard_cut_in_without_a_track(self):
    # a car 30 m out the camera reads 0.5 m short; a car cuts in with no track yet, the camera's lead stepping to 25 m or
    # sliding there over 2 s: the camera's lead from about 25.6 m, never the old track's again (code review). The usual
    # reading is only learnt from upstream's matches, so the slide doesn't become it
    for slide in (1, 40):
      RD = RadarD(*car())
      sm = FakeSM(15.0)
      radar, xs = [], []
      for i in range(70):
        x = 29.5 if i < 20 else max(25.0, 29.5 - 4.5 * (i - 19) / slide)
        lead = SimpleNamespace(prob=0.95, x=[x + RADAR_TO_CAMERA], y=[-0.4 if i < 12 else 0.0], v=[14.0], a=[0.0],
                               xStd=[PINNED_STD], yStd=[0.5], vStd=[PINNED_STD])
        sm.msgs['modelV2'] = SimpleNamespace(velocity=SimpleNamespace(x=[15.0]), leadsV3=[lead, lead])
        rr = structs.RadarData(points=[point(3, 30.0, 0.4, -1.0), point(4, 90.0, 0.0, -1.0)])
        RD.update(sm, rr)
        radar.append(RD.radar_state.leadOne.radar)
        xs.append(x)
      first_camera = radar.index(False)
      assert first_camera > 12 and not any(radar[first_camera:]), (slide, radar)
      # let go by the camera's reading (~25.6 m), or by STICKY_HOLD since upstream's last match (frame 11) if sooner
      assert 25.0 <= xs[first_camera] <= 25.7 or first_camera == 12 + int(STICKY_HOLD / DT_MDL), (slide, first_camera, xs[first_camera])

  def test_through_radard_lead_lost_lets_go(self):
    # the camera loses its lead for a second (no match tried): the track isn't held when a lead comes back, only an
    # upstream match picks it again
    RD = RadarD(*car())
    sm = FakeSM(15.0)
    radar = []
    for i in range(40):
      prob = 0.0 if 3 <= i < 23 else 0.95
      lead = SimpleNamespace(prob=prob, x=[29.5 + RADAR_TO_CAMERA], y=[-0.4 if i < 3 else 0.0], v=[14.0], a=[0.0],
                             xStd=[PINNED_STD], yStd=[0.5], vStd=[PINNED_STD])
      sm.msgs['modelV2'] = SimpleNamespace(velocity=SimpleNamespace(x=[15.0]), leadsV3=[lead, lead])
      rr = structs.RadarData(points=[point(3, 30.0, 0.4, -1.0), point(4, 90.0, 0.0, -1.0)])
      RD.update(sm, rr)
      radar.append(RD.radar_state.leadOne.present and RD.radar_state.leadOne.radar)
    assert all(radar[:3]) and not any(radar[23:]), radar

  def test_through_radard_slow_cut_in_learnt(self):
    # the camera's reading slides from the car at 30 m to an untracked car cutting in at 25 m while upstream still matches
    # the old track, so the usual offset learns the slide; when upstream stops matching it, the hold ends by STICKY_HOLD
    # (code review)
    RD = RadarD(*car())
    sm = FakeSM(15.0)
    radar = []
    for i in range(130):
      x = 29.5 if i < 20 else max(25.0, 29.5 - 4.5 * (i - 20) / 40)
      lead = SimpleNamespace(prob=0.95, x=[x + RADAR_TO_CAMERA], y=[0.0 if i < 60 else -0.6], v=[14.0], a=[0.0],
                             xStd=[PINNED_STD], yStd=[0.5], vStd=[PINNED_STD])
      sm.msgs['modelV2'] = SimpleNamespace(velocity=SimpleNamespace(x=[15.0]), leadsV3=[lead, lead])
      RD.update(sm, structs.RadarData(points=[point(3, 30.0, 0.0, -1.0), point(4, 90.0, 0.6, -1.0)]))
      radar.append(RD.radar_state.leadOne.radar)
    n = int(STICKY_HOLD / DT_MDL)
    assert all(radar[:60]) and not any(radar[60 + n:]), radar

  def test_through_radard_slow_cut_in_wobbling(self):
    # as above, the camera's lateral wobbling: upstream matches the old car every other frame (restarting STICKY_HOLD)
    # and gives the camera's lead on the others. Sticky must not turn those into the old car's distance (code review)
    RD = RadarD(*car())
    sm = FakeSM(15.0)
    radar = []
    for i in range(200):
      x = 29.5 if i < 20 else max(25.0, 29.5 - 4.5 * (i - 20) / 40)
      lead = SimpleNamespace(prob=0.95, x=[x + RADAR_TO_CAMERA], y=[0.0 if i % 2 else -0.5], v=[14.0], a=[0.0],
                             xStd=[PINNED_STD], yStd=[0.5], vStd=[PINNED_STD])
      sm.msgs['modelV2'] = SimpleNamespace(velocity=SimpleNamespace(x=[15.0]), leadsV3=[lead, lead])
      RD.update(sm, structs.RadarData(points=[point(3, 30.0, 0.0, -1.0), point(4, 160.0, 0.6, -1.0)]))
      radar.append(RD.radar_state.leadOne.radar)
    assert all(radar[1::2]) and all(radar[20:30:2]) and not any(radar[70::2]), radar

  def test_through_radard_coasted_not_held(self):
    # the held car's track coasting (radar's prediction): let go at once; measured again, only upstream picks it up
    for coasting, want in ((False, True), (True, False)):
      RD = RadarD(*car())
      sm = FakeSM(15.0)
      radar = []
      for i in range(30):
        lead = SimpleNamespace(prob=0.95, x=[29.5 + RADAR_TO_CAMERA], y=[-0.4 if i < 12 else 0.0], v=[14.0], a=[0.0],
                               xStd=[PINNED_STD], yStd=[0.5], vStd=[PINNED_STD])
        sm.msgs['modelV2'] = SimpleNamespace(velocity=SimpleNamespace(x=[15.0]), leadsV3=[lead, lead])
        RD.update(sm, structs.RadarData(points=[point(3, 30.0, 0.4, -1.0, measured=not (coasting and i >= 20)),
                                                point(4, 90.0, 0.0, -1.0)]))
        radar.append(RD.radar_state.leadOne.radar)
      assert all(radar[:20]) and all(radar[20:]) == want, (coasting, radar)

  def test_through_radard_step_while_upstream_matches(self):
    # an untracked car cuts in 5 m ahead of the car at 30 m; upstream keeps matching the old car for 7.5 s (within its
    # gate, the most central), then not: its usual reading wasn't learnt from those, so it isn't held
    RD = RadarD(*car())
    sm = FakeSM(15.0)
    radar = []
    for i in range(200):
      x = 29.5 if i < 20 else 25.0
      lead = SimpleNamespace(prob=0.95, x=[x + RADAR_TO_CAMERA], y=[0.0 if i < 170 else -0.6], v=[14.0], a=[0.0],
                             xStd=[PINNED_STD], yStd=[0.5], vStd=[PINNED_STD])
      sm.msgs['modelV2'] = SimpleNamespace(velocity=SimpleNamespace(x=[15.0]), leadsV3=[lead, lead])
      RD.update(sm, structs.RadarData(points=[point(3, 30.0, 0.0, -1.0), point(4, 90.0, 0.6, -1.0)]))
      radar.append(RD.radar_state.leadOne.radar)
    assert all(radar[:170]) and not any(radar[170:]), radar

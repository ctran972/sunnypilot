from types import SimpleNamespace

from opendbc.car import structs
from opendbc.sunnypilot.car.hyundai.values import HyundaiFlagsSP
from openpilot.selfdrive.controls.radard import RADAR_TO_CAMERA, KalmanParams, RadarD, Track, get_lead, low_speed_override_allowed
from openpilot.common.realtime import DT_MDL

KEEPALIVE_TRACKS = HyundaiFlagsSP.RADAR_KEEPALIVE_TRACKS.value


def car(brand="hyundai", flags=KEEPALIVE_TRACKS):
  return structs.CarParams(brand=brand), structs.CarParamsSP(flags=flags)


def track(identifier, d_rel, y_rel, v_rel, v_ego):
  t = Track(identifier, v_rel + v_ego, KalmanParams(DT_MDL))
  t.update(d_rel, y_rel, v_rel, v_rel + v_ego)
  return t


def lead_msg(prob, x=0.0, y=0.0, v=0.0):
  return SimpleNamespace(prob=prob, x=[x], y=[y], v=[v], a=[0.0], xStd=[1.0], yStd=[0.5], vStd=[0.5])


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

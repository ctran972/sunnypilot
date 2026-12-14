#!/usr/bin/env python3
import math
import numpy as np
from collections import deque
from collections.abc import Callable
from typing import Any

import capnp
from openpilot.cereal import messaging, log, custom
from opendbc.car.structs import car
from openpilot.common.filter_simple import FirstOrderFilter
from openpilot.common.params import Params
from openpilot.common.realtime import DT_MDL, Priority, config_realtime_process
from openpilot.common.swaglog import cloudlog
from openpilot.common.simple_kalman import KF1D

from opendbc.car import structs
from opendbc.car.hyundai.values import HyundaiFlags
from opendbc.sunnypilot.car.hyundai.values import HyundaiFlagsSP


# Default lead acceleration decay set to 50% at 1s
_LEAD_ACCEL_TAU = 1.5

# radar tracks
SPEED, ACCEL = 0, 1     # Kalman filter states enum

# stationary qualification parameters
V_EGO_STATIONARY = 4.   # no stationary object flag below this speed

RADAR_TO_CAMERA = 1.52  # RADAR is ~ 1.5m ahead from center of mesh frame


class KalmanParams:
  def __init__(self, dt: float):
    # Lead Kalman Filter params, calculating K from A, C, Q, R requires the control library.
    # hardcoding a lookup table to compute K for values of radar_ts between 0.01s and 0.2s
    assert dt > .01 and dt < .2, "Radar time step must be between .01s and 0.2s"
    self.A = [[1.0, dt], [0.0, 1.0]]
    self.C = [1.0, 0.0]
    #Q = np.matrix([[10., 0.0], [0.0, 100.]])
    #R = 1e3
    #K = np.matrix([[ 0.05705578], [ 0.03073241]])
    dts = [i * 0.01 for i in range(1, 21)]
    K0 = [0.12287673, 0.14556536, 0.16522756, 0.18281627, 0.1988689,  0.21372394,
          0.22761098, 0.24069424, 0.253096,   0.26491023, 0.27621103, 0.28705801,
          0.29750003, 0.30757767, 0.31732515, 0.32677158, 0.33594201, 0.34485814,
          0.35353899, 0.36200124]
    K1 = [0.29666309, 0.29330885, 0.29042818, 0.28787125, 0.28555364, 0.28342219,
          0.28144091, 0.27958406, 0.27783249, 0.27617149, 0.27458948, 0.27307714,
          0.27162685, 0.27023228, 0.26888809, 0.26758976, 0.26633338, 0.26511557,
          0.26393339, 0.26278425]
    self.K = [[np.interp(dt, dts, K0)], [np.interp(dt, dts, K1)]]


class Track:
  def __init__(self, identifier: int, v_lead: float, kalman_params: KalmanParams):
    self.identifier = identifier
    self.cnt = 0
    self.aLeadTau = FirstOrderFilter(_LEAD_ACCEL_TAU, 0.45, DT_MDL)
    self.K_A = kalman_params.A
    self.K_C = kalman_params.C
    self.K_K = kalman_params.K
    self.kf = KF1D([[v_lead], [0.0]], self.K_A, self.K_C, self.K_K)

  def update(self, d_rel: float, y_rel: float, v_rel: float, v_lead: float):
    # relative values, copy
    self.dRel = d_rel   # LONG_DIST
    self.yRel = y_rel   # -LAT_DIST
    self.vRel = v_rel   # REL_SPEED
    self.vLead = v_lead

    # computed velocity and accelerations
    if self.cnt > 0:
      self.kf.update(self.vLead)

    self.vLeadK = float(self.kf.x[SPEED][0])
    self.aLeadK = float(self.kf.x[ACCEL][0])

    # Learn if constant acceleration
    if abs(self.aLeadK) < 0.5:
      self.aLeadTau.x = _LEAD_ACCEL_TAU
    else:
      self.aLeadTau.update(0.0)

    self.cnt += 1

  def get_RadarState(self, model_prob: float = 0.0):
    return {
      "dRel": float(self.dRel),
      "yRel": float(self.yRel),
      "vRel": float(self.vRel),
      "vLead": float(self.vLead),
      "vLeadK": float(self.vLeadK),
      "aLeadK": float(self.aLeadK),
      "aLeadTau": float(self.aLeadTau.x),
      "present": True,
      "modelProb": model_prob,
      "radar": True,
      "radarTrackId": self.identifier,
    }

  def potential_low_speed_lead(self, v_ego: float):
    # stop for stuff in front of you and low speed, even without model confirmation
    # Radar points closer than 0.75, are almost always glitches on toyota radars
    return abs(self.yRel) < 1.0 and (v_ego < V_EGO_STATIONARY) and (0.75 < self.dRel < 25)

  def __str__(self):
    ret = f"x: {self.dRel:4.1f}  y: {self.yRel:4.1f}  v: {self.vRel:4.1f}  a: {self.aLeadK:4.1f}"
    return ret


def laplacian_pdf(x: float, mu: float, b: float):
  b = max(b, 1e-4)
  return math.exp(-abs(x-mu)/b)


def match_vision_to_track(v_ego: float, lead: capnp._DynamicStructReader, tracks: dict[int, Track]):
  offset_vision_dist = lead.x[0] - RADAR_TO_CAMERA

  def prob(c):
    prob_d = laplacian_pdf(c.dRel, offset_vision_dist, lead.xStd[0])
    prob_y = laplacian_pdf(c.yRel, -lead.y[0], lead.yStd[0])
    prob_v = laplacian_pdf(c.vRel + v_ego, lead.v[0], lead.vStd[0])

    # This isn't exactly right, but it's a good heuristic
    return prob_d * prob_y * prob_v

  track = max(tracks.values(), key=prob)

  # if no 'sane' match is found return -1
  # stationary radar points can be false positives
  dist_sane = abs(track.dRel - offset_vision_dist) < max([(offset_vision_dist)*.25, 5.0])
  vel_sane = (abs(track.vRel + v_ego - lead.v[0]) < 10) or (v_ego + track.vRel > 3)
  if dist_sane and vel_sane:
    return track
  else:
    return None


# the radar keep-alive tracks (Hyundai HDA II): on a 2023 Kia EV6's road test the lead flipped between the radar's distance
# and the camera's 10 times a minute, nearly all for the same car. The driving model's xStd and vStd are pinned at ~6e4,
# so match_vision_to_track's prob() ranks tracks by lateral offset alone and its pick is often another track, not sane,
# while the one it matched last still is. StickyMatch keeps that track on such frames, only while it is unambiguous: the
# radar measures it (not coasting), it passes upstream's distance gate, is still the camera's lead by speed, lane and the
# camera's usual reading of it, no other track is a candidate, and upstream matched it within STICKY_HOLD. Otherwise it
# lets go (the camera's lead, as upstream): it never picks a track upstream didn't, and any match upstream finds wins
STICKY_LAT = (1.5, 1.8)  # m from the camera's lead: at least, at most (in its lane, however unsure the camera is)
# m/s from the camera's lead speed (not from vStd, pinned): the track may be up to [0] slower while the lead brakes (the
# model's speed lags it), else [1] either way; same-car p99 on the logged drives 2.0-2.8
STICKY_SPEED = (8.0, 3.0)
STICKY_BRAKING = -1.0  # m/s^2: the camera's lead, or the track, braking
# usual reading: the track's distance over the camera's (its bias is about proportional), learnt from upstream's matches
# only: the first STICKY_RATIO_FIRST averaged (no hold before them: a stray match isn't held), then low-passed slowly
# from those within half of STICKY_JUMP of it, so a slow drift is learnt and a step to another car isn't, though
# upstream keeps matching the track (kept per track, across holds). A reading STICKY_JUMP off it (of the distance, m
# floor), either way, may be another car (one cut in with no track yet, or the camera's lead now beyond it): not held
STICKY_JUMP = (0.15, 1.5)
STICKY_RATIO_FIRST, STICKY_RATIO_ALPHA = 10, 0.02
STICKY_HOLD = 2.0  # s held at most since upstream last matched the track: whatever else goes wrong, it ends


def track_sane(v_ego: float, lead: capnp._DynamicStructReader, c: Track) -> bool:
  # match_vision_to_track's sanity gate, for any track
  offset_vision_dist = lead.x[0] - RADAR_TO_CAMERA
  dist_sane = abs(c.dRel - offset_vision_dist) < max([(offset_vision_dist)*.25, 5.0])
  vel_sane = (abs(c.vRel + v_ego - lead.v[0]) < 10) or (v_ego + c.vRel > 3)
  return dist_sane and vel_sane


class StickyMatch:
  """match_vision_to_track for one lead, keeping the track it matched last while that is unambiguous (above)."""
  def __init__(self):
    self.track_id: int | None = None
    self.held = 0  # frames held since upstream's last match
    self.ratios: dict[int, tuple[float, int]] = {}  # trackId: (usual reading, upstream's matches learnt from)
    self.measured: set[int] = set()  # trackIds the radar measures this cycle (RadarPoint.deprecated.measured), set by RadarD

  def reset(self):
    self.track_id = None

  def __call__(self, v_ego: float, lead: capnp._DynamicStructReader, tracks: dict[int, Track]):
    vision_dist = lead.x[0] - RADAR_TO_CAMERA
    for gone in [k for k in self.ratios if k not in tracks]:
      del self.ratios[gone]

    best = match_vision_to_track(v_ego, lead, tracks)
    if best is not None:
      ratio, n = self.ratios.get(best.identifier, (0., 0))
      reading = best.dRel / max(vision_dist, 1.)
      if n < STICKY_RATIO_FIRST:
        n += 1
        ratio += (reading - ratio) / n
      elif self.off_usual(best, ratio, vision_dist) < 0.5:
        ratio += STICKY_RATIO_ALPHA * (reading - ratio)
      self.ratios[best.identifier] = (ratio, n)
      self.track_id, self.held = best.identifier, 0
      return best

    prev = tracks.get(self.track_id) if self.track_id is not None else None
    ratio, n = self.ratios.get(self.track_id, (0., 0)) if self.track_id is not None else (0., 0)
    if prev is not None and n >= STICKY_RATIO_FIRST and self.track_id in self.measured and self.held < STICKY_HOLD / DT_MDL and \
       self.off_usual(prev, ratio, vision_dist) <= 1. and self.plausible(v_ego, lead, prev) and \
       not any(c is not prev and self.competes(v_ego, lead, c) for c in tracks.values()):
      self.held += 1
      return prev
    self.track_id = None
    return None

  @staticmethod
  def off_usual(c: Track, ratio: float, vision_dist: float) -> float:
    # how far the camera reads the track off its usual, in STICKY_JUMP
    return abs(c.dRel - ratio * vision_dist) / max(vision_dist * STICKY_JUMP[0], STICKY_JUMP[1])

  @staticmethod
  def in_lane(lead: capnp._DynamicStructReader, c: Track) -> bool:
    return abs(c.yRel + lead.y[0]) < min(max(STICKY_LAT[0], 2 * lead.yStd[0]), STICKY_LAT[1])

  @staticmethod
  def plausible(v_ego: float, lead: capnp._DynamicStructReader, c: Track) -> bool:
    # the held track: upstream's distance gate, and the camera's lead by speed and lane
    vision_dist = lead.x[0] - RADAR_TO_CAMERA
    dv = c.vRel + v_ego - lead.v[0]
    braking = lead.a[0] < STICKY_BRAKING or c.aLeadK < STICKY_BRAKING
    return (abs(c.dRel - vision_dist) < max(vision_dist * .25, 5.0) and -STICKY_SPEED[0 if braking else 1] < dv < STICKY_SPEED[1] and
            StickyMatch.in_lane(lead, c))

  @staticmethod
  def competes(v_ego: float, lead: capnp._DynamicStructReader, c: Track) -> bool:
    # another track upstream would accept as the camera's lead, in its lane: the held one is let go (the camera's lead)
    return track_sane(v_ego, lead, c) and StickyMatch.in_lane(lead, c)


def get_RadarState_from_vision(lead_msg: capnp._DynamicStructReader, v_ego: float, model_v_ego: float, lead_prob: float):
  lead_v_rel_pred = lead_msg.v[0] - model_v_ego
  return {
    "dRel": float(lead_msg.x[0] - RADAR_TO_CAMERA),
    "yRel": float(-lead_msg.y[0]),
    "vRel": float(lead_v_rel_pred),
    "vLead": float(v_ego + lead_v_rel_pred),
    "vLeadK": float(v_ego + lead_v_rel_pred),
    "aLeadK": float(lead_msg.a[0]),
    "aLeadTau": 0.3,
    "modelProb": float(lead_prob),
    "present": True,
    "radar": False,
    "radarTrackId": -1,
  }


def get_lead(v_ego: float, ready: bool, tracks: dict[int, Track], lead_msg: capnp._DynamicStructReader,
             model_v_ego: float, lead_prob: float, CP: structs.CarParams, CP_SP: structs.CarParamsSP,
             low_speed_override: bool = True, match: Callable[..., Track | None] = match_vision_to_track) -> dict[str, Any]:
  # Determine leads, this is where the essential logic happens
  if len(tracks) > 0 and ready and lead_prob > .5:
    track = match(v_ego, lead_msg, tracks)
  else:
    track = None

  lead_dict = {'present': False}
  if track is not None:
    lead_dict = track.get_RadarState(lead_prob)
    lead_dict = get_custom_yrel(CP, CP_SP, lead_dict, lead_msg)
  elif (track is None) and ready and (lead_prob > .5):
    lead_dict = get_RadarState_from_vision(lead_msg, v_ego, model_v_ego, lead_prob)

  if low_speed_override:
    low_speed_tracks = [c for c in tracks.values() if c.potential_low_speed_lead(v_ego)]
    if len(low_speed_tracks) > 0:
      closest_track = min(low_speed_tracks, key=lambda c: c.dRel)

      # Only choose new track if it is actually closer than the previous one
      if (not lead_dict['present']) or (closest_track.dRel < lead_dict['dRel']):
        lead_dict = closest_track.get_RadarState()

  return lead_dict


def low_speed_override_allowed(CP: structs.CarParams, CP_SP: structs.CarParamsSP) -> bool:
  # the EV6 front radar read through the radar keep-alive (HyundaiRadarKeepAliveTracks) reports stationary
  # clutter in the path (road markings, the curb line): on its road test the low-speed rule made such points the lead,
  # with no camera lead, for 10% of the drive. Its tracks only refine leads the camera sees.
  return not (CP.brand == "hyundai" and CP_SP.flags & HyundaiFlagsSP.RADAR_KEEPALIVE_TRACKS)


def get_custom_yrel(CP: structs.CarParams, CP_SP: structs.CarParamsSP, lead_dict: dict[str, Any],
                    lead_msg: capnp._DynamicStructReader) -> dict[str, Any]:
  if CP.brand == "hyundai" and (CP_SP.flags & HyundaiFlagsSP.ENHANCED_SCC or
                                CP.flags & (HyundaiFlags.CANFD_CAMERA_SCC | HyundaiFlags.CAMERA_SCC)):
    lead_dict['yRel'] = float(-lead_msg.y[0])

  return lead_dict


class RadarD:
  def __init__(self, CP: structs.CarParams, CP_SP: structs.CarParams, delay: float = 0.0):
    self.CP = CP
    self.CP_SP = CP_SP

    self.current_time = 0.0
    self.tracks: dict[int, Track] = {}
    self.kalman_params = KalmanParams(DT_MDL)
    self.lead_prob_filters = [FirstOrderFilter(0.0, 0.2, DT_MDL) for _ in range(2)]

    self.v_ego = 0.0
    self.v_ego_hist = deque([0.0], maxlen=int(round(delay / DT_MDL))+1)
    self.last_v_ego_frame = -1

    self.radar_state: capnp._DynamicStructBuilder | None = None
    self.radar_state_valid = False

    self.ready = False
    self.low_speed_override = low_speed_override_allowed(CP, CP_SP)
    # the keep-alive tracks: each lead keeps the track it was matched to (StickyMatch); other radars as upstream
    self.sticky = not self.low_speed_override
    self.sticky_matches = [StickyMatch(), StickyMatch()]

  def update(self, sm: messaging.SubMaster, rr: car.RadarData):
    self.ready = sm.seen['modelV2']

    if sm.recv_frame['carState'] != self.last_v_ego_frame:
      self.v_ego = sm['carState'].vEgo
      self.v_ego_hist.append(self.v_ego)
      self.last_v_ego_frame = sm.recv_frame['carState']

    ar_pts = {pt.trackId: [pt.dRel, pt.yRel, pt.vRel] for pt in rr.points}

    # *** remove missing points from meta data ***
    for ids in list(self.tracks.keys()):
      if ids not in ar_pts:
        self.tracks.pop(ids, None)

    # *** compute the tracks ***
    for ids in ar_pts:
      rpt = ar_pts[ids]

      # align v_ego by a fixed time to align it with the radar measurement
      v_lead = rpt[2] + self.v_ego_hist[0]

      # create the track if it doesn't exist or it's a new track
      if ids not in self.tracks:
        self.tracks[ids] = Track(ids, v_lead, self.kalman_params)
      self.tracks[ids].update(rpt[0], rpt[1], rpt[2], v_lead)

    # *** publish radarState ***
    self.radar_state_valid = sm.all_checks()
    self.radar_state = log.RadarState.new_message()
    self.radar_state.mdMonoTime = sm.logMonoTime['modelV2']
    self.radar_state.radarErrors = rr.errors

    if len(sm['modelV2'].velocity.x):
      model_v_ego = sm['modelV2'].velocity.x[0]
    else:
      model_v_ego = self.v_ego
    leads_v3 = sm['modelV2'].leadsV3
    if len(leads_v3) > 1:
      for i in range(2):
        # Asymmetric filter on lead prob to keep lead when uncertain
        lead_prob = leads_v3[i].prob
        if lead_prob > self.lead_prob_filters[i].x:
          self.lead_prob_filters[i].x = lead_prob
        else:
          self.lead_prob_filters[i].update(lead_prob)

      leads = []
      measured = {pt.trackId for pt in rr.points if pt.deprecated.measured} if self.sticky else set()
      for i in range(2):
        self.sticky_matches[i].measured = measured
        match = self.sticky_matches[i] if self.sticky else match_vision_to_track
        lead = get_lead(self.v_ego, self.ready, self.tracks, leads_v3[i], model_v_ego, self.lead_prob_filters[i].x, self.CP, self.CP_SP,
                        low_speed_override=self.low_speed_override if i == 0 else False, match=match)
        if not (lead.get('present') and lead.get('radar')):
          self.sticky_matches[i].reset()  # no match tried, or none found
        leads.append(lead)
      self.radar_state.leadOne, self.radar_state.leadTwo = leads

  def publish(self, pm: messaging.PubMaster):
    assert self.radar_state is not None

    radar_msg = messaging.new_message("radarState")
    radar_msg.valid = self.radar_state_valid
    radar_msg.radarState = self.radar_state
    pm.send("radarState", radar_msg)


# fuses camera and radar data for best lead detection
def main() -> None:
  config_realtime_process(6, Priority.CTRL_LOW)

  # wait for stats about the car to come in from controls
  cloudlog.info("radard is waiting for CarParams")
  CP = messaging.log_from_bytes(Params().get("CarParams", block=True), car.CarParams)
  cloudlog.info("radard got CarParams")

  cloudlog.info("radard is waiting for CarParamsSP")
  CP_SP = messaging.log_from_bytes(Params().get("CarParamsSP", block=True), custom.CarParamsSP)
  cloudlog.info("radard got CarParamsSP")

  # *** setup messaging
  sm = messaging.SubMaster(['modelV2', 'carState', 'radarTracks'], poll='modelV2')
  pm = messaging.PubMaster(['radarState'])

  RD = RadarD(CP, CP_SP, CP.radarDelay)

  while 1:
    sm.update()

    RD.update(sm, sm['radarTracks'])
    RD.publish(pm)


if __name__ == "__main__":
  main()

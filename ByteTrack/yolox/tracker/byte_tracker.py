import numpy as np
from collections import deque
import os
import os.path as osp
import copy
import torch
import torch.nn.functional as F

from .kalman_filter import KalmanFilter
from yolox.tracker import matching
from .basetrack import BaseTrack, TrackState

class STrack(BaseTrack):
    shared_kalman = KalmanFilter()
    def __init__(self, tlwh, score):

        # wait activate
        self._tlwh = np.asarray(tlwh, dtype=np.float)
        self.kalman_filter = None
        self.mean, self.covariance = None, None
        self.is_activated = False

        self.score = score
        self.tracklet_len = 0

    def predict(self):
        mean_state = self.mean.copy()
        if self.state != TrackState.Tracked:
            mean_state[7] = 0
        self.mean, self.covariance = self.kalman_filter.predict(mean_state, self.covariance)

    @staticmethod
    def multi_predict(stracks):
        """
        Guess where EVERY track will be in the current frame, before we look
        at this frame's detections. This is the Kalman filter "predict" step,
        done for all tracks at once (faster than calling predict() one by one).

        Each track remembers its state as an 8-number vector `mean`:
            index:  0   1   2   3   4    5    6    7
                    x,  y,  a,  h,  vx,  vy,  va,  vh
            x, y = box center      a = aspect ratio (width / height)
            h    = box height      v* = speed (change per frame) of each value
        and a `covariance` matrix (8x8) = "how unsure we are" about each value.

        Prediction is simple physics: new_position = position + speed,
        and the uncertainty grows a bit because time has passed.

        Called in BYTETracker.update() on strack_pool (Tracked + Lost tracks),
        so the predicted boxes can then be matched to the new detections by IoU.
        """
        if len(stracks) > 0:   # nothing to do for an empty list
            # 1) Stack all tracks' states into big arrays:
            #    multi_mean       -> shape (N, 8)
            #    multi_covariance -> shape (N, 8, 8)
            #    .copy() so that editing multi_mean below does not change
            #    the track's own mean by accident.
            multi_mean = np.asarray([st.mean.copy() for st in stracks])
            multi_covariance = np.asarray([st.covariance for st in stracks])

            # 2) For tracks that are NOT currently Tracked (i.e. Lost tracks),
            #    set the height speed vh (index 7) to 0.
            #    Why: a lost track has no new detection to correct it, so if
            #    it was growing/shrinking, the box would keep growing/shrinking
            #    every frame and become absurdly big or small. Freezing the
            #    height keeps the box a reasonable size while we wait for the
            #    object to reappear. (x/y speed is kept, so it still moves.)
            for i, st in enumerate(stracks):
                if st.state != TrackState.Tracked:
                    multi_mean[i][7] = 0

            # 3) Run the Kalman "predict" for all N tracks in one vectorized call:
            #    mean       <- position + speed (one frame ahead)
            #    covariance <- grows (we are less sure after one more frame)
            multi_mean, multi_covariance = STrack.shared_kalman.multi_predict(multi_mean, multi_covariance)

            # 4) Write the predicted state back into each track object.
            #    After this, track.tlwh / track.tlbr return the PREDICTED box.
            for i, (mean, cov) in enumerate(zip(multi_mean, multi_covariance)):
                stracks[i].mean = mean
                stracks[i].covariance = cov

    def activate(self, kalman_filter, frame_id):
        """Start a new tracklet"""
        self.kalman_filter = kalman_filter
        self.track_id = self.next_id()
        self.mean, self.covariance = self.kalman_filter.initiate(self.tlwh_to_xyah(self._tlwh))

        self.tracklet_len = 0
        self.state = TrackState.Tracked
        if frame_id == 1:
            self.is_activated = True
        # self.is_activated = True
        self.frame_id = frame_id
        self.start_frame = frame_id

    def re_activate(self, new_track, frame_id, new_id=False):
        self.mean, self.covariance = self.kalman_filter.update(
            self.mean, self.covariance, self.tlwh_to_xyah(new_track.tlwh)
        )
        self.tracklet_len = 0
        self.state = TrackState.Tracked
        self.is_activated = True
        self.frame_id = frame_id
        if new_id:
            self.track_id = self.next_id()
        self.score = new_track.score

    def update(self, new_track, frame_id):
        """
        Update a matched track
        :type new_track: STrack
        :type frame_id: int
        :type update_feature: bool
        :return:
        """
        self.frame_id = frame_id
        self.tracklet_len += 1

        new_tlwh = new_track.tlwh
        self.mean, self.covariance = self.kalman_filter.update(
            self.mean, self.covariance, self.tlwh_to_xyah(new_tlwh))
        self.state = TrackState.Tracked
        self.is_activated = True

        self.score = new_track.score

    @property
    # @jit(nopython=True)
    def tlwh(self):
        """Get current position in bounding box format `(top left x, top left y,
                width, height)`.
        """
        if self.mean is None:
            return self._tlwh.copy()
        ret = self.mean[:4].copy()
        ret[2] *= ret[3]
        ret[:2] -= ret[2:] / 2
        return ret

    @property
    # @jit(nopython=True)
    def tlbr(self):
        """Convert bounding box to format `(min x, min y, max x, max y)`, i.e.,
        `(top left, bottom right)`.
        """
        ret = self.tlwh.copy()
        ret[2:] += ret[:2]
        return ret

    @staticmethod
    # @jit(nopython=True)
    def tlwh_to_xyah(tlwh):
        """Convert bounding box to format `(center x, center y, aspect ratio,
        height)`, where the aspect ratio is `width / height`.
        """
        ret = np.asarray(tlwh).copy()
        ret[:2] += ret[2:] / 2
        ret[2] /= ret[3]
        return ret

    def to_xyah(self):
        return self.tlwh_to_xyah(self.tlwh)

    @staticmethod
    # @jit(nopython=True)
    def tlbr_to_tlwh(tlbr):
        ret = np.asarray(tlbr).copy()
        ret[2:] -= ret[:2]
        return ret

    @staticmethod
    # @jit(nopython=True)
    def tlwh_to_tlbr(tlwh):
        ret = np.asarray(tlwh).copy()
        ret[2:] += ret[:2]
        return ret

    def __repr__(self):
        return 'OT_{}_({}-{})'.format(self.track_id, self.start_frame, self.end_frame)


class BYTETracker(object):
    def __init__(self, args, frame_rate=30):
        self.tracked_stracks = []  # type: list[STrack]
        self.lost_stracks = []  # type: list[STrack]
        self.removed_stracks = []  # type: list[STrack]

        self.frame_id = 0
        self.args = args
        #self.det_thresh = args.track_thresh
        self.det_thresh = args.track_thresh + 0.1
        self.buffer_size = int(frame_rate / 30.0 * args.track_buffer)
        self.max_time_lost = self.buffer_size
        self.kalman_filter = KalmanFilter()

    def update(self, output_results, img_info, img_size):
        self.frame_id += 1
        activated_starcks = []
        refind_stracks = []
        lost_stracks = []
        removed_stracks = []

        # ------------------------------------------------------------------
        # Read the detector output: one row = one detected box.
        # Two input formats are accepted; we tell them apart by the number
        # of columns (output_results.shape[1]).
        # ------------------------------------------------------------------
        if output_results.shape[1] == 5:
            # Format A: 5 columns -> [x1, y1, x2, y2, score]
            #   The caller already combined everything into ONE final score
            #   (e.g. the ONNX demo after NMS, with the class column dropped).
            #   Must be a NumPy array (or CPU tensor): no .cpu() call here.
            scores = output_results[:, 4]      # column 4 = final confidence
            bboxes = output_results[:, :4]     # columns 0-3 = box corners
        else:
            # Format B: raw YOLOX output after postprocess(), 7 columns ->
            #   [x1, y1, x2, y2, obj_conf, class_conf, class_id]
            #   obj_conf   = "is there an object here?"
            #   class_conf = "how sure is it this class?"
            # It is a torch tensor (maybe on the GPU), so move it to the CPU
            # and turn it into a NumPy array first.
            output_results = output_results.cpu().numpy()
            # Final confidence = obj_conf * class_conf (standard YOLOX score).
            # class_id (column 6) is ignored: the tracker does not care about class.
            scores = output_results[:, 4] * output_results[:, 5]
            bboxes = output_results[:, :4]  # x1y1x2y2 (top-left, bottom-right)
        # NOTE: any column count other than 5 falls into Format B, so e.g. a
        # 6-column [x1, y1, x2, y2, score, class_id] input would wrongly be
        # scored as score * class_id.

        # The boxes are in the network input size (e.g. 800x1440), not the
        # original image size. Divide by the resize ratio to map them back
        # to original-image pixels. (If boxes are already in original-image
        # pixels, pass img_size == img_info so that scale == 1.)

        img_h, img_w = img_info[0], img_info[1]
        scale = min(img_size[0] / float(img_h), img_size[1] / float(img_w))
        bboxes /= scale

        # ------------------------------------------------------------------
        # Split detections into groups by confidence score.
        # This is the key idea of ByteTrack: weak (low-score) boxes are NOT
        # thrown away; they get a "second chance" to keep existing tracks alive.
        #
        # Each line below makes a True/False mask (one entry per detection).
        # Example with track_thresh = 0.5:
        #   score 0.90 -> HIGH group     (> 0.5)
        #   score 0.30 -> LOW group      (between 0.1 and 0.5)
        #   score 0.05 -> dropped        (<= 0.1, probably noise)
        #   score 0.50 -> dropped too!   (exactly == track_thresh matches
        #                                 neither strict comparison)
        # ------------------------------------------------------------------
        remain_inds = scores > self.args.track_thresh   # HIGH: confident boxes
        inds_low = scores > 0.1                         # above the noise floor
        inds_high = scores < self.args.track_thresh     # NOTE: despite the name, this
                                                        # means "BELOW the high threshold"

        # LOW group = above 0.1 AND below track_thresh
        inds_second = np.logical_and(inds_low, inds_high)

        # Use the masks to pick out the boxes and scores of each group.
        dets_second = bboxes[inds_second]      # LOW boxes  -> used only in the 2nd matching
        dets = bboxes[remain_inds]             # HIGH boxes -> used in the 1st matching
        scores_keep = scores[remain_inds]      # scores of HIGH boxes
        scores_second = scores[inds_second]    # scores of LOW boxes
        #
        # How the two groups are used later:
        #   HIGH boxes: matched first against ALL tracks (Tracked + Lost),
        #               can bring a Lost track back, and if still unmatched
        #               can START a new track (if score >= track_thresh + 0.1).
        #   LOW boxes:  matched only to Tracked tracks that got no HIGH box
        #               this frame (e.g. a partly hidden person). They keep a
        #               track alive but NEVER start a new track; leftovers are
        #               discarded.

        if len(dets) > 0:
            '''Detections'''
            detections = [STrack(STrack.tlbr_to_tlwh(tlbr), s) for (tlbr, s) in zip(dets, scores_keep)]
        else:
            detections = []

        ''' Add newly detected tracklets to tracked_stracks'''
        unconfirmed = []
        tracked_stracks = []  # type: list[STrack]
        for track in self.tracked_stracks:
            if not track.is_activated:
                unconfirmed.append(track)
            else:
                tracked_stracks.append(track)

        ''' Step 2: First association, with high score detection boxes'''
        # Goal of Step 2: connect this frame's HIGH-score detections to the
        # tracks we already know (both currently Tracked and recently Lost).
        #
        # (a) Build the candidate list: confirmed Tracked tracks + Lost tracks,
        #     without duplicates (see joint_stracks).
        #     Unconfirmed tracks are NOT here; they are handled later.
        strack_pool = joint_stracks(tracked_stracks, self.lost_stracks)

        # (b) Move every candidate to where it probably is NOW
        #     (Kalman predict: position + speed). After this, track.tlbr is
        #     the PREDICTED box, which is what we compare to the detections.
        STrack.multi_predict(strack_pool)

        # (c) Build the cost table: rows = tracks, columns = detections.
        #     cost = 1 - IoU  (0 = boxes overlap perfectly, 1 = no overlap)
        dists = matching.iou_distance(strack_pool, detections)
        if not self.args.mot20:
            # Also use the detection confidence:
            #     cost = 1 - IoU * det_score
            # so a sure detection is preferred over an unsure one with the
            # same overlap. (Skipped for MOT20: very crowded scenes where
            # scores are less reliable.)
            dists = matching.fuse_score(dists, detections)

        # (d) Pick the best one-to-one pairing (Hungarian / lapjv):
        #     - each track gets at most ONE detection and vice versa
        #     - minimizes the TOTAL cost of all pairs (global, not greedy)
        #     - pairs with cost > match_thresh are never made
        #   Outputs:
        #     matches     = [[track_idx, det_idx], ...]   (indices into
        #                    strack_pool and detections)
        #     u_track     = tracks with no detection -> try LOW boxes in Step 3
        #     u_detection = detections with no track -> try unconfirmed
        #                   tracks, else maybe start a NEW track (Step 4)
        matches, u_track, u_detection = matching.linear_assignment(dists, thresh=self.args.match_thresh)

        # (e) Apply each match to its track.
        for itracked, idet in matches:
            track = strack_pool[itracked]
            det = detections[idet]
            if track.state == TrackState.Tracked:
                # The track was visible last frame and is still visible:
                # normal update -> Kalman correct with the detected box,
                # tracklet_len += 1, score refreshed.
                track.update(detections[idet], self.frame_id)
                activated_starcks.append(track)
            else:
                # The track was LOST and the object has come back:
                # re-activate it with the SAME id (new_id=False), so the
                # person keeps their identity after being hidden.
                # tracklet_len is reset to 0.
                track.re_activate(det, self.frame_id, new_id=False)
                refind_stracks.append(track)

        ''' Step 3: Second association, with low score detection boxes'''
        # association the untrack to the low score detections
        # Goal of Step 3: give a "second chance" to tracks that found NO
        # high-score box in Step 2, using the LOW-score boxes
        # (0.1 < score < track_thresh). Typical case: a person partly hidden
        # behind someone else, so the detector is less sure about them.
        #
        # (a) Wrap each LOW box as an STrack object (box converted from
        #     corners tlbr to tlwh). These are only candidates: no id, no
        #     Kalman state yet.
        if len(dets_second) > 0:
            '''Detections'''
            detections_second = [STrack(STrack.tlbr_to_tlwh(tlbr), s) for (tlbr, s) in zip(dets_second, scores_second)]
        else:
            detections_second = []

        # (b) Candidates = tracks left unmatched in Step 2 (u_track) that are
        #     currently TRACKED (seen last frame).
        #     LOST tracks are left out on purpose: a weak box is not trusted
        #     enough to bring back an object that has been missing. Those
        #     Lost tracks simply stay Lost (they are already in
        #     self.lost_stracks).
        r_tracked_stracks = [strack_pool[i] for i in u_track if strack_pool[i].state == TrackState.Tracked]

        # (c) Cost table = 1 - IoU (pure overlap).
        #     No fuse_score here: these boxes all have low scores anyway.
        #     Stricter threshold 0.5 -> a pair needs IoU >= about 0.5, because
        #     weak boxes are more likely to be false detections.
        #     Note: u_track is OVERWRITTEN here and now means "unmatched
        #     indices into r_tracked_stracks" (not strack_pool any more).
        dists = matching.iou_distance(r_tracked_stracks, detections_second)
        matches, u_track, u_detection_second = matching.linear_assignment(dists, thresh=0.5)

        # (d) Apply the matches: the track keeps its id and is corrected
        #     by the weak box.
        for itracked, idet in matches:
            track = r_tracked_stracks[itracked]
            det = detections_second[idet]
            if track.state == TrackState.Tracked:
                # Always taken: every track in r_tracked_stracks is Tracked.
                track.update(det, self.frame_id)
                activated_starcks.append(track)
            else:
                # Never reached (Lost tracks were filtered out in (b));
                # kept only for symmetry with Step 2.
                track.re_activate(det, self.frame_id, new_id=False)
                refind_stracks.append(track)

        # (e) Tracks that matched NOTHING, neither a high nor a low box:
        #     the object was not seen in this frame -> mark it LOST.
        #     It is not deleted yet: it waits in lost_stracks and can be
        #     re-found in a later frame (Step 2) until max_time_lost frames
        #     pass (then it is removed in Step 5).
        #     (The "not Lost" check is always true here, since only Tracked
        #     tracks are in r_tracked_stracks; it is just a safety check.)
        for it in u_track:
            track = r_tracked_stracks[it]
            if not track.state == TrackState.Lost:
                track.mark_lost()
                lost_stracks.append(track)
        # Unmatched LOW boxes (u_detection_second) are simply thrown away:
        # a weak box is never allowed to start a new track.

        '''Deal with unconfirmed tracks, usually tracks with only one beginning frame'''
        # Goal: decide the fate of UNCONFIRMED tracks.
        # An unconfirmed track was born in the PREVIOUS frame (Step 4 there)
        # and has been seen only once (is_activated = False). It is not shown
        # in the output yet. One detection could be a false alarm, so we
        # require it to be seen AGAIN in this frame before trusting it:
        #     seen again  -> confirmed (becomes a real, visible track)
        #     not seen    -> deleted immediately (it was probably noise)
        #
        # (a) Only the HIGH-score detections that Step 2 did NOT use are
        #     available. Keep just those. After this line, `detections`
        #     is a SHORTER list, so indices start again from 0.
        detections = [detections[i] for i in u_detection]

        # (b) Cost table: rows = unconfirmed tracks, columns = leftover dets.
        #     cost = 1 - IoU (and 1 - IoU * det_score unless MOT20).
        #     Note: unconfirmed tracks were NOT Kalman-predicted
        #     (they are not in strack_pool), so their box is where the object
        #     was in the previous frame.
        dists = matching.iou_distance(unconfirmed, detections)
        if not self.args.mot20:
            dists = matching.fuse_score(dists, detections)

        # (c) One-to-one matching with threshold 0.7
        #     -> a pair needs IoU (x score) of at least about 0.3.
        #     Note: u_detection is OVERWRITTEN here and now means
        #     "indices into the shortened `detections` list". Step 4 uses it
        #     to start new tracks from the boxes that are still left.
        matches, u_unconfirmed, u_detection = matching.linear_assignment(dists, thresh=0.7)

        # (d) Matched -> CONFIRM the track.
        #     update() does the Kalman correction and sets is_activated = True,
        #     so from now on the track appears in the output (it keeps the id
        #     it got when it was born).
        for itracked, idet in matches:
            unconfirmed[itracked].update(detections[idet], self.frame_id)
            activated_starcks.append(unconfirmed[itracked])

        # (e) Not matched -> DELETE the track right away.
        #     Unlike a confirmed track (which becomes Lost and may come back),
        #     an unconfirmed track gets NO waiting time: one miss and it is
        #     removed. This stops one-frame false detections from creating
        #     ghost tracks.
        for it in u_unconfirmed:
            track = unconfirmed[it]
            track.mark_removed()
            removed_stracks.append(track)

        """ Step 4: Init new stracks"""
        # Goal of Step 4: start NEW tracks for objects we have never seen.
        #
        # u_detection = HIGH-score boxes that matched nothing at all
        # (no Tracked/Lost track in Step 2, no unconfirmed track above).
        # They are probably new objects that just entered the scene.
        for inew in u_detection:
            track = detections[inew]

            # Extra safety check: the box must be clearly confident.
            # det_thresh = track_thresh + 0.1  (e.g. 0.5 + 0.1 = 0.6)
            # A box with score 0.5-0.6 is good enough to UPDATE an existing
            # track, but not good enough to CREATE a new one, which keeps
            # false detections from producing new ids.
            if track.score < self.det_thresh:
                continue   # skip it: no new track for this box

            # Turn the detection into a real track (STrack.activate):
            #   - gives it a NEW unique track_id
            #   - starts its Kalman filter from this box (speed = 0)
            #   - state = Tracked, start_frame = this frame
            #   - is_activated = False ("unconfirmed"), except in frame 1
            #     -> it must be matched again next frame to be confirmed
            #        (see "Deal with unconfirmed tracks" above)
            track.activate(self.kalman_filter, self.frame_id)
            activated_starcks.append(track)

        """ Step 5: Update state"""
        # Delete tracks that have been Lost for too long.
        #
        # end_frame = the last frame in which the track was matched.
        # frame_id - end_frame = how many frames it has been missing.
        # max_time_lost = buffer_size = track_buffer scaled to the video's fps
        #     (default 30 frames at 30 fps = about 1 second).
        #
        # While a track is Lost it waits, with its Kalman prediction still
        # moving, hoping the object reappears (Step 2 can re-find it with the
        # SAME id). After the waiting time, we give up: mark it Removed.
        # The id is never reused; if the object comes back later it gets a
        # NEW id.
        #
        # Note: this loops over self.lost_stracks from BEFORE this frame.
        # A track re-found in this frame has end_frame == frame_id
        # (difference 0), so it is never removed here.
        for track in self.lost_stracks:
            if self.frame_id - track.end_frame > self.max_time_lost:
                track.mark_removed()
                removed_stracks.append(track)

        # print('Ramained match {} s'.format(t4-t3))

        # ------------------------------------------------------------------
        # Bookkeeping: rebuild the tracker's 3 lists for the NEXT frame.
        #   self.tracked_stracks : tracks visible now (confirmed + unconfirmed)
        #   self.lost_stracks    : tracks missing for a while, may come back
        #   self.removed_stracks : tracks given up for good
        # The small local lists filled in this frame are:
        #   activated_starcks (updated / confirmed / new), refind_stracks
        #   (Lost -> Tracked again), lost_stracks (Tracked -> Lost),
        #   removed_stracks (deleted this frame).
        # ------------------------------------------------------------------

        # (1) From the old tracked list keep only tracks that are still
        #     Tracked. This drops tracks that became Lost (Step 3) or were
        #     removed (unconfirmed with no match) during this frame.
        self.tracked_stracks = [t for t in self.tracked_stracks if t.state == TrackState.Tracked]

        # (2) Add the updated, confirmed and newly started tracks, then the
        #     re-found ones. joint_stracks merges by track_id, so a track
        #     already in the list is not added twice.
        self.tracked_stracks = joint_stracks(self.tracked_stracks, activated_starcks)
        self.tracked_stracks = joint_stracks(self.tracked_stracks, refind_stracks)

        # (3) A re-found track is now in the tracked list, so take it OUT of
        #     the lost list (sub_stracks = "A minus B" by track_id).
        self.lost_stracks = sub_stracks(self.lost_stracks, self.tracked_stracks)

        # (4) Add the tracks that became Lost in this frame.
        self.lost_stracks.extend(lost_stracks)

        # (5) Take removed tracks out of the lost list.
        #     CAREFUL: this uses self.removed_stracks BEFORE line (6) adds
        #     this frame's removals. So a Lost track that timed out in Step 5
        #     of THIS frame stays in self.lost_stracks (with state Removed)
        #     for one more frame. Next frame it is still in strack_pool and
        #     could even be re-activated in Step 2; after that it is taken
        #     out here. In practice: a lost track waits about 1 frame longer
        #     than max_time_lost.
        self.lost_stracks = sub_stracks(self.lost_stracks, self.removed_stracks)

        # (6) Remember this frame's removed tracks.
        #     Note: this list is never cleared, so it keeps growing over a
        #     long video (only used for the subtraction in (5)).
        self.removed_stracks.extend(removed_stracks)

        # (7) Clean up duplicates: if a Tracked track and a Lost track
        #     overlap almost completely (IoU > 0.85), they are probably the
        #     SAME object with two ids. Keep the one that has been tracked
        #     longer (frame_id - start_frame) and drop the other from its
        #     list. The dropped track is not marked Removed; it just
        #     disappears from the lists.
        self.tracked_stracks, self.lost_stracks = remove_duplicate_stracks(self.tracked_stracks, self.lost_stracks)

        # (8) Output = tracked tracks that are CONFIRMED (is_activated).
        #     Unconfirmed tracks (born this frame) and Lost tracks are hidden.
        #     (The original comment here said "get scores of lost tracks";
        #     the line does not do that.)
        output_stracks = [track for track in self.tracked_stracks if track.is_activated]

        return output_stracks


def joint_stracks(tlista, tlistb):
    """
    Merge two lists of tracks into one list WITHOUT duplicates
    (like a set "union" A ∪ B, but it keeps the order).

    Two tracks count as "the same" when they have the same track_id.

    Example (numbers are track_ids):
        tlista = [1, 2, 3]
        tlistb = [3, 4]
        result = [1, 2, 3, 4]   <- 3 is added only once

    Rules:
      * Every track of tlista is kept, in its original order.
      * A track of tlistb is appended only if its id is not already there.
      * If an id is in both lists, the object from tlista wins.

    Where it is used in BYTETracker.update():
      * strack_pool = joint_stracks(tracked_stracks, self.lost_stracks)
            -> all candidates for the 1st matching (Tracked + Lost tracks).
      * self.tracked_stracks = joint_stracks(self.tracked_stracks, activated_starcks)
        self.tracked_stracks = joint_stracks(self.tracked_stracks, refind_stracks)
            -> at the end of the frame, add the updated, new and re-found
               tracks to the tracked list without adding any track twice.
    """
    exists = {}   # "seen" book: track_id -> 1 if already in the result
    res = []      # the merged result list

    # Step 1: take ALL tracks from the first list and remember their ids.
    for t in tlista:
        exists[t.track_id] = 1
        res.append(t)

    # Step 2: go through the second list and add only NEW ids.
    for t in tlistb:
        tid = t.track_id
        if not exists.get(tid, 0):   # id not seen yet?
            exists[tid] = 1          # mark it as seen
            res.append(t)            # add it to the result
        # else: same id already in the result -> skip it (no duplicate)
    
    return res


def sub_stracks(tlista, tlistb):
    stracks = {}
    for t in tlista:
        stracks[t.track_id] = t
    for t in tlistb:
        tid = t.track_id
        if stracks.get(tid, 0):
            del stracks[tid]
    return list(stracks.values())


def remove_duplicate_stracks(stracksa, stracksb):
    pdist = matching.iou_distance(stracksa, stracksb)
    pairs = np.where(pdist < 0.15)
    dupa, dupb = list(), list()
    for p, q in zip(*pairs):
        timep = stracksa[p].frame_id - stracksa[p].start_frame
        timeq = stracksb[q].frame_id - stracksb[q].start_frame
        if timep > timeq:
            dupb.append(q)
        else:
            dupa.append(p)
    resa = [t for i, t in enumerate(stracksa) if not i in dupa]
    resb = [t for i, t in enumerate(stracksb) if not i in dupb]
    return resa, resb

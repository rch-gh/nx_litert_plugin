// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

#include "tracking_by_matching.hpp"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <set>
#include <string>
#include <tuple>
#include <unordered_map>
#include <vector>

#include <libyuv.h>

#if defined(__ARM_NEON) || defined(__aarch64__)
    #include <arm_neon.h>
#endif

#include "kuhn_munkres.hpp"

namespace tbm {

void ResizedImageDescriptor::compute(const Mat& mat, Mat& descr) {
    TBM_CHECK(!mat.empty());
    TBM_CHECK(mat.dtype == DataType::U8 && mat.channels == 1);

    descr = Mat(descr_size_.height, descr_size_.width, DataType::U8, 1);
    if (mat.cols == descr_size_.width && mat.rows == descr_size_.height) {
        mat.copyTo(descr);
        return;
    }

    libyuv::ScalePlane(
        mat.data, static_cast<int>(mat.step), mat.cols, mat.rows,
        descr.data, static_cast<int>(descr.step), descr_size_.width, descr_size_.height,
        libyuv::kFilterLinear);
}

namespace {

constexpr float kInvalidCost = 100.0f;

uint64_t DotU8(const Mat& a, const Mat& b) {
    uint64_t xy = 0;
    const int rowElems = a.cols * a.channels;
    for (int r = 0; r < a.rows; ++r) {
        const uint8_t* p1 = a.ptr<uint8_t>(r);
        const uint8_t* p2 = b.ptr<uint8_t>(r);
        int c = 0;
#if defined(__ARM_NEON) || defined(__aarch64__)
        uint32x4_t vxy = vdupq_n_u32(0);
        for (; c + 16 <= rowElems; c += 16) {
            uint8x16_t va = vld1q_u8(p1 + c);
            uint8x16_t vb = vld1q_u8(p2 + c);
            vxy = vpadalq_u16(vxy, vmull_u8(vget_low_u8(va), vget_low_u8(vb)));
            vxy = vpadalq_u16(vxy, vmull_high_u8(va, vb));
        }
        xy += vaddvq_u32(vxy);
#endif
        for (; c < rowElems; ++c) {
            xy += static_cast<uint32_t>(p1[c]) * static_cast<uint32_t>(p2[c]);
        }
    }
    return xy;
}

uint64_t SumSqU8(const Mat& m) {
    uint64_t ss = 0;
    const int rowElems = m.cols * m.channels;
    for (int r = 0; r < m.rows; ++r) {
        const uint8_t* p = m.ptr<uint8_t>(r);
        int c = 0;
#if defined(__ARM_NEON) || defined(__aarch64__)
        uint32x4_t vss = vdupq_n_u32(0);
        for (; c + 16 <= rowElems; c += 16) {
            uint8x16_t v = vld1q_u8(p + c);
            vss = vpadalq_u16(vss, vmull_u8(vget_low_u8(v), vget_low_u8(v)));
            vss = vpadalq_u16(vss, vmull_high_u8(v, v));
        }
        ss += vaddvq_u32(vss);
#endif
        for (; c < rowElems; ++c) {
            const uint32_t v = p[c];
            ss += v * v;
        }
    }
    return ss;
}

Point Center(const Rect& rect) {
    return Point(static_cast<int>(rect.x + rect.width * 0.5),
                 static_cast<int>(rect.y + rect.height * 0.5));
}

inline bool IsInRange(float val, float min, float max) {
    return min <= val && val <= max;
}

inline bool IsInRange(float val, Vec2f range) {
    return IsInRange(val, range[0], range[1]);
}

void ValidateParams(const TrackerParams& p) {
    TBM_CHECK_LE(p.min_track_duration, static_cast<size_t>(10000));
    TBM_CHECK_LE(p.forget_delay, static_cast<size_t>(10000));
    TBM_CHECK_GE(p.aff_thr_fast, 0.0f);
    TBM_CHECK_LE(p.aff_thr_fast, 1.0f);
    TBM_CHECK_GE(p.shape_affinity_w, 0.0f);
    TBM_CHECK_LE(p.shape_affinity_w, 100.0f);
    TBM_CHECK_GE(p.motion_affinity_w, 0.0f);
    TBM_CHECK_LE(p.motion_affinity_w, 100.0f);
    TBM_CHECK_GE(p.time_affinity_w, 0.0f);
    TBM_CHECK_LE(p.time_affinity_w, 100.0f);
    TBM_CHECK_GE(p.min_det_conf, 0.0f);
    TBM_CHECK_LE(p.min_det_conf, 1.0f);
    TBM_CHECK_GE(p.bbox_aspect_ratios_range[0], 0.0f);
    TBM_CHECK_LE(p.bbox_aspect_ratios_range[1], 10.0f);
    TBM_CHECK_LT(p.bbox_aspect_ratios_range[0], p.bbox_aspect_ratios_range[1]);
    TBM_CHECK_GE(p.bbox_heights_range[0], 1.0f);
    TBM_CHECK_LE(p.bbox_heights_range[1], 4320.0f);
    TBM_CHECK_LT(p.bbox_heights_range[0], p.bbox_heights_range[1]);
    TBM_CHECK_GE(p.predict, 0);
    TBM_CHECK_LE(p.predict, 10000);
    TBM_CHECK_GE(p.iou_weight, 0.0f);
    TBM_CHECK_LE(p.iou_weight, 1.0f);
    TBM_CHECK_GE(p.low_conf_iou_thr, 0.0f);
    TBM_CHECK_LE(p.low_conf_iou_thr, 1.0f);
    TBM_CHECK_GE(p.iou_gate_thr, 0.0f);
    TBM_CHECK_LE(p.iou_gate_thr, 1.0f);

    if (p.max_num_objects_in_track > 0) {
        int min_required_track_length = static_cast<int>(p.forget_delay);
        TBM_CHECK_GE(p.max_num_objects_in_track, min_required_track_length);
        TBM_CHECK_LE(p.max_num_objects_in_track, 10000);
    }
}

Rect ClampRect(const Rect& r, const Size& frameSize) {
    Rect clamped = r & Rect(0, 0, frameSize.width, frameSize.height);
    if (clamped.width <= 0 || clamped.height <= 0) {
        return Rect(0, 0, std::min(1, frameSize.width), std::min(1, frameSize.height));
    }
    return clamped;
}

float RectIoU(const Rect& a, const Rect& b) {
    const int x1 = std::max(a.x, b.x);
    const int y1 = std::max(a.y, b.y);
    const int x2 = std::min(a.x + a.width, b.x + b.width);
    const int y2 = std::min(a.y + a.height, b.y + b.height);
    if (x2 <= x1 || y2 <= y1)
        return 0.0f;
    const float inter = static_cast<float>(x2 - x1) * static_cast<float>(y2 - y1);
    const float areaA = static_cast<float>(std::max(0, a.width)) * static_cast<float>(std::max(0, a.height));
    const float areaB = static_cast<float>(std::max(0, b.width)) * static_cast<float>(std::max(0, b.height));
    const float uni = areaA + areaB - inter;
    return uni > 0.0f ? (inter / uni) : 0.0f;
}

inline bool IsVehicleFourWheel(int classId) {
    return classId == 2 || classId == 5 || classId == 7; // Car, Bus, Truck
}

inline bool IsVehicleTwoWheel(int classId) {
    return classId == 1 || classId == 3; // Bicycle, Motorcycle
}

inline bool AreClassesCompatible(int a, int b) {
    if (a < 0 || b < 0 || a == b)
        return true;
    if (IsVehicleFourWheel(a) && IsVehicleFourWheel(b))
        return true;
    if (IsVehicleTwoWheel(a) && IsVehicleTwoWheel(b))
        return true;
    return false;
}

float ChromaSimilarity(const std::array<uint8_t, 16>& histA,
                       const std::array<uint8_t, 16>& histB) {
    int diffSum = 0;
    int sumA = 0;
    int sumB = 0;
    for (size_t k = 0; k < histA.size(); ++k) {
        diffSum += std::abs(static_cast<int>(histA[k]) - static_cast<int>(histB[k]));
        sumA += static_cast<int>(histA[k]);
        sumB += static_cast<int>(histB[k]);
    }
    const int denom = sumA + sumB;
    if (denom <= 0)
        return 1.0f;
    return std::max(0.0f, 1.0f - static_cast<float>(diffSum) / static_cast<float>(denom));
}

} // anonymous namespace

double MatchTemplateDistance::computeNorm(const Mat& descr) {
    TBM_CHECK(!descr.empty() && descr.dtype == DataType::U8);
    return std::sqrt(static_cast<double>(SumSqU8(descr)));
}

float MatchTemplateDistance::computeWithNorms(const Mat& descr1, double norm1,
                                               const Mat& descr2, double norm2) const {
    TBM_CHECK(!descr1.empty() && !descr2.empty());
    TBM_CHECK_EQ(descr1.size(), descr2.size());
    TBM_CHECK_EQ(descr1.channels, descr2.channels);
    TBM_CHECK(descr1.dtype == DataType::U8 && descr2.dtype == DataType::U8);

    const double denom = norm1 * norm2;
    const float ccorr = denom > 0.0
        ? static_cast<float>(static_cast<double>(DotU8(descr1, descr2)) / denom)
        : 0.0f;
    return std::max(0.0f, scale_ * ccorr + offset_);
}

float MatchTemplateDistance::compute(const Mat& descr1, const Mat& descr2) {
    return computeWithNorms(descr1, computeNorm(descr1), descr2, computeNorm(descr2));
}

std::vector<float> MatchTemplateDistance::compute(const std::vector<Mat>& descrs1,
                                                  const std::vector<Mat>& descrs2) {
    std::vector<float> result;
    result.reserve(descrs1.size());
    for (size_t i = 0; i < descrs1.size(); i++) {
        result.push_back(compute(descrs1[i], descrs2[i]));
    }
    return result;
}

class TrackerByMatching : public ITrackerByMatching {
public:
    explicit TrackerByMatching(const TrackerParams& params = TrackerParams());
    ~TrackerByMatching() override = default;

    void process(const Mat& frame, const TrackedObjects& detections,
                 uint64_t timestamp, bool has_detections = true) override;
    void advanceLostTracks(size_t missed_frames) override;

    const TrackerParams& params() const override { return params_; }
    void setParams(const TrackerParams& params) override {
        ValidateParams(params);
        params_ = params;
    }

    const Descriptor& descriptorFast() const override { return descriptor_fast_; }
    void setDescriptorFast(const Descriptor& val) override { descriptor_fast_ = val; }

    const Distance& distanceFast() const override { return distance_fast_; }
    void setDistanceFast(const Distance& val) override { distance_fast_ = val; }

    TrackedObjects trackedDetections() const override;
    bool isTrackForgotten(size_t id) const override { return isTrackForgotten(tracks_.at(id)); }
    const std::unordered_map<size_t, Track>& tracks() const override { return tracks_; }
    bool isTrackValid(size_t track_id) const override;
    void dropForgottenTracks() override;

private:
    static float ShapeAffinity(float w, const Rect& trk, const Rect& det);

    void ComputeFastDesciptors(const Mat& frame,
                               const TrackedObjects& detections,
                               std::vector<Mat>& descriptors);

    void ComputeBotSortDissimilarity(const std::vector<size_t>& track_ids,
                                     const TrackedObjects& detections,
                                     const std::vector<Mat>& fast_descriptors,
                                     Mat& dissimilarity_matrix);

    void ComputeIoUDissimilarity(const std::vector<size_t>& track_ids,
                                 const TrackedObjects& detections,
                                 Mat& dissimilarity_matrix);

    void AddNewTrack(const TrackedObject& detection, const Mat& fast_descriptor);
    void AppendToTrack(size_t track_id,
                       const TrackedObject& detection,
                       const Mat& descriptor_fast,
                       float match_conf,
                       bool update_appearance);

    bool EraseTrackIfBBoxIsOutOfFrame(size_t track_id);
    bool EraseTrackIfItWasLostTooManyFramesAgo(size_t track_id);
    bool isTrackForgotten(const Track& track) const {
        if (params_.forget_delay_us > 0 &&
            prev_timestamp_ != std::numeric_limits<uint64_t>::max() &&
            prev_timestamp_ >= track.last_seen_timestamp) {
            return (prev_timestamp_ - track.last_seen_timestamp) > params_.forget_delay_us;
        }
        return track.lost > params_.forget_delay;
    }

    TrackerParams params_;
    std::set<size_t> active_track_ids_;
    Descriptor descriptor_fast_;
    Distance distance_fast_;
    std::unordered_map<size_t, Track> tracks_;
    KuhnMunkres km_solver_;
    Size prev_frame_size_;
    size_t tracks_counter_;
    Size frame_size_;
    uint64_t prev_timestamp_;
};

std::shared_ptr<ITrackerByMatching> createTrackerByMatching(const TrackerParams& params) {
    return std::make_shared<TrackerByMatching>(params);
}

TrackerParams::TrackerParams()
    : min_track_duration(0),
      forget_delay(150),
      aff_thr_fast(0.25f),
      shape_affinity_w(0.5f),
      motion_affinity_w(0.2f),
      time_affinity_w(0.0f),
      min_det_conf(0.30f),
      bbox_aspect_ratios_range(0.15f, 6.0f),
      bbox_heights_range(15.0f, 4320.0f),
      predict(6),
      drop_forgotten_tracks(true),
      max_num_objects_in_track(300),
      iou_weight(0.80f),
      low_conf_iou_thr(0.40f),
      iou_gate_thr(0.10f),
      max_coast_inferences(1),
      max_coast_duration_us(1250000ULL),
      forget_delay_us(0) {}

TrackerByMatching::TrackerByMatching(const TrackerParams& params)
    : params_(params),
      tracks_counter_(0),
      frame_size_(0, 0),
      prev_timestamp_(std::numeric_limits<uint64_t>::max()) {
    ValidateParams(params);
}

void TrackerByMatching::advanceLostTracks(size_t missed_frames) {
    if (missed_frames == 0)
        return;
    for (size_t id : active_track_ids_) {
        auto it = tracks_.find(id);
        if (it != tracks_.end())
            it->second.lost += missed_frames;
    }
}

void TrackerByMatching::process(const Mat& frame,
                                const TrackedObjects& input_detections,
                                uint64_t timestamp,
                                bool has_detections) {
    float dt_sec = 0.033f;
    if (prev_timestamp_ != std::numeric_limits<uint64_t>::max()) {
        if (timestamp < prev_timestamp_) {
            std::cout << __func__ << ": prev timestamp " << std::to_string(prev_timestamp_)
                      << " > timestamp " << std::to_string(timestamp) << std::endl;
        } else if (timestamp > prev_timestamp_) {
            dt_sec = std::clamp(static_cast<float>(timestamp - prev_timestamp_) * 1e-6f, 0.001f, 2.0f);
        }
    }

    if (frame_size_ == Size(0, 0)) {
        frame_size_ = frame.size();
    } else {
        TBM_CHECK_EQ(frame_size_, frame.size());
    }

    prev_timestamp_ = timestamp;

    // 1. Predict all active tracks to the current frame timestamp via dt-aware Kalman filter,
    // excluding tracks whose wall-clock forget_delay_us has already elapsed.
    for (auto it = active_track_ids_.begin(); it != active_track_ids_.end(); ) {
        const size_t id = *it++;
        auto& track = tracks_.at(id);
        if (isTrackForgotten(track)) {
            active_track_ids_.erase(id);
            continue;
        }
        const bool coasting = (track.missed_inferences > 0);
        track.kf.predict(dt_sec, coasting);
        track.predicted_rect = track.kf.rect();
    }

    // 2. If inference did not run on this frame, age frame-lost counter and coast smoothly.
    if (!has_detections) {
        for (auto it = active_track_ids_.begin(); it != active_track_ids_.end(); ) {
            const size_t id = *it++;
            tracks_.at(id).lost++;
            if (!EraseTrackIfBBoxIsOutOfFrame(id))
                EraseTrackIfItWasLostTooManyFramesAgo(id);
        }
        prev_frame_size_ = frame.size();
        if (params_.drop_forgotten_tracks)
            dropForgottenTracks();
        return;
    }

    // 3. Filter detections and split into ByteTrack high-conf and low-conf sets.
    TrackedObjects high_dets;
    TrackedObjects low_dets;
    for (const auto& det : input_detections) {
        if (det.rect.width <= 0 || det.rect.height <= 0)
            continue;
        const float aspect_ratio = static_cast<float>(det.rect.height) / static_cast<float>(det.rect.width);
        if (det.confidence > params_.min_det_conf &&
            IsInRange(aspect_ratio, params_.bbox_aspect_ratios_range) &&
            IsInRange(static_cast<float>(det.rect.height), params_.bbox_heights_range)) {
            TrackedObject obj = det;
            obj.timestamp = timestamp;
            if (obj.is_low_conf)
                low_dets.emplace_back(std::move(obj));
            else
                high_dets.emplace_back(std::move(obj));
        }
    }

    std::vector<Mat> high_descriptors;
    if (!high_dets.empty() && descriptor_fast_)
        ComputeFastDesciptors(frame, high_dets, high_descriptors);
    else
        high_descriptors.resize(high_dets.size());

    std::vector<size_t> active_tracks(active_track_ids_.begin(), active_track_ids_.end());
    std::set<size_t> unmatched_tracks(active_tracks.begin(), active_tracks.end());
    std::set<size_t> unmatched_high_dets;
    for (size_t i = 0; i < high_dets.size(); ++i)
        unmatched_high_dets.insert(i);
    std::vector<Rect> matched_high_rects;

    // 4. Stage 1 (BoT-SORT-lite): match high-confidence detections against all active tracks.
    if (!active_tracks.empty() && !high_dets.empty()) {
        Mat dissimilarity;
        ComputeBotSortDissimilarity(active_tracks, high_dets, high_descriptors, dissimilarity);

        const auto assignment = km_solver_.Solve(dissimilarity);
        for (size_t i = 0; i < active_tracks.size(); ++i) {
            const size_t det_idx = assignment[i];
            if (det_idx >= high_dets.size())
                continue;

            const float cost = dissimilarity.at<float>(static_cast<int>(i), static_cast<int>(det_idx));
            if (cost >= kInvalidCost * 0.5f)
                continue;

            const float sim = 1.0f - cost;
            if (sim >= params_.aff_thr_fast) {
                const size_t track_id = active_tracks[i];
                const Rect& det_rect = high_dets[det_idx].rect;
                bool is_crowded = false;
                for (size_t k = 0; k < active_tracks.size(); ++k) {
                    if (active_tracks[k] != track_id &&
                        RectIoU(det_rect, tracks_.at(active_tracks[k]).predicted_rect) >= 0.15f) {
                        is_crowded = true;
                        break;
                    }
                }
                if (!is_crowded) {
                    for (size_t k = 0; k < high_dets.size(); ++k) {
                        if (k != det_idx && RectIoU(det_rect, high_dets[k].rect) >= 0.15f) {
                            is_crowded = true;
                            break;
                        }
                    }
                }
                AppendToTrack(
                    track_id,
                    high_dets[det_idx],
                    high_descriptors[det_idx],
                    sim,
                    /*update_appearance*/ !is_crowded);
                matched_high_rects.push_back(det_rect);
                unmatched_tracks.erase(track_id);
                unmatched_high_dets.erase(det_idx);
            }
        }
    }

    // 5. Stage 2 (ByteTrack): match remaining unmatched tracks against low-confidence detections via IoU.
    if (!unmatched_tracks.empty() && !low_dets.empty()) {
        TrackedObjects filtered_low_dets;
        filtered_low_dets.reserve(low_dets.size());
        for (const auto& det : low_dets) {
            bool overlapsMatched = false;
            for (const Rect& mRect : matched_high_rects) {
                if (RectIoU(det.rect, mRect) >= 0.45f) {
                    overlapsMatched = true;
                    break;
                }
            }
            if (!overlapsMatched)
                filtered_low_dets.push_back(det);
        }

        if (!filtered_low_dets.empty()) {
            std::vector<size_t> rem_tracks(unmatched_tracks.begin(), unmatched_tracks.end());
            Mat iou_dissim;
            ComputeIoUDissimilarity(rem_tracks, filtered_low_dets, iou_dissim);

            const auto assignment = km_solver_.Solve(iou_dissim);
            for (size_t i = 0; i < rem_tracks.size(); ++i) {
                const size_t det_idx = assignment[i];
                if (det_idx >= filtered_low_dets.size())
                    continue;

                const float cost = iou_dissim.at<float>(static_cast<int>(i), static_cast<int>(det_idx));
                if (cost >= kInvalidCost * 0.5f)
                    continue;

                const float iou = 1.0f - cost;
                if (iou >= params_.low_conf_iou_thr) {
                    const size_t track_id = rem_tracks[i];
                    // Do not update appearance templates on low-confidence (likely occluded) detections.
                    AppendToTrack(track_id, filtered_low_dets[det_idx], Mat(), iou, /*update_appearance*/ false);
                    unmatched_tracks.erase(track_id);
                }
            }
        }
    }

    // 6. Stage 3 (Crossing / Occlusion Recovery): re-link recently-lost tracks to unmatched
    // high-confidence detections using both Kalman-predicted and last-observed proximity + chroma.
    if (!unmatched_tracks.empty() && !unmatched_high_dets.empty()) {
        std::vector<size_t> lost_candidates;
        for (size_t id : unmatched_tracks) {
            const Track& trk = tracks_.at(id);
            if (trk.missed_inferences > 0)
                lost_candidates.push_back(id);
        }

        if (!lost_candidates.empty()) {
            std::vector<size_t> rem_det_indices(unmatched_high_dets.begin(), unmatched_high_dets.end());
            Mat rec_dissim(
                static_cast<int>(lost_candidates.size()),
                static_cast<int>(rem_det_indices.size()),
                DataType::F32, 1);

            for (size_t i = 0; i < lost_candidates.size(); ++i) {
                auto* ptr = rec_dissim.ptr<float>(static_cast<int>(i));
                const Track& trk = tracks_.at(lost_candidates[i]);
                const Rect& pred_r = trk.predicted_rect;
                const Rect& obs_r = trk.objects.back().rect;
                const int trk_cls = trk.objects.back().class_id;

                const float pred_cx = static_cast<float>(pred_r.x) + 0.5f * static_cast<float>(pred_r.width);
                const float pred_cy = static_cast<float>(pred_r.y) + 0.5f * static_cast<float>(pred_r.height);
                const float obs_cx = static_cast<float>(obs_r.x) + 0.5f * static_cast<float>(obs_r.width);
                const float obs_cy = static_cast<float>(obs_r.y) + 0.5f * static_cast<float>(obs_r.height);
                const float diag_sq = std::max(4.0f,
                    static_cast<float>(obs_r.width) * static_cast<float>(obs_r.width) +
                    static_cast<float>(obs_r.height) * static_cast<float>(obs_r.height));

                for (size_t j = 0; j < rem_det_indices.size(); ++j) {
                    const TrackedObject& det = high_dets[rem_det_indices[j]];
                    if (!AreClassesCompatible(trk_cls, det.class_id)) {
                        ptr[j] = kInvalidCost;
                        continue;
                    }

                    const float shp = ShapeAffinity(0.5f, obs_r, det.rect);
                    if (shp < 0.45f) {
                        ptr[j] = kInvalidCost;
                        continue;
                    }

                    const float det_cx = static_cast<float>(det.rect.x) + 0.5f * static_cast<float>(det.rect.width);
                    const float det_cy = static_cast<float>(det.rect.y) + 0.5f * static_cast<float>(det.rect.height);
                    const float dp_x = pred_cx - det_cx;
                    const float dp_y = pred_cy - det_cy;
                    const float do_x = obs_cx - det_cx;
                    const float do_y = obs_cy - det_cy;
                    const float d_pred_sq = (dp_x * dp_x + dp_y * dp_y) / diag_sq;
                    const float d_obs_sq = (do_x * do_x + do_y * do_y) / diag_sq;
                    const float best_dist_sq = std::min(d_pred_sq, d_obs_sq);

                    if (best_dist_sq > 4.5f) {
                        ptr[j] = kInvalidCost;
                        continue;
                    }

                    const float chroma_sim = (trk.has_ema_chroma && det.has_chroma)
                        ? ChromaSimilarity(trk.ema_chroma_hist, det.chroma_hist)
                        : 0.7f;
                    const float sim = 0.55f * std::exp(-0.30f * best_dist_sq) +
                                      0.25f * chroma_sim +
                                      0.20f * shp;
                    ptr[j] = (sim >= 0.45f) ? std::max(0.0f, 1.0f - sim) : kInvalidCost;
                }
            }

            const auto assignment = km_solver_.Solve(rec_dissim);
            for (size_t i = 0; i < lost_candidates.size(); ++i) {
                const size_t local_det = assignment[i];
                if (local_det >= rem_det_indices.size())
                    continue;
                const float cost = rec_dissim.at<float>(static_cast<int>(i), static_cast<int>(local_det));
                if (cost >= kInvalidCost * 0.5f)
                    continue;

                const size_t track_id = lost_candidates[i];
                const size_t det_idx = rem_det_indices[local_det];
                AppendToTrack(
                    track_id,
                    high_dets[det_idx],
                    high_descriptors[det_idx],
                    1.0f - cost,
                    /*update_appearance*/ false);
                matched_high_rects.push_back(high_dets[det_idx].rect);
                unmatched_tracks.erase(track_id);
                unmatched_high_dets.erase(det_idx);
            }
        }
    }

    // 7. Initialize new tracks only from unmatched high-confidence detections,
    // suppressing duplicate/nested boxes that heavily overlap an already-matched track.
    for (size_t det_idx : unmatched_high_dets) {
        const auto& det = high_dets[det_idx];
        const float det_area = static_cast<float>(std::max(1, det.rect.area()));
        bool is_duplicate = false;
        for (const Rect& mRect : matched_high_rects) {
            if (RectIoU(det.rect, mRect) >= 0.45f) {
                is_duplicate = true;
                break;
            }
            const Rect inter = det.rect & mRect;
            if (static_cast<float>(inter.area()) / det_area >= 0.70f) {
                is_duplicate = true;
                break;
            }
        }
        if (!is_duplicate)
            AddNewTrack(det, high_descriptors[det_idx]);
    }

    // 7. Age unmatched tracks (both frame-lost and missed-inference counters).
    for (size_t track_id : unmatched_tracks) {
        auto& track = tracks_.at(track_id);
        track.lost++;
        track.missed_inferences++;
        if (!EraseTrackIfBBoxIsOutOfFrame(track_id))
            EraseTrackIfItWasLostTooManyFramesAgo(track_id);
    }

    prev_frame_size_ = frame.size();
    if (params_.drop_forgotten_tracks)
        dropForgottenTracks();
}

bool TrackerByMatching::EraseTrackIfBBoxIsOutOfFrame(size_t track_id) {
    auto it = tracks_.find(track_id);
    if (it == tracks_.end())
        return true;
    const auto c = Center(it->second.predicted_rect);
    if (prev_frame_size_.area() > 0 &&
        (c.x < 0 || c.y < 0 || c.x > prev_frame_size_.width || c.y > prev_frame_size_.height)) {
        it->second.lost = params_.forget_delay + 1;
        active_track_ids_.erase(track_id);
        return true;
    }
    return false;
}

bool TrackerByMatching::EraseTrackIfItWasLostTooManyFramesAgo(size_t track_id) {
    auto it = tracks_.find(track_id);
    if (it == tracks_.end())
        return true;
    if (isTrackForgotten(it->second)) {
        active_track_ids_.erase(track_id);
        return true;
    }
    return false;
}

void TrackerByMatching::dropForgottenTracks() {
    for (auto it = tracks_.begin(); it != tracks_.end(); ) {
        if (isTrackForgotten(it->second)) {
            active_track_ids_.erase(it->first);
            it = tracks_.erase(it);
        } else {
            ++it;
        }
    }
    if (tracks_.empty())
        tracks_counter_ = 0;
}

float TrackerByMatching::ShapeAffinity(float weight, const Rect& trk, const Rect& det) {
    if (trk.width + det.width <= 0 || trk.height + det.height <= 0)
        return 0.0f;
    const float w_dist = std::fabs(static_cast<float>(trk.width - det.width)) /
                         static_cast<float>(trk.width + det.width);
    const float h_dist = std::fabs(static_cast<float>(trk.height - det.height)) /
                         static_cast<float>(trk.height + det.height);
    return std::exp(-weight * (w_dist + h_dist));
}

void TrackerByMatching::ComputeFastDesciptors(
    const Mat& frame, const TrackedObjects& detections, std::vector<Mat>& descriptors) {
    descriptors = std::vector<Mat>(detections.size());
    for (size_t i = 0; i < detections.size(); i++) {
        Rect roi = ClampRect(detections[i].rect, frame.size());
        descriptor_fast_->compute(frame(roi), descriptors[i]);
    }
}

void TrackerByMatching::ComputeBotSortDissimilarity(
    const std::vector<size_t>& track_ids,
    const TrackedObjects& detections,
    const std::vector<Mat>& descriptors_fast,
    Mat& dissimilarity_matrix) {
    dissimilarity_matrix = Mat(
        static_cast<int>(track_ids.size()),
        static_cast<int>(detections.size()),
        DataType::F32, 1);

    auto* matchDist = dynamic_cast<MatchTemplateDistance*>(distance_fast_.get());
    std::vector<double> detNorms;
    if (matchDist) {
        detNorms.resize(descriptors_fast.size(), 0.0);
        for (size_t j = 0; j < descriptors_fast.size(); ++j) {
            if (!descriptors_fast[j].empty())
                detNorms[j] = MatchTemplateDistance::computeNorm(descriptors_fast[j]);
        }
    }

    std::vector<uint8_t> track_is_crowded(track_ids.size(), 0);
    for (size_t i = 0; i < track_ids.size(); ++i) {
        const Track& trkA = tracks_.at(track_ids[i]);
        const int clsA = trkA.objects.back().class_id;
        for (size_t k = i + 1; k < track_ids.size(); ++k) {
            const Track& trkB = tracks_.at(track_ids[k]);
            const int clsB = trkB.objects.back().class_id;
            if (!AreClassesCompatible(clsA, clsB))
                continue;
            if (RectIoU(trkA.predicted_rect, trkB.predicted_rect) >= 0.05f) {
                track_is_crowded[i] = 1;
                track_is_crowded[k] = 1;
            }
        }
    }

    for (size_t i = 0; i < track_ids.size(); ++i) {
        auto* ptr = dissimilarity_matrix.ptr<float>(static_cast<int>(i));
        const Track& track = tracks_.at(track_ids[i]);
        const TrackedObject& last_det = track.objects.back();
        const Rect& trk_rect = track.predicted_rect;
        const float trk_cx = static_cast<float>(trk_rect.x) + 0.5f * static_cast<float>(trk_rect.width);
        const float trk_cy = static_cast<float>(trk_rect.y) + 0.5f * static_cast<float>(trk_rect.height);
        const float trk_diag_sq = std::max(4.0f,
            static_cast<float>(trk_rect.width) * static_cast<float>(trk_rect.width) +
            static_cast<float>(trk_rect.height) * static_cast<float>(trk_rect.height));

        const double trackNorm = (matchDist && !track.descriptor_fast.empty())
            ? MatchTemplateDistance::computeNorm(track.descriptor_fast)
            : 0.0;

        for (size_t j = 0; j < detections.size(); ++j) {
            const TrackedObject& det = detections[j];
            if (!AreClassesCompatible(last_det.class_id, det.class_id)) {
                ptr[j] = kInvalidCost;
                continue;
            }

            const float iou = RectIoU(trk_rect, det.rect);
            const float det_cx = static_cast<float>(det.rect.x) + 0.5f * static_cast<float>(det.rect.width);
            const float det_cy = static_cast<float>(det.rect.y) + 0.5f * static_cast<float>(det.rect.height);
            const float dx = trk_cx - det_cx;
            const float dy = trk_cy - det_cy;
            const float dist_sq_norm = (dx * dx + dy * dy) / trk_diag_sq;

            // Spatial gate: disallow impossible pairs before Hungarian assignment.
            // Allow wider radius on length==1 (velocity not yet estimated) or missed tracks.
            const float max_dist_sq = (track.length == 1 || track.missed_inferences > 0) ? 3.5f : 1.75f;
            if (iou < params_.iou_gate_thr && dist_sq_norm > max_dist_sq) {
                ptr[j] = kInvalidCost;
                continue;
            }

            const float spatial_sim = (iou > 0.0f)
                ? iou
                : (0.55f * std::exp(-0.35f * dist_sq_norm));

            float luma_sim = spatial_sim;
            if (matchDist && !track.descriptor_fast.empty() && !descriptors_fast[j].empty()) {
                luma_sim = 1.0f - matchDist->computeWithNorms(
                    track.descriptor_fast, trackNorm, descriptors_fast[j], detNorms[j]);
            }

            float app_sim = luma_sim;
            if (track.has_ema_chroma && det.has_chroma) {
                const float chroma_sim = ChromaSimilarity(track.ema_chroma_hist, det.chroma_hist);
                app_sim = (matchDist && !track.descriptor_fast.empty())
                    ? (0.55f * luma_sim + 0.45f * chroma_sim)
                    : chroma_sim;
            }

            const float shp_aff = ShapeAffinity(params_.shape_affinity_w, trk_rect, det.rect);
            const float eff_iou_w = track_is_crowded[i] ? std::min(params_.iou_weight, 0.55f) : params_.iou_weight;
            float sim = eff_iou_w * spatial_sim + (1.0f - eff_iou_w) * app_sim;
            sim *= (0.5f + 0.5f * shp_aff);
            if (!track_is_crowded[i] && iou >= 0.25f)
                sim = std::max(sim, iou);

            ptr[j] = std::max(0.0f, 1.0f - sim);
        }
    }
}

void TrackerByMatching::ComputeIoUDissimilarity(
    const std::vector<size_t>& track_ids,
    const TrackedObjects& detections,
    Mat& dissimilarity_matrix) {
    dissimilarity_matrix = Mat(
        static_cast<int>(track_ids.size()),
        static_cast<int>(detections.size()),
        DataType::F32, 1);

    std::vector<uint8_t> track_is_crowded(track_ids.size(), 0);
    for (size_t i = 0; i < track_ids.size(); ++i) {
        const Track& trkA = tracks_.at(track_ids[i]);
        const int clsA = trkA.objects.back().class_id;
        for (size_t k = i + 1; k < track_ids.size(); ++k) {
            const Track& trkB = tracks_.at(track_ids[k]);
            const int clsB = trkB.objects.back().class_id;
            if (!AreClassesCompatible(clsA, clsB))
                continue;
            if (RectIoU(trkA.predicted_rect, trkB.predicted_rect) >= 0.05f) {
                track_is_crowded[i] = 1;
                track_is_crowded[k] = 1;
            }
        }
    }

    for (size_t i = 0; i < track_ids.size(); ++i) {
        auto* ptr = dissimilarity_matrix.ptr<float>(static_cast<int>(i));
        const Track& track = tracks_.at(track_ids[i]);
        const int trk_class = track.objects.back().class_id;
        const Rect& trk_rect = track.predicted_rect;

        for (size_t j = 0; j < detections.size(); ++j) {
            const TrackedObject& det = detections[j];
            if (!AreClassesCompatible(trk_class, det.class_id)) {
                ptr[j] = kInvalidCost;
                continue;
            }
            const float iou = RectIoU(trk_rect, det.rect);
            ptr[j] = (iou >= params_.low_conf_iou_thr) ? (1.0f - iou) : kInvalidCost;
        }
    }
}

void TrackerByMatching::AddNewTrack(const TrackedObject& detection,
                                    const Mat& descriptor_fast) {
    auto detection_with_id = detection;
    detection_with_id.object_id = static_cast<int>(tracks_counter_);
    tracks_.emplace(tracks_counter_, Track({detection_with_id}, descriptor_fast));
    active_track_ids_.insert(tracks_counter_);
    tracks_counter_++;
}

void TrackerByMatching::AppendToTrack(size_t track_id,
                                      const TrackedObject& detection,
                                      const Mat& descriptor_fast,
                                      float match_conf,
                                      bool update_appearance) {
    TBM_CHECK(tracks_.find(track_id) != tracks_.end());

    auto detection_with_id = detection;
    detection_with_id.object_id = static_cast<int>(track_id);

    auto& cur_track = tracks_.at(track_id);
    if (cur_track.objects.empty())
        cur_track.objects.emplace_back(detection_with_id);
    else
        cur_track.objects.back() = detection_with_id;
    cur_track.kf.update(detection.rect);
    cur_track.predicted_rect = cur_track.kf.rect();
    cur_track.lost = 0;
    cur_track.missed_inferences = 0;
    cur_track.last_seen_timestamp = detection.timestamp;
    if (detection.confidence >= 0.0) {
        cur_track.conf_sum += detection.confidence;
        cur_track.conf_count++;
    }

    if (update_appearance && !descriptor_fast.empty()) {
        if (cur_track.descriptor_fast.empty() ||
            cur_track.descriptor_fast.size() != descriptor_fast.size() ||
            cur_track.descriptor_fast.dtype != descriptor_fast.dtype ||
            cur_track.descriptor_fast.channels != descriptor_fast.channels) {
            cur_track.descriptor_fast = descriptor_fast;
        } else if (match_conf >= 0.45f && descriptor_fast.dtype == DataType::U8) {
            // Blend descriptor via EMA (25% new, 75% old) on confident matches to prevent occlusion drift.
            const int rows = cur_track.descriptor_fast.rows;
            const int cols = cur_track.descriptor_fast.cols * cur_track.descriptor_fast.channels;
            for (int r = 0; r < rows; ++r) {
                uint8_t* dst = cur_track.descriptor_fast.ptr<uint8_t>(r);
                const uint8_t* src = descriptor_fast.ptr<uint8_t>(r);
                for (int c = 0; c < cols; ++c) {
                    dst[c] = static_cast<uint8_t>((static_cast<int>(dst[c]) * 3 + static_cast<int>(src[c]) + 2) >> 2);
                }
            }
        }
    }
    if (update_appearance && match_conf >= 0.45f && detection.has_chroma) {
        if (!cur_track.has_ema_chroma) {
            cur_track.ema_chroma_hist = detection.chroma_hist;
            cur_track.has_ema_chroma = true;
        } else {
            for (size_t k = 0; k < cur_track.ema_chroma_hist.size(); ++k) {
                cur_track.ema_chroma_hist[k] = static_cast<uint8_t>(
                    (static_cast<int>(cur_track.ema_chroma_hist[k]) * 3 +
                     static_cast<int>(detection.chroma_hist[k]) + 2) >> 2);
            }
        }
    }
    cur_track.length++;
}

bool TrackerByMatching::isTrackValid(size_t id) const {
    const auto& track = tracks_.at(id);
    const auto& objects = track.objects;
    if (objects.empty())
        return false;
    if (params_.min_track_duration == 0)
        return true;
    const uint64_t duration_us = objects.back().timestamp - track.first_object.timestamp;
    return duration_us >= static_cast<uint64_t>(params_.min_track_duration) * 1000ULL;
}

TrackedObjects TrackerByMatching::trackedDetections() const {
    TrackedObjects detections;
    for (size_t idx : active_track_ids_) {
        const auto& track = tracks().at(idx);
        if (!isTrackValid(idx) || isTrackForgotten(track))
            continue;

        const double avgConf = (track.conf_count > 0)
            ? (track.conf_sum / static_cast<double>(track.conf_count))
            : track.objects.back().confidence;

        if (track.lost == 0) {
            TrackedObject out = track.objects.back();
            out.confidence = avgConf;
            detections.emplace_back(std::move(out));
            continue;
        }

        // Coast smoothly across skipped inference frames or brief 1-frame detector misses.
        const bool withinMissedBudget = track.missed_inferences <= params_.max_coast_inferences;
        const bool withinDurationBudget =
            prev_timestamp_ != std::numeric_limits<uint64_t>::max() &&
            prev_timestamp_ >= track.last_seen_timestamp &&
            (prev_timestamp_ - track.last_seen_timestamp) <= params_.max_coast_duration_us;
        if (withinMissedBudget && withinDurationBudget && frame_size_.area() > 0) {
            const Rect coastRect = track.predicted_rect & Rect(0, 0, frame_size_.width, frame_size_.height);
            if (coastRect.width > 1 && coastRect.height > 1) {
                TrackedObject predicted = track.objects.back();
                predicted.rect = coastRect;
                predicted.confidence = avgConf;
                predicted.timestamp = prev_timestamp_;
                predicted.is_predicted = true;
                detections.emplace_back(std::move(predicted));
            }
        }
    }
    return detections;
}

} // namespace tbm

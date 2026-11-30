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
    TBM_CHECK_GE(p.min_track_duration, static_cast<size_t>(500));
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
    TBM_CHECK_GE(p.bbox_heights_range[0], 10.0f);
    TBM_CHECK_LE(p.bbox_heights_range[1], 4320.0f);
    TBM_CHECK_LT(p.bbox_heights_range[0], p.bbox_heights_range[1]);
    TBM_CHECK_GE(p.predict, 0);
    TBM_CHECK_LE(p.predict, 10000);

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
                 uint64_t timestamp) override;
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
    static float MotionAffinity(float w, const Rect& trk, const Rect& det);
    static float TimeAffinity(float w, const float& trk, const float& det);

    Rect PredictRect(size_t id, size_t k, size_t s) const;

    void SolveAssignmentProblem(
        const std::set<size_t>& track_ids, const TrackedObjects& detections,
        const std::vector<Mat>& descriptors,
        std::set<size_t>& unmatched_tracks,
        std::set<size_t>& unmatched_detections,
        std::set<std::tuple<size_t, size_t, float>>& matches);

    void ComputeFastDesciptors(const Mat& frame,
                               const TrackedObjects& detections,
                               std::vector<Mat>& descriptors);

    void ComputeDissimilarityMatrix(const std::set<size_t>& active_track_ids,
                                    const TrackedObjects& detections,
                                    const std::vector<Mat>& fast_descriptors,
                                    Mat& dissimilarity_matrix);

    float AffinityFast(const Mat& descriptor1, const TrackedObject& obj1,
                       const Mat& descriptor2, const TrackedObject& obj2);

    void AddNewTrack(const TrackedObject& detection, const Mat& fast_descriptor);
    void AddNewTracks(const TrackedObjects& detections,
                      const std::vector<Mat>& descriptors_fast);
    void AddNewTracks(const TrackedObjects& detections,
                      const std::vector<Mat>& descriptors_fast,
                      const std::set<size_t>& ids);
    void AppendToTrack(size_t track_id,
                       const TrackedObject& detection,
                       const Mat& descriptor_fast,
                       float match_conf = 1.0f);

    bool EraseTrackIfBBoxIsOutOfFrame(size_t track_id);
    bool EraseTrackIfItWasLostTooManyFramesAgo(size_t track_id);
    bool UpdateLostTrackAndEraseIfItsNeeded(size_t track_id);
    void UpdateLostTracks(const std::set<size_t>& track_ids);

    TrackedObjects FilterDetections(const TrackedObjects& detections) const;
    bool isTrackForgotten(const Track& track) const { return track.lost > params_.forget_delay; }

    TrackerParams params_;
    std::set<size_t> active_track_ids_;
    Descriptor descriptor_fast_;
    Distance distance_fast_;
    std::unordered_map<size_t, Track> tracks_;
    Size prev_frame_size_;
    size_t tracks_counter_;
    Size frame_size_;
    uint64_t prev_timestamp_;
};

std::shared_ptr<ITrackerByMatching> createTrackerByMatching(const TrackerParams& params) {
    return std::make_shared<TrackerByMatching>(params);
}

TrackerParams::TrackerParams()
    : min_track_duration(1000),
      forget_delay(150),
      aff_thr_fast(0.8f),
      shape_affinity_w(0.5f),
      motion_affinity_w(0.2f),
      time_affinity_w(0.0f),
      min_det_conf(0.1f),
      bbox_aspect_ratios_range(0.666f, 5.0f),
      bbox_heights_range(40.f, 1000.f),
      predict(25),
      drop_forgotten_tracks(true),
      max_num_objects_in_track(300) {}

TrackerByMatching::TrackerByMatching(const TrackerParams& params)
    : params_(params),
      tracks_counter_(0),
      frame_size_(0, 0),
      prev_timestamp_(std::numeric_limits<uint64_t>::max()) {
    ValidateParams(params);
}

TrackedObjects TrackerByMatching::FilterDetections(const TrackedObjects& detections) const {
    TrackedObjects filtered_detections;
    for (const auto& det : detections) {
        if (det.rect.width <= 0 || det.rect.height <= 0)
            continue;
        float aspect_ratio = static_cast<float>(det.rect.height) / det.rect.width;
        if (det.confidence > params_.min_det_conf &&
            IsInRange(aspect_ratio, params_.bbox_aspect_ratios_range) &&
            IsInRange(static_cast<float>(det.rect.height), params_.bbox_heights_range)) {
            filtered_detections.emplace_back(det);
        }
    }
    return filtered_detections;
}

void TrackerByMatching::SolveAssignmentProblem(
    const std::set<size_t>& track_ids, const TrackedObjects& detections,
    const std::vector<Mat>& descriptors,
    std::set<size_t>& unmatched_tracks, std::set<size_t>& unmatched_detections,
    std::set<std::tuple<size_t, size_t, float>>& matches) {
    unmatched_tracks.clear();
    unmatched_detections.clear();
    TBM_CHECK(!track_ids.empty());
    TBM_CHECK(!detections.empty());
    TBM_CHECK(descriptors.size() == detections.size());
    matches.clear();

    Mat dissimilarity;
    ComputeDissimilarityMatrix(track_ids, detections, descriptors, dissimilarity);

    auto res = KuhnMunkres().Solve(dissimilarity);

    for (size_t i = 0; i < detections.size(); i++) {
        unmatched_detections.insert(i);
    }

    int i = 0;
    for (auto id : track_ids) {
        if (res[i] < detections.size()) {
            matches.emplace(id, res[i], 1.0f - dissimilarity.at<float>(i, static_cast<int>(res[i])));
        } else {
            unmatched_tracks.insert(id);
        }
        i++;
    }
}

Rect TrackerByMatching::PredictRect(size_t id, size_t k, size_t s) const {
    const auto& track = tracks_.at(id);
    TBM_CHECK(!track.empty());

    if (track.size() == 1) {
        return track[0].rect;
    }

    size_t start_i = track.size() > k ? track.size() - k : 0;
    float width = 0, height = 0;

    for (size_t i = start_i; i < track.size(); i++) {
        width += track[i].rect.width;
        height += track[i].rect.height;
    }

    TBM_CHECK(track.size() - start_i > 0);
    width /= (track.size() - start_i);
    height /= (track.size() - start_i);

    float delim = 0;
    Point2f d(0, 0);

    for (size_t i = start_i + 1; i < track.size(); i++) {
        d += Point2f(Center(track[i].rect) - Center(track[i - 1].rect));
        delim += (track[i].frame_idx - track[i - 1].frame_idx);
    }

    if (delim) {
        d = d / delim;
    }

    s = std::min<size_t>(s + 1, 3);

    Point c = Center(track.back().rect);
    return Rect(static_cast<int>(c.x - width / 2 + d.x * s),
                static_cast<int>(c.y - height / 2 + d.y * s),
                static_cast<int>(width),
                static_cast<int>(height));
}

bool TrackerByMatching::EraseTrackIfBBoxIsOutOfFrame(size_t track_id) {
    auto it = tracks_.find(track_id);
    if (it == tracks_.end()) return true;
    auto c = Center(it->second.predicted_rect);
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
    if (it == tracks_.end()) return true;
    if (it->second.lost > params_.forget_delay) {
        active_track_ids_.erase(track_id);
        return true;
    }
    return false;
}

bool TrackerByMatching::UpdateLostTrackAndEraseIfItsNeeded(size_t track_id) {
    auto& track = tracks_.at(track_id);
    track.lost++;
    track.predicted_rect = PredictRect(track_id, params().predict, track.lost);

    bool erased = EraseTrackIfBBoxIsOutOfFrame(track_id);
    if (!erased) erased = EraseTrackIfItWasLostTooManyFramesAgo(track_id);
    return erased;
}

void TrackerByMatching::UpdateLostTracks(const std::set<size_t>& track_ids) {
    for (auto track_id : track_ids) {
        UpdateLostTrackAndEraseIfItsNeeded(track_id);
    }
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
                                uint64_t timestamp) {
    if (prev_timestamp_ != std::numeric_limits<uint64_t>::max()) {
        if (timestamp < prev_timestamp_) {
            std::cout << __func__ << ": prev timestamp " << std::to_string(prev_timestamp_)
                      << " > timestamp " << std::to_string(timestamp) << std::endl;
        }
    }

    if (frame_size_ == Size(0, 0)) {
        frame_size_ = frame.size();
    } else {
        TBM_CHECK_EQ(frame_size_, frame.size());
    }

    TrackedObjects detections = FilterDetections(input_detections);
    for (auto& obj : detections) {
        obj.timestamp = timestamp;
    }

    std::vector<Mat> descriptors_fast;
    ComputeFastDesciptors(frame, detections, descriptors_fast);

    auto active_tracks = active_track_ids_;

    if (!active_tracks.empty() && !detections.empty()) {
        std::set<size_t> live_tracks;
        std::set<size_t> lost_tracks;
        for (size_t id : active_tracks) {
            if (tracks_.at(id).lost == 0)
                live_tracks.insert(id);
            else
                lost_tracks.insert(id);
        }

        std::set<size_t> unmatched_detections;
        for (size_t i = 0; i < detections.size(); ++i)
            unmatched_detections.insert(i);

        std::set<size_t> unmatched_tracks;

        // Stage 1: prioritize live (currently visible) tracks.
        if (!live_tracks.empty()) {
            std::set<size_t> stage1_unmatched_tracks;
            std::set<size_t> stage1_unmatched_dets;
            std::set<std::tuple<size_t, size_t, float>> matches1;

            SolveAssignmentProblem(live_tracks, detections, descriptors_fast,
                                   stage1_unmatched_tracks, stage1_unmatched_dets, matches1);

            for (const auto& match : matches1) {
                size_t track_id = std::get<0>(match);
                size_t det_id = std::get<1>(match);
                float conf = std::get<2>(match);

                if (conf > params_.aff_thr_fast) {
                    AppendToTrack(track_id, detections[det_id], descriptors_fast[det_id], conf);
                    unmatched_detections.erase(det_id);
                } else {
                    unmatched_tracks.insert(track_id);
                }
            }
            unmatched_tracks.insert(stage1_unmatched_tracks.begin(), stage1_unmatched_tracks.end());
        }

        // Stage 2: match remaining detections against recently-lost tracks.
        if (!lost_tracks.empty() && !unmatched_detections.empty()) {
            std::vector<size_t> rem_det_indices(unmatched_detections.begin(), unmatched_detections.end());
            TrackedObjects rem_detections;
            std::vector<Mat> rem_descriptors;
            rem_descriptors.reserve(rem_det_indices.size());
            for (size_t idx : rem_det_indices) {
                rem_detections.push_back(detections[idx]);
                rem_descriptors.push_back(descriptors_fast[idx]);
            }

            std::set<size_t> stage2_unmatched_tracks;
            std::set<size_t> stage2_unmatched_dets;
            std::set<std::tuple<size_t, size_t, float>> matches2;

            SolveAssignmentProblem(lost_tracks, rem_detections, rem_descriptors,
                                   stage2_unmatched_tracks, stage2_unmatched_dets, matches2);

            for (const auto& match : matches2) {
                size_t track_id = std::get<0>(match);
                size_t local_det_id = std::get<1>(match);
                size_t det_id = rem_det_indices[local_det_id];
                float conf = std::get<2>(match);

                const float lost_thr = std::max(params_.aff_thr_fast, 0.65f);
                if (conf > lost_thr) {
                    AppendToTrack(track_id, detections[det_id], descriptors_fast[det_id], conf);
                    unmatched_detections.erase(det_id);
                } else {
                    unmatched_tracks.insert(track_id);
                }
            }
            unmatched_tracks.insert(stage2_unmatched_tracks.begin(), stage2_unmatched_tracks.end());
        } else {
            unmatched_tracks.insert(lost_tracks.begin(), lost_tracks.end());
        }

        AddNewTracks(detections, descriptors_fast, unmatched_detections);
        UpdateLostTracks(unmatched_tracks);

        for (size_t id : active_tracks) {
            EraseTrackIfBBoxIsOutOfFrame(id);
        }
    } else {
        AddNewTracks(detections, descriptors_fast);
        UpdateLostTracks(active_tracks);
    }

    prev_frame_size_ = frame.size();
    if (params_.drop_forgotten_tracks) dropForgottenTracks();

    prev_timestamp_ = timestamp;
}

void TrackerByMatching::dropForgottenTracks() {
    std::unordered_map<size_t, Track> new_tracks;
    std::set<size_t> new_active_tracks;

    size_t max_id = 0;
    if (!active_track_ids_.empty())
        max_id = *std::max_element(active_track_ids_.begin(), active_track_ids_.end());

    const size_t kMaxTrackID = 10000;
    bool reassign_id = max_id > kMaxTrackID;

    size_t counter = 0;
    for (const auto& pair : tracks_) {
        if (!isTrackForgotten(pair.first)) {
            new_tracks.emplace(reassign_id ? counter : pair.first, pair.second);
            new_active_tracks.emplace(reassign_id ? counter : pair.first);
            counter++;
        }
    }
    tracks_.swap(new_tracks);
    active_track_ids_.swap(new_active_tracks);
    tracks_counter_ = reassign_id ? counter : tracks_counter_;
}

float TrackerByMatching::ShapeAffinity(float weight, const Rect& trk, const Rect& det) {
    if (trk.width + det.width <= 0 || trk.height + det.height <= 0)
        return 0.0f;
    float w_dist = std::fabs(static_cast<float>(trk.width - det.width)) /
                   static_cast<float>(trk.width + det.width);
    float h_dist = std::fabs(static_cast<float>(trk.height - det.height)) /
                   static_cast<float>(trk.height + det.height);
    return std::exp(-weight * (w_dist + h_dist));
}

float TrackerByMatching::MotionAffinity(float weight, const Rect& trk, const Rect& det) {
    if (det.width <= 0 || det.height <= 0)
        return 0.0f;
    float x_dist = static_cast<float>(trk.x - det.x) * (trk.x - det.x) /
                   (det.width * det.width);
    float y_dist = static_cast<float>(trk.y - det.y) * (trk.y - det.y) /
                   (det.height * det.height);
    return std::exp(-weight * (x_dist + y_dist));
}

float TrackerByMatching::TimeAffinity(float weight, const float& trk_time, const float& det_time) {
    return std::exp(-weight * std::fabs(trk_time - det_time));
}

void TrackerByMatching::ComputeFastDesciptors(
    const Mat& frame, const TrackedObjects& detections, std::vector<Mat>& descriptors) {
    descriptors = std::vector<Mat>(detections.size());
    for (size_t i = 0; i < detections.size(); i++) {
        Rect roi = ClampRect(detections[i].rect, frame.size());
        descriptor_fast_->compute(frame(roi), descriptors[i]);
    }
}

static float RectIoU(const Rect& a, const Rect& b) {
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

static float ChromaSimilarity(const TrackedObject& a, const TrackedObject& b) {
    if (!a.has_chroma || !b.has_chroma)
        return 1.0f;

    int diffSum = 0;
    int sumA = 0;
    int sumB = 0;
    for (size_t k = 0; k < a.chroma_hist.size(); ++k) {
        diffSum += std::abs(static_cast<int>(a.chroma_hist[k]) - static_cast<int>(b.chroma_hist[k]));
        sumA += static_cast<int>(a.chroma_hist[k]);
        sumB += static_cast<int>(b.chroma_hist[k]);
    }
    const int denom = sumA + sumB;
    if (denom <= 0)
        return 1.0f;
    return std::max(0.0f, 1.0f - static_cast<float>(diffSum) / static_cast<float>(denom));
}

void TrackerByMatching::ComputeDissimilarityMatrix(
    const std::set<size_t>& active_tracks, const TrackedObjects& detections,
    const std::vector<Mat>& descriptors_fast, Mat& dissimilarity_matrix) {
    dissimilarity_matrix = Mat(
        static_cast<int>(active_tracks.size()),
        static_cast<int>(detections.size()),
        DataType::F32, 1);

    auto* matchDist = dynamic_cast<MatchTemplateDistance*>(distance_fast_.get());
    std::vector<double> detNorms;
    if (matchDist) {
        detNorms.resize(descriptors_fast.size());
        for (size_t j = 0; j < descriptors_fast.size(); ++j)
            detNorms[j] = MatchTemplateDistance::computeNorm(descriptors_fast[j]);
    }

    int i = 0;
    for (auto id : active_tracks) {
        auto ptr = dissimilarity_matrix.ptr<float>(i);
        const Track& track = tracks_.at(id);
        TrackedObject last_det = track.objects.back();
        last_det.rect = track.predicted_rect;
        const double trackNorm = matchDist
            ? MatchTemplateDistance::computeNorm(track.descriptor_fast)
            : 0.0;

        for (size_t j = 0; j < descriptors_fast.size(); j++) {
            float aff = 0.0f;
            if (matchDist) {
                const TrackedObject& det = detections[j];
                if (last_det.class_id < 0 || det.class_id < 0 || last_det.class_id == det.class_id) {
                    const float eps = 1e-6f;
                    const float shp_aff = ShapeAffinity(params_.shape_affinity_w, last_det.rect, det.rect);
                    if (shp_aff >= eps) {
                        const float mot_aff = MotionAffinity(params_.motion_affinity_w, last_det.rect, det.rect);
                        if (mot_aff >= eps) {
                            const float time_aff = TimeAffinity(
                                params_.time_affinity_w,
                                static_cast<float>(last_det.frame_idx),
                                static_cast<float>(det.frame_idx));
                            if (time_aff >= eps) {
                                float app_aff = 1.0f - matchDist->computeWithNorms(
                                    track.descriptor_fast, trackNorm, descriptors_fast[j], detNorms[j]);
                                if (last_det.has_chroma && det.has_chroma) {
                                    app_aff = 0.65f * app_aff + 0.35f * ChromaSimilarity(last_det, det);
                                }
                                const float iou = RectIoU(last_det.rect, det.rect);
                                const float spatial_aff = (iou > 0.3f)
                                    ? std::max(mot_aff, 0.25f * mot_aff + 0.75f * iou)
                                    : mot_aff;
                                aff = shp_aff * spatial_aff * app_aff * time_aff;
                            }
                        }
                    }
                }
            } else {
                aff = AffinityFast(track.descriptor_fast, last_det,
                                   descriptors_fast[j], detections[j]);
            }
            ptr[j] = std::max(0.0f, 1.0f - aff);
        }
        i++;
    }
}

void TrackerByMatching::AddNewTracks(
    const TrackedObjects& detections, const std::vector<Mat>& descriptors_fast) {
    TBM_CHECK(detections.size() == descriptors_fast.size());
    for (size_t i = 0; i < detections.size(); i++) {
        AddNewTrack(detections[i], descriptors_fast[i]);
    }
}

void TrackerByMatching::AddNewTracks(
    const TrackedObjects& detections,
    const std::vector<Mat>& descriptors_fast, const std::set<size_t>& ids) {
    TBM_CHECK(detections.size() == descriptors_fast.size());
    for (size_t i : ids) {
        TBM_CHECK(i < detections.size());
        AddNewTrack(detections[i], descriptors_fast[i]);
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
                                      float match_conf) {
    TBM_CHECK(!isTrackForgotten(track_id));

    auto detection_with_id = detection;
    detection_with_id.object_id = static_cast<int>(track_id);

    auto& cur_track = tracks_.at(track_id);
    cur_track.objects.emplace_back(detection_with_id);
    cur_track.predicted_rect = detection.rect;
    cur_track.lost = 0;

    if (cur_track.descriptor_fast.empty() ||
        cur_track.descriptor_fast.size() != descriptor_fast.size() ||
        cur_track.descriptor_fast.dtype != descriptor_fast.dtype ||
        cur_track.descriptor_fast.channels != descriptor_fast.channels) {
        cur_track.descriptor_fast = descriptor_fast;
    } else if (match_conf >= 0.55f && descriptor_fast.dtype == DataType::U8) {
        // Blend descriptor via EMA (25% new, 75% old) only on confident matches to prevent occlusion drift.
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
    cur_track.length++;

    if (params_.max_num_objects_in_track > 0) {
        while (cur_track.size() > static_cast<size_t>(params_.max_num_objects_in_track)) {
            cur_track.objects.pop_front();
        }
    }
}

float TrackerByMatching::AffinityFast(const Mat& descriptor1,
                                      const TrackedObject& obj1,
                                      const Mat& descriptor2,
                                      const TrackedObject& obj2) {
    if (obj1.class_id >= 0 && obj2.class_id >= 0 && obj1.class_id != obj2.class_id)
        return 0.0f;

    const float eps = 1e-6f;
    float shp_aff = ShapeAffinity(params_.shape_affinity_w, obj1.rect, obj2.rect);
    if (shp_aff < eps) return 0.0f;

    float mot_aff = MotionAffinity(params_.motion_affinity_w, obj1.rect, obj2.rect);
    if (mot_aff < eps) return 0.0f;

    float time_aff = TimeAffinity(params_.time_affinity_w,
                                  static_cast<float>(obj1.frame_idx),
                                  static_cast<float>(obj2.frame_idx));
    if (time_aff < eps) return 0.0f;

    float app_aff = 1.0f - distance_fast_->compute(descriptor1, descriptor2);
    if (obj1.has_chroma && obj2.has_chroma)
        app_aff = 0.65f * app_aff + 0.35f * ChromaSimilarity(obj1, obj2);
    const float iou = RectIoU(obj1.rect, obj2.rect);
    const float spatial_aff = (iou > 0.3f)
        ? std::max(mot_aff, 0.25f * mot_aff + 0.75f * iou)
        : mot_aff;
    return shp_aff * spatial_aff * app_aff * time_aff;
}

bool TrackerByMatching::isTrackValid(size_t id) const {
    const auto& track = tracks_.at(id);
    const auto& objects = track.objects;
    if (objects.empty()) return false;
    int64_t duration_ms = objects.back().timestamp - track.first_object.timestamp;
    return duration_ms >= static_cast<int64_t>(params_.min_track_duration);
}

TrackedObjects TrackerByMatching::trackedDetections() const {
    TrackedObjects detections;
    for (size_t idx : active_track_ids_) {
        const auto& track = tracks().at(idx);
        if (isTrackValid(idx) && !track.lost) {
            detections.emplace_back(track.objects.back());
        }
    }
    return detections;
}

} // namespace tbm
